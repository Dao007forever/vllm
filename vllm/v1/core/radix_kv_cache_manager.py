# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache manager wiring the radix coordinator and unified lookup path."""

from __future__ import annotations

from collections.abc import Callable

from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.radix_kv_cache_coordinator import (
    RadixHybridKVCacheCoordinator,
    get_radix_kv_cache_coordinator,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    get_kv_cache_kind,
)
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.metrics.stats import PrefixCacheStats
from vllm.v1.request import Request


class RadixKVCacheManager(KVCacheManager):
    """Opt-out default KV cache manager backed by RadixKVCacheCoordinator."""

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        scheduler_block_size: int,
        hash_block_size: int,
        max_in_flight_tokens: int | None = None,
        enable_caching: bool = True,
        num_hash_lookahead_tokens: int = 0,
        collect_stats: bool = False,
        enable_kv_cache_events: bool = False,
        dcp_world_size: int = 1,
        metrics_collector: KVCacheMetricsCollector | None = None,
        watermark: float = 0.0,
        enable_mamba_shared_prefix_checkpoint: bool = False,
    ) -> None:
        self.max_model_len = max_model_len
        if max_in_flight_tokens is None:
            max_in_flight_tokens = max_model_len

        self.enable_caching = enable_caching
        self.enable_kv_cache_events = enable_kv_cache_events
        self.collect_stats = collect_stats
        self.metrics_collector = metrics_collector
        self.prefix_cache_stats = PrefixCacheStats() if collect_stats else None

        self.coordinator = get_radix_kv_cache_coordinator(
            kv_cache_config=kv_cache_config,
            max_model_len=self.max_model_len,
            max_in_flight_tokens=max_in_flight_tokens,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            enable_caching=self.enable_caching,
            enable_kv_cache_events=enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=self.metrics_collector,
        )
        self.mamba_shared_prefix_checkpoint = (
            enable_mamba_shared_prefix_checkpoint
            and self.coordinator.enable_partial_hash_hits
        )
        if self.mamba_shared_prefix_checkpoint:
            for manager in self.coordinator.single_type_managers:
                if isinstance(manager, MambaManager):
                    manager.shared_prefix_checkpoint = True
        self.num_kv_cache_groups = len(kv_cache_config.kv_cache_groups)
        self.block_pool = self.coordinator.block_pool
        self.reclaim_blocks: Callable[[str, int, int], bool] | None = None
        self.retained_hit_group_ids = tuple(
            manager.kv_cache_group_id
            for manager in self.coordinator.single_type_managers
            if manager.retains_longer_hit
        )
        self.kv_cache_config = kv_cache_config
        self.prefix_probe_group_ids = [
            manager.kv_cache_group_id
            for manager in self.coordinator.single_type_managers
            if isinstance(manager, FullAttentionManager)
            and manager.block_size == hash_block_size
        ]
        self.state_checkpoint_alignment = next(
            (
                manager.cache_hit_alignment_tokens
                for manager in self.coordinator.single_type_managers
                if isinstance(manager, MambaManager) and manager.prefix_caching
            ),
            None,
        )

        assert watermark >= 0.0, "watermark must be non-negative"
        self.watermark_blocks = int(watermark * kv_cache_config.num_blocks)
        self.kv_cache_event_metadata = tuple(
            (
                get_kv_cache_kind(
                    group.manager_config, group.kv_cache_specs.values()
                ).value,
                getattr(group.manager_config.params, "sliding_window", None),
            )
            for group in kv_cache_config.kv_cache_groups
        )
        self.empty_kv_cache_blocks = KVCacheBlocks(
            tuple(() for _ in range(self.num_kv_cache_groups))
        )

    def get_num_cached_tokens_per_group(self, request: Request) -> tuple[int, ...]:
        """Return per-group cached token counts via connector cache hit helper."""
        if not self.prefix_cache_lookup_enabled(request):
            return (0,) * self.num_kv_cache_groups
        coordinator = self.coordinator
        if isinstance(coordinator, RadixHybridKVCacheCoordinator):
            _, per_group_hits = coordinator.find_connector_cache_hits(
                request.block_hashes, request.num_tokens - 1, request.num_tokens
            )
            return per_group_hits
        return super().get_num_cached_tokens_per_group(request)

    def get_computed_blocks_for_connector(
        self, request: Request, max_cache_hit_length: int | None = None
    ) -> tuple[KVCacheBlocks, int, int, bool]:
        """Local lookup for KV connectors allowing Mamba-only divergent hits."""
        coordinator = self.coordinator
        if not (
            isinstance(coordinator, RadixHybridKVCacheCoordinator)
            and coordinator.full_context_groups
            and self.kv_cache_config.has_mamba_layers
        ):
            return super().get_computed_blocks_for_connector(
                request, max_cache_hit_length
            )
        if not self.prefix_cache_lookup_enabled(request):
            return self.empty_kv_cache_blocks, 0, 0, False

        max_cache_hit_length = request.get_max_cache_hit_length(max_cache_hit_length)
        computed, per_group_hits = coordinator.find_connector_cache_hits(
            request.block_hashes, max_cache_hit_length, request.num_tokens
        )
        num_local = per_group_hits[coordinator.full_context_groups[0].group_ids[0]]
        diverged = False
        for group in coordinator.attention_groups:
            hit = per_group_hits[group.group_ids[0]]
            if hit == num_local:
                continue
            if hit > num_local or not issubclass(group.manager_cls, MambaManager):
                return *self.get_computed_blocks(request, max_cache_hit_length), False
            diverged = True
        if diverged:
            return self.create_kv_cache_blocks(computed), num_local, 0, True
        return *self.get_computed_blocks(request, max_cache_hit_length), False
