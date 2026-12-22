# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache manager wiring the radix coordinator and unified lookup path."""

from __future__ import annotations

from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.radix_kv_cache_coordinator import (
    RadixHybridKVCacheCoordinator,
    get_radix_kv_cache_coordinator,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    MambaManager,
)
from vllm.v1.request import Request


class RadixKVCacheManager(KVCacheManager):
    """Opt-out default KV cache manager backed by RadixHybridKVCacheCoordinator."""

    get_kv_cache_coordinator = staticmethod(get_radix_kv_cache_coordinator)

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
        computed, per_group_hits = coordinator.find_longest_cache_hit_per_group(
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
