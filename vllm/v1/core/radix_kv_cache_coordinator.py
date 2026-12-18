# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Radix-tree hybrid KV cache coordinator using unified manager APIs."""

from __future__ import annotations

from collections.abc import Sequence

from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import (
    HybridKVCacheCoordinator,
    KVCacheCoordinator,
    KVCacheCoordinatorNoPrefixCache,
    UnitaryKVCacheCoordinator,
    _validate_prefix_cache_retention_interval,
    get_kv_cache_coordinator,
    replay_boundaries,
)
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    get_block_hash,
    partial_hash_hits_enabled,
)
from vllm.v1.core.prefix_cache_lookup import (
    extend_full_context_hit,
    extend_group_hit,
    get_required_context_block_range,
    lookup_cached_blocks,
    split_lookup_groups,
)
from vllm.v1.core.radix_checkpoint_index import (
    CheckpointEvictionPolicy,
    RadixCheckpointIndex,
)
from vllm.v1.core.radix_single_type_kv_cache_manager import (
    RadixMambaManager,
    RadixManagerMixin,
    create_radix_single_type_manager,
    resolve_radix_manager_cls,
    supports_radix_managers,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    ManagerConfig,
    PrefixLookupGroup,
    prefix_lookup_groups,
)
from vllm.v1.request import Request, RequestStatus


class RadixKVCacheCoordinator(KVCacheCoordinator):
    """KV cache coordinator backed by radix single-type managers and lookup."""

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
    ):
        self.kv_cache_config = kv_cache_config
        assert scheduler_block_size % hash_block_size == 0 and all(
            scheduler_block_size % g.block_size == 0
            for g in kv_cache_config.kv_cache_groups
        )
        self.scheduler_block_size = scheduler_block_size
        self.hash_block_size = hash_block_size
        self.dcp_world_size = dcp_world_size
        self.enable_partial_hash_hits = False

        retention = kv_cache_config.prefix_cache_retention_interval
        _validate_prefix_cache_retention_interval(
            retention, scheduler_block_size, kv_cache_config
        )
        self.retention_interval = retention

        self.block_pool = BlockPool(
            num_gpu_blocks=kv_cache_config.num_blocks,
            enable_caching=enable_caching,
            hash_block_size=hash_block_size,
            enable_kv_cache_events=enable_kv_cache_events,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        self.single_type_managers = tuple(
            create_radix_single_type_manager(
                kv_cache_group,
                max_in_flight_tokens=max_in_flight_tokens,
                max_model_len=max_model_len,
                block_pool=self.block_pool,
                enable_caching=enable_caching,
                kv_cache_group_id=i,
                dcp_world_size=dcp_world_size,
                scheduler_block_size=scheduler_block_size,
                needs_kv_cache_zeroing=kv_cache_config.needs_kv_cache_zeroing,
                retention_interval=retention,
            )
            for i, kv_cache_group in enumerate(kv_cache_config.kv_cache_groups)
        )
        self.group_block_sizes = tuple(m.block_size for m in self.single_type_managers)

        raw_groups = prefix_lookup_groups(kv_cache_config.kv_cache_groups)
        self.attention_groups: list[PrefixLookupGroup] = []
        for g in raw_groups:
            radix_cls = resolve_radix_manager_cls(g.manager_cls) or g.manager_cls
            if not radix_cls.prefix_cacheable(g.manager_config):
                continue
            cfg = ManagerConfig(radix_cls, g.manager_config.params)
            scaled_size = self.group_block_sizes[g.group_ids[0]]
            self.attention_groups.append(
                PrefixLookupGroup(cfg, scaled_size, g.group_ids)
            )

        if not any(
            getattr(g.manager_cls, "supports_sparse_retention", False)
            for g in self.attention_groups
        ):
            self.retention_interval = None

        self.full_context_groups, self.limited_context_groups = split_lookup_groups(
            self.attention_groups
        )
        self.draft_groups = [
            g
            for g in self.limited_context_groups
            if getattr(g.manager_cls, "depends_on_request_len", False)
        ]
        self.target_windows = [
            g
            for g in self.limited_context_groups
            if not getattr(g.manager_cls, "depends_on_request_len", False)
        ]
        self._checkpoint_index: RadixCheckpointIndex | None = None

    @property
    def _cache_hit_alignment_tokens(self) -> int:
        return (
            self.hash_block_size
            if self.enable_partial_hash_hits
            else self.scheduler_block_size
        )

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        """Find longest locally resumable prefix via RadixCheckpointIndex."""
        alignment = self._cache_hit_alignment_tokens
        if num_request_tokens is None:
            num_request_tokens = max_cache_hit_length + 1
        idx = self._checkpoint_index
        if idx is None:
            return lookup_cached_blocks(
                self.full_context_groups,
                self.limited_context_groups,
                block_hashes,
                max_cache_hit_length,
                alignment,
                num_request_tokens,
                [m.block_pool for m in self.single_type_managers],
                len(self.single_type_managers),
                local=True,
            )

        end = round_down(
            min(max_cache_hit_length, len(block_hashes) * self.hash_block_size),
            alignment,
        )
        blocks: list[list[KVCacheBlock]] = [[] for _ in self.single_type_managers]
        limit = end
        if self.draft_groups and idx.max_tokens > 0:
            limit = min(end, idx.max_tokens)
            for group in self.draft_groups:
                limit = extend_group_hit(
                    group,
                    self.block_pool,
                    block_hashes,
                    0,
                    limit,
                    alignment,
                    num_request_tokens,
                    blocks,
                )

        node = idx.find_checkpoint(block_hashes, limit, alignment)
        hit = shared = idx.resolve_checkpoint_blocks(
            node, block_hashes, num_request_tokens, self.single_type_managers, blocks
        )
        if hit < end and self.limited_context_groups and self.full_context_groups:
            group = self.full_context_groups[0]
            shared = extend_full_context_hit(
                group, self.block_pool, block_hashes, hit, end, alignment
            )
            boundary = min(shared, limit)
            if (
                boundary > hit
                and self.retention_interval is not None
                and idx.resolve_boundary_blocks(
                    block_hashes,
                    boundary,
                    num_request_tokens,
                    self.single_type_managers,
                    blocks,
                )
            ):
                hit = boundary
        for group in self.draft_groups:
            for gid in group.group_ids:
                del blocks[gid][cdiv(hit, group.block_size) :]
        return tuple(blocks), hit, shared - hit


class RadixUnitaryKVCacheCoordinator(
    RadixKVCacheCoordinator, UnitaryKVCacheCoordinator
):
    """Single-group KV cache coordinator using radix lookup helpers."""

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
    ):
        RadixKVCacheCoordinator.__init__(
            self,
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        self.group_block_size = kv_cache_config.kv_cache_groups[0].block_size
        self.manager_config = kv_cache_config.kv_cache_groups[0].manager_config
        self.block_size = self.single_type_managers[0].block_size
        assert not enable_caching or (hash_block_size == self.block_size), (
            "RadixUnitaryKVCacheCoordinator assumes hash_block_size == block_size"
        )
        assert len(kv_cache_config.kv_cache_groups) == 1, (
            "RadixUnitaryKVCacheCoordinator assumes only one kv cache group"
        )


class RadixHybridKVCacheCoordinator(RadixKVCacheCoordinator, HybridKVCacheCoordinator):
    """Hybrid KV cache coordinator owning RadixCheckpointIndex lookup and eviction."""

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
        allow_partial_hash_hits: bool = True,
        enable_checkpoint_cache: bool = True,
        eviction_policy: CheckpointEvictionPolicy | None = None,
    ):
        RadixKVCacheCoordinator.__init__(
            self,
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        cacheable_block_sizes = [
            manager.block_size
            for manager, group in zip(
                self.single_type_managers, kv_cache_config.kv_cache_groups
            )
            if group.prefix_cacheable
        ]
        assert all(
            block_size % hash_block_size == 0 for block_size in cacheable_block_sizes
        ), (
            "Each KV cache group's real block_size must be divisible by "
            f"hash_block_size. block_sizes={cacheable_block_sizes}, "
            f"hash_block_size={hash_block_size}"
        )
        if dcp_world_size > 1:
            for g in kv_cache_config.kv_cache_groups:
                assert issubclass(g.manager_cls, FullAttentionManager) or (
                    not g.dcp_sharded
                ), (
                    "DCP with hybrid KV cache layouts only supports "
                    "full-attention, Mamba, and replicated draft groups, got: "
                    f"{g.manager_cls.__name__}."
                )
        self.enable_partial_hash_hits = (
            allow_partial_hash_hits
            and partial_hash_hits_enabled(
                kv_cache_config.kv_cache_groups,
                hash_block_size,
                dcp_world_size,
                [type(manager) for manager in self.single_type_managers],
            )
        )
        cache_hit_alignment = self._cache_hit_alignment_tokens
        for manager in self.single_type_managers:
            manager.cache_hit_alignment_tokens = cache_hit_alignment

        assert self.attention_groups, (
            "RadixHybridKVCacheCoordinator requires at least one cacheable group."
        )
        self.attention_groups.sort(
            key=lambda g: not issubclass(g.manager_cls, FullAttentionManager)
        )
        first = self.attention_groups[0]
        self.full_attention_group_id = (
            first.group_ids[0]
            if issubclass(first.manager_cls, FullAttentionManager)
            else None
        )

        self._indexed_up_to: dict[str, int] = {}
        self._last_shared_boundary: dict[str, int] = {}
        if self._should_enable_checkpoint_index(
            enable_caching, enable_checkpoint_cache
        ):
            self._init_checkpoint_index(eviction_policy)

    def _should_enable_checkpoint_index(
        self, enable_caching: bool, enable_checkpoint_cache: bool
    ) -> bool:
        if not (enable_caching and enable_checkpoint_cache):
            return False
        if not self.target_windows or not self.full_context_groups:
            return False
        pools = {
            self.single_type_managers[gid].block_pool
            for g in self.attention_groups
            for gid in g.group_ids
        }
        if len(pools) != 1:
            return False
        has_mamba = False
        all_wide_swa = True
        for group in self.attention_groups:
            cls = group.manager_cls
            mgr = self.single_type_managers[group.group_ids[0]]
            if (
                mgr.retains_longer_hit
                or cls.prefix_replay_tokens(group.manager_config) > 0
            ):
                return False
            if group in self.target_windows:
                if issubclass(cls, MambaManager):
                    has_mamba = True
                elif (
                    not issubclass(cls, SlidingWindowManager)
                    or cls.sliding_window_reach(group.manager_config)
                    < 2 * self.scheduler_block_size
                ):
                    all_wide_swa = False
        return not (self.retention_interval is None and not has_mamba and all_wide_swa)

    def _init_checkpoint_index(
        self, eviction_policy: CheckpointEvictionPolicy | None
    ) -> None:
        index = RadixCheckpointIndex(
            block_pool=self.block_pool,
            prefix_groups=tuple(self.full_context_groups),
            window_groups=tuple(self.target_windows),
            alignment_tokens=self._cache_hit_alignment_tokens,
            hash_block_size=self.hash_block_size,
            policy=eviction_policy,
        )
        self._checkpoint_index = index
        self.block_pool.on_need_eviction = index.make_room
        self.block_pool.on_key_evicted = index.on_key_evicted
        self.block_pool.is_key_live = index.is_key_live
        for mgr in self.single_type_managers:
            if isinstance(mgr, RadixMambaManager):
                mgr.deprioritize_superseded_states = False

    def _cache_window(self, request: Request, pos: int) -> None:
        managers = self.single_type_managers
        for group in self.limited_context_groups:
            first, end = get_required_context_block_range(group, pos, pos)
            for gid in group.group_ids:
                mgr = managers[gid]
                assert isinstance(mgr, RadixManagerMixin)
                mgr.cache_missing_blocks(request, first, end)

    def allocate_new_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        num_tokens_main_model: int,
        skip_zeroing_group_ids: tuple[int, ...] = (),
    ) -> None:
        super().allocate_new_computed_blocks(
            request_id=request_id,
            new_computed_blocks=new_computed_blocks,
            num_local_computed_tokens=num_local_computed_tokens,
            num_external_computed_tokens=num_external_computed_tokens,
            num_tokens_main_model=num_tokens_main_model,
            skip_zeroing_group_ids=skip_zeroing_group_ids,
        )
        idx = self._checkpoint_index
        if idx is None or num_local_computed_tokens <= 0:
            return
        self._indexed_up_to[request_id] = max(
            self._indexed_up_to.get(request_id, 0), num_local_computed_tokens
        )
        for group in idx._window_groups:
            blks = new_computed_blocks[group.group_ids[0]]
            if not blks:
                continue
            last_blk = blks[-1]
            if last_blk.is_null or last_blk.block_hash is None:
                continue
            cand = get_block_hash(last_blk.block_hash)
            if cand in idx._nodes_by_key:
                idx.on_hit_admitted(request_id, cand)
                return
            for sec in self.block_pool.cached_block_hashes_by_block.get(
                last_blk.block_id, ()
            ):
                cand = get_block_hash(sec)
                if cand in idx._nodes_by_key:
                    idx.on_hit_admitted(request_id, cand)
                    return

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        super().cache_blocks(request, num_computed_tokens)
        idx = self._checkpoint_index
        if idx is None:
            return
        req_id = request.request_id
        num_cacheable = self.get_num_cacheable_tokens(num_computed_tokens)
        prev = self._indexed_up_to.get(req_id, 0)
        shared = request.shared_prefix_boundary
        prev_shared = self._last_shared_boundary.get(req_id, 0)
        if (
            prev >= request.num_prompt_tokens
            and shared == prev_shared
            and (self.retention_interval == 0 or num_cacheable <= prev)
        ):
            return

        align = self._cache_hit_alignment_tokens
        targets: list[int] = []
        if self.retention_interval != 0 and num_cacheable > prev:
            stride = (
                self.retention_interval
                if self.retention_interval is not None
                else idx.dense_checkpoint_stride
            )
            first = (prev // stride + 1) * stride
            targets.extend(range(first, num_cacheable + 1, stride))

        bounds = replay_boundaries(
            request.num_prompt_tokens, self.block_pool.num_hash_lookahead_tokens
        )
        for b in (*bounds, shared):
            aligned = b // align * align
            if 0 < aligned <= num_cacheable and (
                aligned > prev or (b == shared and shared != prev_shared)
            ):
                targets.append(aligned)

        if shared != prev_shared:
            self._last_shared_boundary[req_id] = shared

        if targets:
            shared_aligned = shared // align * align if shared > 0 else 0
            for t in sorted(set(targets)):
                idx.index_checkpoint(
                    request,
                    t,
                    is_decode=False,
                    pin_for_request=True,
                    is_branch_point=(t == shared_aligned),
                )
        if num_cacheable > prev:
            self._indexed_up_to[req_id] = num_cacheable

    def _prepare_for_free(self, request: Request) -> None:
        for manager in self.single_type_managers:
            manager.cache_blocks_on_free(request)
        idx = self._checkpoint_index
        if idx is None:
            return
        req_id = request.request_id
        self._indexed_up_to.pop(req_id, None)
        self._last_shared_boundary.pop(req_id, None)
        # Release pins before indexing decode so ancestors re-enter Tier-2 LRU
        # ahead of the new decode tip.
        max_prompt_key = idx.on_request_finished(
            req_id,
            preempted=(request.status == RequestStatus.PREEMPTED),
            completed=False,
        )
        decode_key = None
        if request.status != RequestStatus.FINISHED_ABORTED:
            processed = max(
                0, request.num_computed_tokens - request.num_in_flight_tokens
            )
            prompt_boundary = round_down(
                request.num_prompt_tokens, self.scheduler_block_size
            )
            decode_boundary = round_down(processed, self.scheduler_block_size)
            if (
                processed > request.num_prompt_tokens
                and decode_boundary > prompt_boundary
            ):
                self._cache_window(request, decode_boundary)
                decode_node = idx.index_checkpoint(
                    request, decode_boundary, is_decode=True, pin_for_request=False
                )
                if decode_node is not None:
                    decode_key = decode_node.key
        completed = request.status in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        )
        tip_key = decode_key if decode_key is not None else max_prompt_key
        if completed and tip_key is not None:
            idx.mark_turn_tip(tip_key)

    def free(self, request: Request) -> None:
        if self._checkpoint_index is None:
            super().free(request)
            return
        self._prepare_for_free(request)
        for manager in self.single_type_managers:
            manager.free(request.request_id)

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        if self._checkpoint_index is None:
            return super().pop_blocks_for_free(request)
        self._prepare_for_free(request)
        blocks: list[KVCacheBlock] = []
        for manager in self.single_type_managers:
            blocks.extend(manager.pop_blocks_for_free(request.request_id))
        return blocks

    def reset_prefix_cache(self) -> bool:
        ok = super().reset_prefix_cache()
        if ok and self._checkpoint_index is not None:
            self._checkpoint_index.reset()
            self._indexed_up_to.clear()
            self._last_shared_boundary.clear()
        return ok

    def find_connector_cache_hits(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], tuple[int, ...]]:
        """Find per-group cache hits from the checkpoint prefix onward."""
        if num_request_tokens is None:
            num_request_tokens = max_cache_hit_length + 1
        alignment = self._cache_hit_alignment_tokens
        end = round_down(
            min(max_cache_hit_length, len(block_hashes) * self.hash_block_size),
            alignment,
        )
        managers = self.single_type_managers
        blocks: list[list[KVCacheBlock]] = [[] for _ in managers]
        idx = self._checkpoint_index
        if idx is not None:
            node = idx.find_checkpoint(block_hashes, end, alignment)
            start = idx.resolve_checkpoint_blocks(
                node, block_hashes, num_request_tokens, managers, blocks, local=False
            )
        else:
            start = 0

        hit_lengths = [0] * len(managers)
        for group in self.attention_groups:
            pool = managers[group.group_ids[0]].block_pool
            hit = extend_group_hit(
                group,
                pool,
                block_hashes,
                0 if idx is None or group in self.draft_groups else start,
                end,
                alignment,
                num_request_tokens,
                blocks,
            )
            for gid in group.group_ids:
                hit_lengths[gid] = hit
        return tuple(blocks), tuple(hit_lengths)

    find_longest_cache_hit_per_group = find_connector_cache_hits


def get_radix_kv_cache_coordinator(
    kv_cache_config: KVCacheConfig,
    max_model_len: int,
    max_in_flight_tokens: int,
    enable_caching: bool,
    enable_kv_cache_events: bool,
    dcp_world_size: int,
    scheduler_block_size: int,
    hash_block_size: int,
    metrics_collector: KVCacheMetricsCollector | None = None,
    num_hash_lookahead_tokens: int = 0,
    allow_partial_hash_hits: bool = True,
) -> KVCacheCoordinator:
    """Build a radix coordinator, or fall back for disabled/custom layouts."""
    groups = kv_cache_config.kv_cache_groups
    if not enable_caching or not any(group.prefix_cacheable for group in groups):
        return KVCacheCoordinatorNoPrefixCache(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
    if not supports_radix_managers(kv_cache_config):
        return get_kv_cache_coordinator(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            allow_partial_hash_hits=allow_partial_hash_hits,
        )
    if len(groups) == 1:
        return RadixUnitaryKVCacheCoordinator(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
    return RadixHybridKVCacheCoordinator(
        kv_cache_config,
        max_model_len,
        max_in_flight_tokens,
        enable_caching,
        enable_kv_cache_events,
        dcp_world_size=dcp_world_size,
        scheduler_block_size=scheduler_block_size,
        hash_block_size=hash_block_size,
        metrics_collector=metrics_collector,
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        allow_partial_hash_hits=allow_partial_hash_hits,
    )
