# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Radix-tree hybrid KV cache coordinator using unified manager APIs."""

from __future__ import annotations

from collections.abc import Sequence

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.kv_cache_coordinator import (
    HybridKVCacheCoordinator,
    KVCacheCoordinator,
    KVCacheCoordinatorNoPrefixCache,
    get_kv_cache_coordinator,
    replay_boundaries,
)
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
from vllm.v1.core.prefix_cache_lookup import (
    extend_full_context_hit,
    extend_group_hit,
    get_required_context_block_range,
    lookup_cached_blocks,
    replace_unmaterialized_tail,
    split_lookup_groups,
)
from vllm.v1.core.radix_block_pool import RadixBlockPool
from vllm.v1.core.radix_single_type_kv_cache_manager import (
    RadixMambaManager,
    RadixManagerMixin,
    create_radix_single_type_manager,
    resolve_radix_manager_cls,
    supports_radix_managers,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    ManagerConfig,
    PrefixLookupGroup,
)
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)

# Checkpoints a lookup drops for not resolving before it gives up.
_MAX_UNRESOLVED_CHECKPOINTS = 4


class RadixHybridKVCacheCoordinator(HybridKVCacheCoordinator):
    """Hybrid KV cache coordinator over a RadixBlockPool of checkpoints."""

    block_pool_cls = RadixBlockPool
    block_pool: RadixBlockPool
    create_single_type_manager = staticmethod(create_radix_single_type_manager)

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
    ):
        super().__init__(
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
        # Windows shorter than a scheduler block drop the state a decode
        # checkpoint at one boundary needs before decode reaches the next.
        self.short_windows = (
            [
                g
                for g in self.target_windows
                if issubclass(g.manager_cls, SlidingWindowManager)
                and g.manager_cls.sliding_window_reach(g.manager_config)
                < self.scheduler_block_size
            ]
            if self.retention_interval == 0
            else []
        )
        self._indexed_up_to: dict[str, int] = {}
        self._last_shared_boundary: dict[str, int] = {}
        self._decode_window_cached_at: dict[str, int] = {}
        if self._should_enable_checkpoints(enable_caching):
            self._enable_checkpoints()

    def verify_and_split_kv_cache_groups(self) -> None:
        """Look groups up by their radix manager class and DCP-scaled block size."""
        super().verify_and_split_kv_cache_groups()
        groups = []
        for g in self.attention_groups:
            radix_cls = resolve_radix_manager_cls(g.manager_cls) or g.manager_cls
            if radix_cls.prefix_cacheable(g.manager_config):
                config = ManagerConfig(radix_cls, g.manager_config.params)
                size = self.group_block_sizes[g.group_ids[0]]
                groups.append(PrefixLookupGroup(config, size, g.group_ids))
        self.attention_groups = groups

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        """Find the longest locally resumable prefix: a checkpoint, or the
        shared prefix boundary past it."""
        alignment = self._cache_hit_alignment_tokens
        if num_request_tokens is None:
            num_request_tokens = max_cache_hit_length + 1
        pool = self.block_pool
        if not pool.checkpoints_enabled:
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
        if self.draft_groups and pool.max_checkpoint_tokens > 0:
            limit = min(end, pool.max_checkpoint_tokens)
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

        hit, matched = self._find_resolved_checkpoint(
            block_hashes, limit, end, num_request_tokens, blocks
        )
        shared = hit
        if hit < end and self.limited_context_groups and self.full_context_groups:
            group = self.full_context_groups[0]
            fa_start = max(hit, round_down(matched, max(group.block_size, alignment)))
            shared = extend_full_context_hit(
                group, self.block_pool, block_hashes, fa_start, end, alignment
            )
            boundary = min(shared, limit)
            if (
                boundary > hit
                and self.retention_interval is not None
                and self._resolve_blocks_at(
                    boundary, block_hashes, num_request_tokens, blocks
                )
            ):
                hit = boundary
        for group in self.draft_groups:
            for gid in group.group_ids:
                del blocks[gid][cdiv(hit, group.block_size) :]
        return tuple(blocks), hit, shared - hit

    def _find_resolved_checkpoint(
        self,
        block_hashes: Sequence[BlockHash],
        hit_limit: int,
        max_length: int,
        num_request_tokens: int,
        blocks_by_group: list[list[KVCacheBlock]],
        *,
        local: bool = True,
    ) -> tuple[int, int]:
        """Longest checkpoint <= `hit_limit` whose blocks resolve into
        `blocks_by_group`, and deepest in-tree prefix <= `max_length`.

        A checkpoint that does not resolve is dropped so it stops shadowing
        shorter ones, and the matched prefix is recomputed after mutation.
        """
        pool = self.block_pool
        alignment = self._cache_hit_alignment_tokens
        for _ in range(_MAX_UNRESOLVED_CHECKPOINTS):
            hit, matched = pool.find_checkpoint_and_prefix(
                block_hashes, hit_limit, max_length, alignment
            )
            if not hit or self._resolve_blocks_at(
                hit, block_hashes, num_request_tokens, blocks_by_group, local=local
            ):
                return hit, matched
            pool.drop_checkpoint(block_hashes[hit // self.hash_block_size - 1])
            hit_limit = hit - 1
        return 0, 0

    def _resolve_blocks_at(
        self,
        hit_length: int,
        block_hashes: Sequence[BlockHash],
        num_request_tokens: int,
        blocks_by_group: list[list[KVCacheBlock]],
        *,
        local: bool = True,
    ) -> bool:
        """Fill `blocks_by_group` with every checkpointed group's blocks for
        resuming at `hit_length`; False if any are missing."""
        pool = self.block_pool
        managers = self.single_type_managers
        h = self.hash_block_size
        resolved: dict[int, list[KVCacheBlock]] = {}
        for group in self.full_context_groups:
            partial_key = (
                block_hashes[hit_length // h - 1]
                if local and hit_length % group.block_size != 0
                else None
            )
            for gid in group.group_ids:
                mgr = managers[gid]
                assert isinstance(mgr, RadixManagerMixin)
                blks = mgr.get_cached_blocks(block_hashes, 0, hit_length)
                if blks is None:
                    return False
                if partial_key is not None:
                    replace_unmaterialized_tail(pool, gid, blks, partial_key)
                resolved[gid] = blks
        for group in self.target_windows:
            if (
                not group.manager_cls.supports_fine_grained_hash_lookup
                and hit_length % group.block_size != 0
            ):
                return False
            first_b, _ = get_required_context_block_range(
                group, hit_length, num_request_tokens
            )
            for gid in group.group_ids:
                mgr = managers[gid]
                assert isinstance(mgr, RadixManagerMixin)
                blks = mgr.get_cached_blocks(block_hashes, first_b, hit_length)
                if blks is None:
                    return False
                resolved[gid] = [pool.null_block] * first_b + blks
        for gid, blks in resolved.items():
            blocks_by_group[gid] = blks
        return True

    def _should_enable_checkpoints(self, enable_caching: bool) -> bool:
        if not enable_caching:
            return False
        if not self.target_windows or not self.full_context_groups:
            return False
        if (reason := self._unsupported_checkpoint_layout()) is not None:
            logger.info_once("Radix prefix cache checkpoints disabled: %s.", reason)
            return False
        has_mamba = False
        all_wide_swa = True
        for group in self.attention_groups:
            cls = group.manager_cls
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

    def _unsupported_checkpoint_layout(self) -> str | None:
        """Why this layout cannot be checkpointed, or None if it can."""
        pools = {
            self.single_type_managers[gid].block_pool
            for g in self.attention_groups
            for gid in g.group_ids
        }
        if len(pools) != 1:
            return "KV cache groups use more than one block pool"
        for group in self.attention_groups:
            cls = group.manager_cls
            if self.single_type_managers[group.group_ids[0]].retains_longer_hit:
                return f"{cls.__name__} keeps longer hits for external lookup"
            if cls.prefix_replay_tokens(group.manager_config) > 0:
                return f"{cls.__name__} replays prefix tokens"
        return None

    def _enable_checkpoints(self) -> None:
        self.block_pool.enable_checkpoints(
            tuple(self.full_context_groups),
            tuple(self.target_windows),
            self._cache_hit_alignment_tokens,
        )
        for mgr in self.single_type_managers:
            if isinstance(mgr, RadixMambaManager):
                mgr.deprioritize_superseded_states = False

    def _cache_window(
        self, request: Request, pos: int, groups: Sequence[PrefixLookupGroup]
    ) -> None:
        managers = self.single_type_managers
        for group in groups:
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
        if not self.block_pool.checkpoints_enabled or num_local_computed_tokens <= 0:
            return
        self._indexed_up_to[request_id] = max(
            self._indexed_up_to.get(request_id, 0), num_local_computed_tokens
        )
        self.block_pool.acquire_checkpoint(request_id, new_computed_blocks)

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        super().cache_blocks(request, num_computed_tokens)
        pool = self.block_pool
        if not pool.checkpoints_enabled:
            return
        if self.short_windows:
            self._cache_decode_window(request)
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
                else pool.checkpoint_stride
            )
            first = (prev // stride + 1) * stride
            targets.extend(range(first, num_cacheable + 1, stride))

        bounds = replay_boundaries(
            request.num_prompt_tokens, pool.num_hash_lookahead_tokens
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
            own_blocks = self._own_blocks(req_id)
            for t in sorted(set(targets)):
                pool.add_checkpoint(
                    request,
                    t,
                    is_decode=False,
                    is_branch_point=(t == shared_aligned),
                    own_blocks=own_blocks,
                )
        if num_cacheable > prev:
            self._indexed_up_to[req_id] = num_cacheable

    def _cache_decode_window(self, request: Request) -> None:
        """Hash the short-window blocks a resume at the latest scheduler-block
        boundary past the prompt needs, before they leave the window, so the
        decode checkpoint recorded at free still finds them."""
        size = self.scheduler_block_size
        pos = round_down(
            request.num_computed_tokens - request.num_in_flight_tokens, size
        )
        req_id = request.request_id
        if (
            pos <= round_down(request.num_prompt_tokens, size)
            or pos > len(request.block_hashes) * self.hash_block_size
            or pos <= self._decode_window_cached_at.get(req_id, 0)
        ):
            return
        self._decode_window_cached_at[req_id] = pos
        self._cache_window(request, pos, self.short_windows)

    def _own_blocks(self, request_id: str) -> tuple[list[KVCacheBlock], ...]:
        return tuple(
            m.req_to_blocks.get(request_id, []) for m in self.single_type_managers
        )

    def _prepare_for_free(self, request: Request) -> None:
        for manager in self.single_type_managers:
            manager.cache_blocks_on_free(request)
        pool = self.block_pool
        if not pool.checkpoints_enabled:
            return
        req_id = request.request_id
        self._indexed_up_to.pop(req_id, None)
        self._last_shared_boundary.pop(req_id, None)
        self._decode_window_cached_at.pop(req_id, None)
        # Release pins before indexing decode so the decode tip is touched
        # after the prompt tip. Scheduler._preempt_request frees blocks while
        # status is still RUNNING (setting PREEMPTED right after); failed
        # remote KV loads free WAITING_FOR_REMOTE_KVS and are not preemptions.
        preempted = request.status in (RequestStatus.RUNNING, RequestStatus.PREEMPTED)
        max_prompt_key = pool.release_checkpoints(req_id, preempted=preempted)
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
                self._cache_window(
                    request, decode_boundary, self.limited_context_groups
                )
                decode_key = pool.add_checkpoint(
                    request,
                    decode_boundary,
                    is_decode=True,
                    own_blocks=self._own_blocks(req_id),
                )
        completed = request.status in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        )
        tip_key = decode_key if decode_key is not None else max_prompt_key
        if completed and tip_key is not None:
            pool.mark_turn_tip(tip_key)

    def free(self, request: Request) -> None:
        if not self.block_pool.checkpoints_enabled:
            super().free(request)
            return
        self._prepare_for_free(request)
        for manager in self.single_type_managers:
            manager.free(request.request_id)

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        if not self.block_pool.checkpoints_enabled:
            return super().pop_blocks_for_free(request)
        self._prepare_for_free(request)
        blocks: list[KVCacheBlock] = []
        for manager in self.single_type_managers:
            blocks.extend(manager.pop_blocks_for_free(request.request_id))
        return blocks

    def reset_prefix_cache(self) -> bool:
        ok = super().reset_prefix_cache()
        if ok:
            self._indexed_up_to.clear()
            self._last_shared_boundary.clear()
            self._decode_window_cached_at.clear()
        return ok

    def find_longest_cache_hit_per_group(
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
        enabled = self.block_pool.checkpoints_enabled
        start = 0
        if enabled:
            start, _ = self._find_resolved_checkpoint(
                block_hashes, end, end, num_request_tokens, blocks, local=False
            )

        hit_lengths = [0] * len(managers)
        for group in self.attention_groups:
            pool = managers[group.group_ids[0]].block_pool
            hit = extend_group_hit(
                group,
                pool,
                block_hashes,
                0 if not enabled or group in self.draft_groups else start,
                end,
                alignment,
                num_request_tokens,
                blocks,
            )
            for gid in group.group_ids:
                hit_lengths[gid] = hit
        return tuple(blocks), tuple(hit_lengths)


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
    if len(groups) > 1 and not supports_radix_managers(kv_cache_config):
        names = sorted(
            {
                g.manager_cls.__name__
                for g in groups
                if g.prefix_cacheable
                and resolve_radix_manager_cls(g.manager_cls) is None
            }
        )
        logger.info_once(
            "Radix prefix cache disabled: no radix variant of %s.", ", ".join(names)
        )
    if len(groups) == 1 or not supports_radix_managers(kv_cache_config):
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
