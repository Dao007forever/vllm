# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request-local store availability for the snapshot radix tree."""

from collections.abc import Collection, Iterator, Mapping, Sequence
from concurrent.futures import Executor, Future
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Protocol

from vllm.utils.math_utils import round_down, round_up
from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
from vllm.v1.core.kv_cache_utils import (
    BlockHashWithGroupId,
    KVCacheBlock,
    make_block_hash_with_group_id,
)
from vllm.v1.request import Request

# The (group, token end) address is private to this request. Only the
# group-scoped prefix hashes cross the store interface.
_Keys = dict[tuple[int, int], BlockHashWithGroupId]
_Sources = dict[BlockHashWithGroupId, KVCacheBlock | int | None]


@dataclass
class SnapshotLoadPlan:
    """A verified boundary and the slots that must be populated after allocation."""

    end: int
    remote: dict[tuple[int, int], BlockHashWithGroupId]
    local: dict[tuple[int, int], BlockHashWithGroupId]


class SnapshotStore(Protocol):
    """A store sees scoped hashes and destinations, never matching policy."""

    def lookup(
        self, keys: Sequence[BlockHashWithGroupId]
    ) -> Collection[BlockHashWithGroupId]:
        """Return the subset currently present. This does not pin the keys."""
        ...

    def load(self, destinations: Mapping[BlockHashWithGroupId, int]) -> bool:
        """Revalidate and copy into the specified block IDs in each key's pool.

        Return True only if all copies succeeded. All writes must have stopped
        on return, including on a miss or exception.
        """
        ...


class SnapshotStorePlanner:
    """Extend an HBM hit before admission. Only store lookups run off-thread."""

    def __init__(
        self,
        coordinator: KVCacheCoordinator,
        stores: Sequence[SnapshotStore],
        *,
        executor: Executor | None = None,
    ) -> None:
        cache = coordinator.snapshot_cache
        if cache is None:
            raise ValueError("Tiered lookup requires a snapshot index")
        self.coordinator = coordinator
        self.cache = cache
        self.stores = tuple(stores)
        self.executor = executor
        self.groups = {
            gid: group
            for group in (*cache.fixed_context_groups, *cache.optional_context_groups)
            for gid in group.group_ids
        }

    def _ranges(
        self, request: Request, local: int, limit: int
    ) -> Iterator[tuple[int, int, int, range]]:
        """Visit each complete block once, plus each candidate's partial tail.

        The start of each required context moves forward. Older holes stop
        mattering when they fall out of the window.
        """
        step = self.cache.step_tokens
        for pos in range(local + step, limit + 1, step):
            for gid, group in self.groups.items():
                first, end = group.get_required_context_block_range(
                    pos, request.num_tokens
                )
                start = max(first, (pos - step) // group.block_size)
                yield pos, gid, first, range(start, end)

    def _keys(self, request: Request, local: int, limit: int) -> _Keys:
        keys = {}
        for pos, gid, _, indices in self._ranges(request, local, limit):
            for i in indices:
                end = min((i + 1) * self.groups[gid].block_size, pos)
                h = request.block_hashes[end // self.cache.hash_block_size - 1]
                keys[gid, end] = make_block_hash_with_group_id(h, gid)
        # A request ending on a block boundary can still use that block
        # for a shorter hit when the final token must be recomputed.
        for gid, group in self.groups.items():
            end = round_up(limit, group.block_size)
            index = end // self.cache.hash_block_size
            if (
                end > limit
                and group.manager_cls.requires_full_context
                and index <= len(request.block_hashes)
            ):
                keys[gid, end] = make_block_hash_with_group_id(
                    request.block_hashes[index - 1], gid
                )
        return keys

    def _limit(self, request: Request, bound: int | None = None) -> int:
        return round_down(
            min(
                request.get_max_cache_hit_length(bound),
                len(request.block_hashes) * self.cache.hash_block_size,
            ),
            self.cache.step_tokens,
        )

    def lookup_keys(self, request: Request) -> tuple[BlockHashWithGroupId, ...]:
        """Launchable at arrival, before the scheduler knows the local hit."""
        if request.skip_reading_external_kv:
            return ()
        return tuple(self._keys(request, 0, self._limit(request)).values())

    def plan_async_load(
        self,
        request: Request,
        local: int,
        available: Collection[BlockHashWithGroupId],
    ) -> SnapshotLoadPlan | None:
        """Reconcile a completed probe with the current local hit.

        The V1 connector allocates a contiguous suffix. Already-local blocks
        inside that suffix require local copies into the assigned slots.
        """
        if request.skip_reading_external_kv or not available:
            return None
        limit = self._limit(request)
        if local >= limit:
            return None
        keys = self._keys(request, local, limit)
        sources = self._sources(keys, [], available=available)
        hit = self._longest_hit(request, local, limit, keys, sources)
        if hit <= local:
            return None
        plan = SnapshotLoadPlan(hit, {}, {})
        for gid, group in self.groups.items():
            size = group.block_size
            first, end = group.get_required_context_block_range(hit, request.num_tokens)
            for i in range(max(first, local // size), end):
                key = keys[gid, min((i + 1) * size, hit)]
                source = sources[key]
                assert source is not None
                destination = plan.remote if isinstance(source, int) else plan.local
                destination[gid, i] = key
        return plan if plan.remote else None

    def prefetch(self, request: Request, max_cache_hit_length: int) -> None:
        """Stage a verified extension in the local pools before admission."""
        if not self.stores or request.skip_reading_external_kv:
            return
        cache = self.cache
        limit = self._limit(request, max_cache_hit_length)
        if not limit:
            return
        # Parallel queries can start before the radix walk, at the cost of
        # asking about keys already in HBM. No tree state crosses threads.
        futures = []
        if self.executor is not None:
            keys = self._keys(request, 0, limit)
            probes = tuple(keys.values())
            futures = [
                self.executor.submit(store.lookup, probes) for store in self.stores
            ]

        if cache.optional_context_groups:
            # Draft windows depend on the remaining prompt length.
            tables, local, _ = self.coordinator.find_longest_cache_hit(
                request.block_hashes, limit, request.num_tokens
            )
        else:
            # The tree already holds the inherited prefix. Materialize it
            # only once, at admission, after choosing the combined hit.
            key = cache.find_snapshot(request.block_hashes, limit, cache.step_tokens)
            local = cache.nodes[key].num_tokens if key is not None else 0
            tables = tuple([] for _ in cache.block_pools)
        if local == limit:
            for future in futures:
                future.cancel()
            return
        if not futures:
            keys = self._keys(request, local, limit)

        sources = self._sources(keys, futures)
        hit = self._longest_hit(request, local, limit, keys, sources)
        if hit > local:
            self._load(request, tables, local, hit, keys, sources)

    def _sources(
        self,
        keys: _Keys,
        futures: list[Future[Collection[BlockHashWithGroupId]]],
        *,
        available: Collection[BlockHashWithGroupId] | None = None,
    ) -> _Sources:
        """Prefer materialized local copies, then stores in configured order."""
        sources: _Sources = {}
        missing = []
        aliases = {}
        for (gid, end), key in keys.items():
            pool = self.cache.block_pools[gid]
            logical = pool.logical_blocks.get(key)
            block = (
                logical.holder
                if logical
                else pool.cached_block_hash_to_block.get_one_block(key)
            )
            if block is None:
                missing.append(key)
                group = self.groups[gid]
                # Complete attention KV can serve its own shorter prefixes.
                # A recurrent checkpoint can only serve its exact boundary.
                if group.manager_cls.requires_full_context and end % group.block_size:
                    full = keys.get((gid, round_up(end, group.block_size)))
                    if full is not None:
                        aliases[gid, end] = full
            elif pool.is_block_unmaterialized(block):
                # A same-step write cannot be imported or replaced.
                block = None
            sources[key] = block

        def use_complete_blocks() -> None:
            for address, full in aliases.items():
                if sources[keys[address]] is None and sources[full] is not None:
                    keys[address] = full

        use_complete_blocks()
        if available is not None:
            for key in missing:
                if key in available:
                    sources[key] = 0
            use_complete_blocks()
            return sources

        for n, store in enumerate(self.stores):
            if aliases:
                needed = set(keys.values())
                missing = [k for k in missing if k in needed]
            if not missing:
                break
            try:
                found = set(futures[n].result() if futures else store.lookup(missing))
            except OSError:
                continue
            for key in missing:
                if key in found:
                    sources[key] = n
            missing = [key for key in missing if key not in found]
            use_complete_blocks()
        return sources

    def _longest_hit(
        self, request: Request, local: int, limit: int, keys: _Keys, sources: _Sources
    ) -> int:
        # A missing checkpoint need not invalidate a later one. A missing
        # complete attention block invalidates every hit that still reads it.
        gap = [-1] * len(self.cache.block_pools)
        invalid: set[int] = set()
        for pos, gid, first, indices in self._ranges(request, local, limit):
            size = self.groups[gid].block_size
            for i in indices:
                end = min((i + 1) * size, pos)
                source = sources[keys[gid, end]]
                if source is None:
                    if end % size == 0:
                        gap[gid] = i
                    invalid.add(pos)
            if gap[gid] >= first:
                invalid.add(pos)
        for hit in range(limit, local, -self.cache.step_tokens):
            if hit not in invalid:
                return hit
        return local

    def _load(
        self,
        request: Request,
        tables: tuple[list[KVCacheBlock], ...],
        local: int,
        hit: int,
        keys: _Keys,
        sources: _Sources,
    ) -> None:
        jobs: list[dict[BlockHashWithGroupId, int]] = [{} for _ in self.stores]
        pending: dict[int, list[tuple[int, BlockHashWithGroupId, int]]] = {}
        with ExitStack() as held:
            # Protect all local source blocks before allocating in any pool.
            for gid, group in self.groups.items():
                pool = self.cache.block_pools[gid]
                size = group.block_size
                first, end = group.get_required_context_block_range(
                    hit, request.num_tokens
                )
                table = tables[gid]
                del table[local // size :]
                start = max(first, local // size)
                table.extend([pool.null_block] * (start - len(table)))
                for i in range(start, end):
                    key = keys[gid, min((i + 1) * size, hit)]
                    source = sources[key]
                    assert source is not None
                    if isinstance(source, int):
                        pending.setdefault(gid, []).append((i, key, source))
                        table.append(pool.null_block)
                    else:
                        table.append(source)
                borrowed = [b for b in table if not b.is_null]
                if borrowed:
                    pool.touch(borrowed)
                    held.callback(pool.free_blocks, borrowed)

            for gid, entries in pending.items():
                pool = self.cache.block_pools[gid]
                # Speculative loads must not evict the fallback snapshot.
                if len(entries) > pool.free_block_queue.num_free_blocks:
                    return
                allocated = pool.get_new_blocks(len(entries))
                held.callback(pool.free_blocks, allocated)
                for (i, key, n), dst in zip(entries, allocated):
                    tables[gid][i] = dst
                    jobs[n][key] = dst.block_id

            try:
                for store, job in zip(self.stores, jobs):
                    if job and not store.load(job):
                        return
            except OSError:
                return

            # Publish only after all sources have succeeded.
            for gid, entries in pending.items():
                pool = self.cache.block_pools[gid]
                size = self.groups[gid].block_size
                last, key, _ = entries[-1]
                # Existing blocks are skipped by the materialized write path.
                partial = key != keys.get((gid, (last + 1) * size))
                pool.cache_full_blocks(
                    request,
                    tables[gid],
                    entries[0][0],
                    last + 1 - int(partial),
                    size,
                    gid,
                    materialized=True,
                )
                if partial:
                    pool.cache_partial_block(
                        request, tables[gid][last], hit, gid, size, materialized=True
                    )
            self.coordinator._cache_snapshot(request, hit, loaded_tables=tables)
