# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
)
from vllm.v1.hisparse.block_pool import SharedEventQueueBlockPool

if TYPE_CHECKING:
    from vllm.v1.core.snapshot_cache import SnapshotCache


@dataclass(slots=True, eq=False)
class LogicalBlock:
    """One pool-local key shared by all snapshots using its current holder."""

    key: BlockHashWithGroupId
    holder: KVCacheBlock
    owners: BlockHash | set[BlockHash] | None = None

    def add_owner(self, owner: BlockHash) -> None:
        if self.owners is None:
            self.owners = owner
        elif isinstance(self.owners, set):
            self.owners.add(owner)
        elif self.owners != owner:
            self.owners = {self.owners, owner}

    def remove_owner(self, owner: BlockHash) -> None:
        if isinstance(self.owners, set):
            self.owners.remove(owner)
            if len(self.owners) == 1:
                self.owners = next(iter(self.owners))
        else:
            assert self.owners == owner
            self.owners = None


class SnapshotBlockPool(BlockPool):
    """Select a holder per live key and keep idle holders off the free queue."""

    use_block_based_apc = False
    snapshot_cache: SnapshotCache | None = None

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.logical_blocks: dict[BlockHashWithGroupId, LogicalBlock] = {}
        # One hold per live key, regardless of how many snapshots own it.
        self.hold_counts = [0] * self.num_gpu_blocks

    @property
    def max_snapshot_tokens(self) -> int:
        """Largest prefix seen since the snapshot index was last empty."""
        return self.snapshot_cache.max_tokens if self.snapshot_cache is not None else 0

    def is_key_held(self, key: BlockHashWithGroupId) -> bool:
        return key in self.logical_blocks

    def logical_block(
        self, key: BlockHashWithGroupId, preferred: KVCacheBlock | None = None
    ) -> LogicalBlock:
        """Borrow a live handle or build an unowned one until insertion succeeds."""
        logical = self.logical_blocks.get(key)
        if logical is not None:
            return logical
        if (
            preferred is None
            or preferred.pool is not self._weak_self
            or not self.cached_block_hash_to_block.contain(key, preferred.block_id)
        ):
            preferred = self._replacement_copy(key)
            assert preferred is not None
        return LogicalBlock(key, preferred)

    def retain(self, logical: LogicalBlock, owner: BlockHash) -> None:
        if logical.owners is None:
            # Build and insert are synchronous. A second live handle would
            # leave the previous owners pointing at a stale physical copy.
            stored = self.logical_blocks.setdefault(logical.key, logical)
            assert stored is logical
            logical.owners = owner
            self._hold(logical.holder)
        else:
            logical.add_owner(owner)

    def release(self, logical: LogicalBlock, owner: BlockHash) -> None:
        logical.remove_owner(owner)
        if logical.owners is None:
            self.drop_logical_block(logical)

    def drop_logical_block(self, logical: LogicalBlock) -> None:
        del self.logical_blocks[logical.key]
        logical.owners = None
        self._unhold(logical.holder)

    def clear_logical_blocks(self) -> None:
        for logical in list(self.logical_blocks.values()):
            self.drop_logical_block(logical)

    def is_held(self, block: KVCacheBlock) -> bool:
        return self.hold_counts[block.block_id] > 0

    def _hold(self, block: KVCacheBlock) -> None:
        if block.prev_free_block is not None:
            self.free_block_queue.remove(block)
        self.hold_counts[block.block_id] += 1

    def _unhold(self, block: KVCacheBlock) -> None:
        assert self.is_held(block)
        self.hold_counts[block.block_id] -= 1
        if not block.ref_cnt and not self.is_held(block):
            if block.block_hash is None and block.block_id not in self._reuse_watchers:
                self.free_block_queue.prepend_n([block])
            else:
                self.free_block_queue.append(block)

    def _move_hold(self, logical: LogicalBlock, dst: KVCacheBlock) -> None:
        self._hold(dst)
        self._unhold(logical.holder)
        logical.holder = dst

    def _block_keys(self, block: KVCacheBlock) -> list[BlockHashWithGroupId]:
        if block.block_hash is None:
            return []
        keys = [block.block_hash]
        keys.extend(self.cached_block_hashes_by_block.get(block.block_id, ()))
        return keys

    def _replacement_copy(self, key: BlockHashWithGroupId) -> KVCacheBlock | None:
        # An exact key covers its prefix even if the old holder had a longer
        # primary key. Prefer materialized copies, then active readers.
        copies = self.cached_block_hash_to_block.get_all_blocks(key)
        if not copies:
            return None
        for b in copies:
            if b.ref_cnt and not self.is_block_unmaterialized(b):
                return b
        for b in copies:
            if not self.is_block_unmaterialized(b):
                return b
        return next((b for b in copies if b.ref_cnt), copies[0])

    def _insert_block_hash(
        self,
        block_hash_with_group_id: BlockHashWithGroupId,
        block: KVCacheBlock,
        num_tokens: int | None,
    ) -> None:
        if block.block_hash is None and block.prev_free_block is not None:
            self.free_block_queue.move_to_end(block)
        super()._insert_block_hash(block_hash_with_group_id, block, num_tokens)

    def _touch_free_block(self, block: KVCacheBlock) -> None:
        super()._touch_free_block(block)
        # Prefer the newly active copy over retaining a second, idle copy.
        for key in self._block_keys(block):
            logical = self.logical_blocks.get(key)
            if logical is not None and not logical.holder.ref_cnt:
                self._move_hold(logical, block)

    def move_block_hashes(
        self, src_block: KVCacheBlock, dst_block: KVCacheBlock
    ) -> list[BlockHashWithGroupId]:
        moved_hashes = super().move_block_hashes(src_block, dst_block)
        # Redirect affected keys in O(1) without rewriting SnapshotNodes.
        for key in moved_hashes:
            logical = self.logical_blocks.get(key)
            if logical is not None and logical.holder is src_block:
                self._move_hold(logical, dst_block)
        return moved_hashes

    def _remove_cached_block_hashes(
        self,
        block: KVCacheBlock,
        promoted_to: BlockHashWithGroupId | None = None,
    ) -> list[BlockHashWithGroupId]:
        removed = super()._remove_cached_block_hashes(block, promoted_to)
        for key in removed:
            logical = self.logical_blocks.get(key)
            if logical is None or logical.holder is not block:
                continue
            other = self._replacement_copy(key)
            if other is not None:
                self._move_hold(logical, other)
                continue
            assert self.snapshot_cache is not None
            if promoted_to is not None and self.snapshot_cache.on_key_promoted(
                self, logical, promoted_to
            ):
                continue
            self.snapshot_cache.on_key_lost(self, logical)
        return removed

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        """Allocate from the free queue, keeping excess eviction returns for later."""
        queue = self.free_block_queue
        if queue.num_free_blocks < num_blocks <= self.get_num_free_blocks():
            assert self.snapshot_cache is not None
            self.snapshot_cache.evict(self, num_blocks)
        return super().get_new_blocks(num_blocks)

    def evict_blocks(self, block_ids: set[int]) -> None:
        free, cached = [], []
        for block_id in block_ids:
            assert block_id < len(self.blocks), (
                f"Invalid block_id {block_id} >= {len(self.blocks)}. "
                f"This indicates a bug in the KV connector - workers should "
                f"only report block IDs that were allocated by the scheduler."
            )
            block = self.blocks[block_id]
            if block.block_hash is None:
                continue
            self._maybe_evict_cached_block(block)
            if not block.ref_cnt and not self.is_held(block):
                if block.prev_free_block is not None:
                    self.free_block_queue.remove(block)
                if block_id in self._reuse_watchers:
                    cached.append(block)
                else:
                    free.append(block)

        free.reverse()
        self.free_block_queue.prepend_n(free)
        self.free_block_queue.append_n(cached)

    def reset_prefix_cache(self) -> bool:
        if self.get_num_free_blocks() != self.num_gpu_blocks - 1:
            # A rejected reset must preserve the live handles and their holds.
            return super().reset_prefix_cache()
        if self.snapshot_cache is not None:
            self.snapshot_cache.clear()
        else:
            self.clear_logical_blocks()
        return super().reset_prefix_cache()

    def get_offload_candidates(self, target: int) -> list[KVCacheBlock]:
        """Estimate which idle blocks will be evicted. Empty blocks count too."""
        target = min(target, self.get_num_free_blocks())
        candidates = super().get_offload_candidates(target)
        remaining = target - self.free_block_queue.num_free_blocks
        if remaining <= 0:
            return candidates

        assert self.snapshot_cache is not None
        limit = 8 * target - len(candidates)
        preview = self.snapshot_cache.preview_evictions(limit, pool=self)
        seen = {b.block_id for b in candidates}
        for block in islice(preview, limit):
            if (
                block.pool is not self._weak_self
                or block.ref_cnt
                or block.block_id in seen
            ):
                continue
            seen.add(block.block_id)
            candidates.append(block)
            remaining -= 1
            if not remaining:
                break
        return candidates


class SnapshotSharedEventQueueBlockPool(SharedEventQueueBlockPool, SnapshotBlockPool):
    """HiSparse host pool with the same eviction policy as the device pool."""

    def __init__(self, *, event_owner: BlockPool, **kwargs) -> None:
        assert isinstance(event_owner, SnapshotBlockPool)
        super().__init__(event_owner=event_owner, **kwargs)
        self.snapshot_cache = event_owner.snapshot_cache
