# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from itertools import islice
from typing import TYPE_CHECKING

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHashWithGroupId,
    KVCacheBlock,
)
from vllm.v1.hisparse.block_pool import SharedEventQueueBlockPool

if TYPE_CHECKING:
    from vllm.v1.core.snapshot_cache import SnapshotCache


class SnapshotBlockPool(BlockPool):
    """Evict resumable prefixes when the free queue runs out of blocks.

    Logical-key ownership variant: each pool selects one valid physical copy
    per live key in `_holder` and derives idle holds in `_held` solely from
    live keys and their holders. Reader references (`ref_cnt`) stay
    independent of snapshot holds.
    """

    use_block_based_apc = False
    snapshot_cache: SnapshotCache | None = None

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._holder: dict[BlockHashWithGroupId, KVCacheBlock] = {}
        self._held: dict[int, KVCacheBlock] = {}
        self._moving_hashes = False

    @property
    def max_snapshot_tokens(self) -> int:
        """Largest prefix seen since the snapshot index was last empty."""
        return self.snapshot_cache.max_tokens if self.snapshot_cache is not None else 0

    def is_key_held(self, key: BlockHashWithGroupId) -> bool:
        return key in self._holder

    def resolve_keys(self, keys: Sequence[BlockHashWithGroupId]) -> list[KVCacheBlock]:
        """Resolve a snapshot segment in order, including any unheld cached keys."""
        holder = self._holder
        try:
            return [holder[k] for k in keys]
        except KeyError:
            blocks = []
            for k in keys:
                block = holder.get(k)
                if block is None:
                    block = self.cached_block_hash_to_block.get_one_block(k)
                assert block is not None
                blocks.append(block)
            return blocks

    def _block_keys(self, block: KVCacheBlock) -> list[BlockHashWithGroupId]:
        if block.block_hash is None:
            return []
        keys = [block.block_hash]
        keys.extend(self.cached_block_hashes_by_block.get(block.block_id, ()))
        return keys

    def live_keys_on_block(self, block: KVCacheBlock) -> list[BlockHashWithGroupId]:
        """Return live keys currently held by `block` in this pool."""
        holder = self._holder
        key = block.block_hash
        if key is None or not holder:
            return []
        out = [key] if holder.get(key) is block else []
        secondary = self.cached_block_hashes_by_block.get(block.block_id)
        if secondary is not None:
            out.extend(k for k in secondary if holder.get(k) is block)
        return out

    def _wants_hold(self, block: KVCacheBlock) -> bool:
        holder = self._holder
        key = block.block_hash
        if key is None or not holder:
            return False
        if holder.get(key) is block:
            return True
        secondary = self.cached_block_hashes_by_block.get(block.block_id)
        return secondary is not None and any(holder.get(k) is block for k in secondary)

    def _sync_block(self, block: KVCacheBlock) -> None:
        """Keep an idle block off the free queue iff `_holder` selects it."""
        if block.ref_cnt != 0 or block.is_null:
            return
        if block.block_id in self._held:
            if not self._wants_hold(block):
                del self._held[block.block_id]
                if (
                    block.block_hash is None
                    and block.block_id not in self._reuse_watchers
                ):
                    self.free_block_queue.prepend_n([block])
                else:
                    self.free_block_queue.append(block)
        elif block.prev_free_block is not None and self._wants_hold(block):
            self.free_block_queue.remove(block)
            self._held[block.block_id] = block

    def _replacement_copy(
        self, key: BlockHashWithGroupId, *, min_tokens: int = 0
    ) -> KVCacheBlock | None:
        """Pick a valid cached replacement copy, preferring materialized active ones."""
        copies = [
            b
            for b in self.cached_block_hash_to_block.get_all_blocks(key)
            if b.block_hash is not None and (b.block_hash_num_tokens or 0) >= min_tokens
        ]
        if not copies:
            return None
        for b in copies:
            if b.ref_cnt and not self.is_block_unmaterialized(b):
                return b
        for b in copies:
            if not self.is_block_unmaterialized(b):
                return b
        return next((b for b in copies if b.ref_cnt), copies[0])

    def apply_key_changes(
        self,
        *,
        newly_live: Iterable[tuple[BlockHashWithGroupId, KVCacheBlock | None]] = (),
        dead: Iterable[BlockHashWithGroupId] = (),
    ) -> None:
        """Select a copy on the first owner and drop it on the last."""
        holder = self._holder
        for key, preferred in newly_live:
            if key in holder:
                continue
            if preferred is None or not self.cached_block_hash_to_block.contain(
                key, preferred.block_id
            ):
                preferred = self._replacement_copy(key)
            if preferred is not None:
                holder[key] = preferred
                self._sync_block(preferred)
        for key in dead:
            if (old := holder.pop(key, None)) is not None:
                self._sync_block(old)

    def _insert_block_hash(
        self,
        block_hash_with_group_id: BlockHashWithGroupId,
        block: KVCacheBlock,
        num_tokens: int | None,
    ) -> None:
        if block.block_hash is None and block.prev_free_block is not None:
            self.free_block_queue.move_to_end(block)
        super()._insert_block_hash(block_hash_with_group_id, block, num_tokens)
        if self._holder.get(block_hash_with_group_id) is block:
            self._sync_block(block)

    def _take_holds(self, block: KVCacheBlock, released: list[KVCacheBlock]) -> None:
        holder = self._holder
        for key in self._block_keys(block):
            cur = holder.get(key)
            if cur is not None and cur is not block and cur.ref_cnt == 0:
                holder[key] = block
                released.append(cur)

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        if not self._holder and not self._held:
            super().touch(blocks)
            return
        held = self._held
        released: list[KVCacheBlock] = []
        for block in blocks:
            if block.is_null:
                continue
            if block.ref_cnt == 0:
                self._num_free_blocks -= 1
                if held.pop(block.block_id, None) is None:
                    self.free_block_queue.remove(block)
                    if block.block_hash is not None:
                        self._take_holds(block, released)
            block.ref_cnt += 1
            if self.metrics_collector:
                self.metrics_collector.on_block_accessed(block)
        for block in released:
            self._sync_block(block)

    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None:
        if not self._holder:
            super().free_blocks(ordered_blocks)
            return
        blocks = list(ordered_blocks)
        super().free_blocks(blocks)
        for block in blocks:
            if block.pool is None or block.pool is self._weak_self:
                self._sync_block(block)

    def unpin_blocks(
        self,
        blocks: Iterable[KVCacheBlock],
        on_reuse: Callable[[KVCacheBlock], None],
    ) -> None:
        if not self._holder:
            super().unpin_blocks(blocks, on_reuse)
            return
        block_list = list(blocks)
        super().unpin_blocks(block_list, on_reuse)
        for block in block_list:
            self._sync_block(block)

    def move_block_hashes(
        self, src_block: KVCacheBlock, dst_block: KVCacheBlock
    ) -> list[BlockHashWithGroupId]:
        self._moving_hashes = True
        try:
            moved_hashes = super().move_block_hashes(src_block, dst_block)
        finally:
            self._moving_hashes = False
        # Redirect affected keys in O(1) without rewriting SnapshotNodes.
        holder = self._holder
        for key in moved_hashes:
            if holder.get(key) is src_block:
                holder[key] = dst_block
        self._sync_block(src_block)
        self._sync_block(dst_block)
        return moved_hashes

    def _remove_cached_block_hashes(
        self,
        block: KVCacheBlock,
        promoted_to: BlockHashWithGroupId | None = None,
    ) -> list[BlockHashWithGroupId]:
        min_tokens = block.block_hash_num_tokens or 0
        removed = super()._remove_cached_block_hashes(block, promoted_to)
        if not removed:
            return removed
        if self._held.pop(block.block_id, None) is not None:
            self.free_block_queue.prepend_n([block])
        if self._moving_hashes:
            return removed
        holder = self._holder
        for key in removed:
            if holder.get(key) is not block:
                continue
            if (
                other := self._replacement_copy(key, min_tokens=min_tokens)
            ) is not None:
                holder[key] = other
                self._sync_block(other)
                continue
            del holder[key]
            if self.snapshot_cache is not None:
                if promoted_to is not None and self.snapshot_cache.on_key_promoted(
                    self, key, promoted_to
                ):
                    holder.setdefault(promoted_to, block)
                    continue
                self.snapshot_cache.on_key_lost(self, key)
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
            if not block.ref_cnt and block_id not in self._held:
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
        if (
            self.snapshot_cache is not None
            and self.get_num_free_blocks() == self.num_gpu_blocks - 1
        ):
            self.snapshot_cache.clear()
        held = list(self._held.values())
        self._held.clear()
        self._holder.clear()
        if held:
            self.free_block_queue.prepend_n(held)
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
        preview = self.snapshot_cache.preview_evictions(limit)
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
