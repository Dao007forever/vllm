# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block pool whose prefix cache is a radix tree of resumable checkpoints."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_block_hash,
)
from vllm.v1.core.radix_checkpoint_index import RadixCheckpointIndex
from vllm.v1.kv_cache_interface import PrefixLookupGroup
from vllm.v1.request import Request


class RadixBlockPool(BlockPool):
    """BlockPool that evicts whole checkpoints in eviction-policy order.

    Each live key has one held copy, recorded in `_holder`: the copy in the
    block table of the request whose checkpoint made the key live, moved to
    the copy a hit uses when the held one is idle, or to another copy when
    the held one loses the key. An idle held copy is kept off the free queue
    but counts as free. When the free queue runs short, the pool evicts the
    policy's victims until it is long enough; blocks no checkpoint needs any
    more join the free queue and keep their hash until reused. The free queue
    therefore only holds blocks no checkpoint needs, in plain LRU order.

    Until `enable_checkpoints` is called, it behaves exactly like `BlockPool`.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._tree: RadixCheckpointIndex | None = None
        self._window_groups: tuple[PrefixLookupGroup, ...] = ()
        self._held: dict[int, KVCacheBlock] = {}
        self._holder: dict[BlockHashWithGroupId, KVCacheBlock] = {}
        self._moving_hashes = False

    # Checkpoints.

    def enable_checkpoints(
        self,
        prefix_groups: tuple[PrefixLookupGroup, ...],
        window_groups: tuple[PrefixLookupGroup, ...],
        alignment_tokens: int,
    ) -> None:
        self._tree = RadixCheckpointIndex(
            self.cached_block_hash_to_block,
            self._holder,
            prefix_groups,
            window_groups,
            alignment_tokens,
            self.hash_block_size,
        )
        self._window_groups = window_groups

    @property
    def checkpoints_enabled(self) -> bool:
        return self._tree is not None

    @property
    def max_checkpoint_tokens(self) -> int:
        assert self._tree is not None
        return self._tree.max_tokens

    @property
    def checkpoint_stride(self) -> int:
        """Dense checkpoint stride when no retention interval is set."""
        assert self._tree is not None
        return self._tree.dense_checkpoint_stride

    def add_checkpoint(
        self,
        request: Request,
        num_tokens: int,
        *,
        is_decode: bool,
        is_branch_point: bool = False,
        own_blocks: Sequence[Sequence[KVCacheBlock]] = (),
    ) -> BlockHash | None:
        """Record that `request` can resume at `num_tokens`; return its key.

        A prompt checkpoint stays pinned for the request until it is freed.
        `own_blocks` are the request's block tables. A key the checkpoint
        makes live is held in the request's own copy when several blocks
        carry it.
        """
        assert self._tree is not None
        node, changed = self._tree.index_checkpoint(
            request,
            num_tokens,
            is_decode=is_decode,
            is_branch_point=is_branch_point,
        )
        self._apply_key_changes(changed, own_blocks)
        return None if node is None else node.key

    def find_checkpoint(
        self, block_hashes: Sequence[BlockHash], max_tokens: int, alignment: int
    ) -> int:
        """Length of the longest checkpoint of `block_hashes`, or 0."""
        assert self._tree is not None
        node = self._tree.find_checkpoint(block_hashes, max_tokens, alignment)
        return 0 if node is None else node.num_tokens

    def find_checkpoint_and_prefix(
        self,
        block_hashes: Sequence[BlockHash],
        hit_limit: int,
        max_tokens: int,
        alignment: int,
    ) -> tuple[int, int]:
        """Longest resumable checkpoint <= `hit_limit` and deepest in-tree
        prefix <= `max_tokens`."""
        assert self._tree is not None
        node, matched = self._tree.find_checkpoint_and_prefix(
            block_hashes, hit_limit, max_tokens, alignment
        )
        return (0 if node is None else node.num_tokens), matched

    def drop_checkpoint(self, key: BlockHash) -> None:
        """Stop offering the checkpoint at `key` as a hit."""
        assert self._tree is not None
        self._apply_key_changes(self._tree.evict_window(key))

    def acquire_checkpoint(
        self,
        request_id: str,
        new_computed_blocks: Sequence[Sequence[KVCacheBlock]],
    ) -> None:
        """Touch and soft-pin the checkpoint whose blocks a request adopted."""
        tree = self._tree
        assert tree is not None
        for group in self._window_groups:
            blocks = new_computed_blocks[group.group_ids[0]]
            if not blocks or blocks[-1].is_null or blocks[-1].block_hash is None:
                continue
            for key in self._block_keys(blocks[-1]):
                if tree.has_checkpoint(cand := get_block_hash(key)):
                    tree.on_hit_admitted(request_id, cand)
                    return

    def release_checkpoints(
        self, request_id: str, *, preempted: bool
    ) -> BlockHash | None:
        """Drop the request's pins; return its longest prompt checkpoint."""
        assert self._tree is not None
        key, changed = self._tree.on_request_finished(request_id, preempted=preempted)
        self._apply_key_changes(changed)
        return key

    def mark_turn_tip(self, key: BlockHash) -> None:
        assert self._tree is not None
        self._tree.mark_turn_tip(key)

    # Block ownership.

    def get_num_free_blocks(self) -> int:
        return self.free_block_queue.num_free_blocks + len(self._held)

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        queue = self.free_block_queue
        if queue.num_free_blocks < num_blocks <= self.get_num_free_blocks():
            while queue.num_free_blocks < num_blocks:
                self._evict_next()
        return super().get_new_blocks(num_blocks)

    def free_blocks(
        self, ordered_blocks: Iterable[KVCacheBlock], evict_first: bool = False
    ) -> None:
        if not self._holder:
            super().free_blocks(ordered_blocks, evict_first)
            return
        blocks = list(ordered_blocks)
        super().free_blocks(blocks, evict_first)
        for block in blocks:
            self._sync_block(block)

    def unpin_blocks(
        self,
        blocks: Iterable[KVCacheBlock],
        on_reuse: Callable[[KVCacheBlock], None],
    ) -> None:
        if not self._holder:
            super().unpin_blocks(blocks, on_reuse)
            return
        blocks = list(blocks)
        super().unpin_blocks(blocks, on_reuse)
        for block in blocks:
            self._sync_block(block)

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        held = self._held
        if not held:
            super().touch(blocks)
            return
        released: list[KVCacheBlock] = []
        for block in blocks:
            if block.is_null:
                continue
            if block.ref_cnt == 0 and held.pop(block.block_id, None) is None:
                self.free_block_queue.remove(block)
                if block.block_hash is not None:
                    self._take_holds(block, released)
            block.ref_cnt += 1
            if self.metrics_collector:
                self.metrics_collector.on_block_accessed(block)
        for block in released:
            self._sync_block(block)

    def _take_holds(self, block: KVCacheBlock, released: list[KVCacheBlock]) -> None:
        """Make `block` the held copy of its keys held by an idle duplicate,
        which goes to `released`."""
        holder = self._holder
        for key in self._block_keys(block):
            cur = holder.get(key)
            if cur is not None and cur is not block and cur.ref_cnt == 0:
                holder[key] = block
                released.append(cur)

    def move_block_hashes(
        self, src_block: KVCacheBlock, dst_block: KVCacheBlock
    ) -> None:
        # The keys survive on `dst_block`, so no checkpoint loses them; only
        # the held copy moves.
        self._moving_hashes = True
        try:
            super().move_block_hashes(src_block, dst_block)
        finally:
            self._moving_hashes = False
        if dst_block.block_hash is None:
            return
        holder = self._holder
        for key in self._block_keys(dst_block):
            if holder.get(key) is src_block:
                holder[key] = dst_block
        self._sync_block(dst_block)

    def _remove_cached_block_hashes(
        self,
        block: KVCacheBlock,
        promoted_to: BlockHashWithGroupId | None = None,
    ) -> list[BlockHashWithGroupId]:
        removed = super()._remove_cached_block_hashes(block, promoted_to)
        tree = self._tree
        if tree is None or not removed:
            return removed
        if self._held.pop(block.block_id, None) is not None:
            self.free_block_queue.prepend_n([block])
        if self._moving_hashes:
            return removed
        holder = self._holder
        for key in removed:
            if holder.get(key) is not block:
                continue
            if (other := self._replacement_copy(key)) is not None:
                holder[key] = other
                self._sync_block(other)
                continue
            del holder[key]
            changed = tree.on_key_removed(key, promoted_to)
            if promoted_to is not None and promoted_to in changed:
                # The promoted key is inserted on `block` right after this.
                holder.setdefault(promoted_to, block)
            self._apply_key_changes(changed)
        return removed

    def reset_prefix_cache(self) -> bool:
        held = list(self._held.values())
        if not super().reset_prefix_cache():
            return False
        if held:
            self._held.clear()
            self.free_block_queue.prepend_n(held)
        self._holder.clear()
        if self._tree is not None:
            self._tree.reset()
        return True

    def _evict_next(self) -> None:
        tree = self._tree
        assert tree is not None and self._held
        changed = tree.evict_one()
        if changed is not None:
            self._apply_key_changes(changed)
            return
        # Only nodes kept for their descendants or pins are left: release the
        # oldest held block and drop whatever needs it.
        block = next(iter(self._held.values()))
        holder = self._holder
        changed = []
        for key in self._block_keys(block):
            if holder.get(key) is block:
                del holder[key]
                changed += tree.on_key_removed(key)
        self._apply_key_changes(changed)
        self._sync_block(block)
        assert block.block_id not in self._held

    def _block_keys(self, block: KVCacheBlock) -> list[BlockHashWithGroupId]:
        assert block.block_hash is not None
        keys = [block.block_hash]
        keys.extend(self.cached_block_hashes_by_block.get(block.block_id, ()))
        return keys

    def _wants_hold(self, block: KVCacheBlock) -> bool:
        """Whether `block` is the held copy of a live key."""
        holder = self._holder
        key = block.block_hash
        if key is None or not holder:
            return False
        if holder.get(key) is block:
            return True
        secondary = self.cached_block_hashes_by_block.get(block.block_id)
        return secondary is not None and any(holder.get(k) is block for k in secondary)

    def _replacement_copy(self, key: BlockHashWithGroupId) -> KVCacheBlock | None:
        """Another copy of `key` to hold, preferring one in use."""
        copies = self.cached_block_hash_to_block.get_all_blocks(key)
        return next((b for b in copies if b.ref_cnt), copies[0] if copies else None)

    def _sync_block(self, block: KVCacheBlock) -> None:
        """Hold an idle block iff a live checkpoint needs it."""
        if block.ref_cnt != 0 or block.is_null:
            return
        if block.block_id in self._held:
            if not self._wants_hold(block):
                del self._held[block.block_id]
                if block.block_hash is None:
                    self.free_block_queue.prepend_n([block])
                else:
                    self.free_block_queue.append(block)
        elif block.prev_free_block is not None and self._wants_hold(block):
            self.free_block_queue.remove(block)
            self._held[block.block_id] = block

    def _apply_key_changes(
        self,
        keys: list[BlockHashWithGroupId],
        own_blocks: Sequence[Sequence[KVCacheBlock]] = (),
    ) -> None:
        """Pick or drop the held copy of keys that became live or died, then
        re-sync their idle blocks. A new key's held copy is the one in
        `own_blocks` if several blocks carry the key, else the first."""
        if not keys:
            return
        tree = self._tree
        assert tree is not None
        holder = self._holder
        get_all_blocks = self.cached_block_hash_to_block.get_all_blocks
        own_ids: set[int] | None = None
        for key in keys:
            copies = get_all_blocks(key)
            if not tree.is_key_live(key):
                if (old := holder.pop(key, None)) is not None:
                    self._sync_block(old)
            elif key not in holder and copies:
                chosen = copies[0]
                if len(copies) > 1 and own_blocks:
                    if own_ids is None:
                        own_ids = {b.block_id for blks in own_blocks for b in blks}
                    chosen = next((b for b in copies if b.block_id in own_ids), chosen)
                holder[key] = chosen
            for block in copies:
                self._sync_block(block)

    def check_invariants(self) -> None:
        """Assert hold invariants and the tree's own (for testing)."""
        assert self._tree is not None
        self._tree.check_invariants()
        assert self._holder.keys() == self._tree.live_keys.keys()
        contain = self.cached_block_hash_to_block.contain
        for key, block in self._holder.items():
            assert contain(key, block.block_id)
        for block_id, block in self._held.items():
            assert block.block_id == block_id and block.ref_cnt == 0
            assert block.prev_free_block is None and self._wants_hold(block)
        for block in self.free_block_queue.get_all_free_blocks():
            assert block.block_id not in self._held and not self._wants_hold(block)
