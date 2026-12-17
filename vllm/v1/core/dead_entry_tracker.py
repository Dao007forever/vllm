# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Find prefix-cache entries that can no longer serve a hit, and evict them
first.

A hybrid model with full-attention groups A, state groups S (Mamba) and
sliding-window groups W, all at one block size, can only hit at a position p
that

* has every A block up to p cached (in every A group),
* has a cached state at p in every S group, and
* has, in every W group, the blocks of the window ending at p cached: the
  last `cdiv(sliding_window - 1, block_size)` blocks up to p, or every block
  from the start if p is closer to it.

A position whose states and windows are cached is *usable*. Without S groups
the windows are the state. The tracker keeps one node per usable position,
keyed by the request's block hash at p:

* its parent is the nearest node above it on the same hash chain;
* its *delta* is the A hashes from its parent (exclusive) to p;
* its *state* is the S and W hashes a resume at p reads.

A node is live while it is usable or has a live child. Each entry (hash in a
group) counts the live nodes that need it: a live node needs its delta, a
usable node also its state. An entry no live node needs can never serve a
hit. Deltas of nodes on different branches may overlap; the counts handle it.

Nothing is uncached: a dead entry's idle blocks move ahead of every LRU-cached
block (behind the uncached ones), so they are reused first but stay findable
until then, and junction detection (an A prefix deeper than the hybrid hit)
keeps seeing them. If an entry is needed again, its blocks return to normal
LRU order. A wrong verdict therefore only changes eviction order, never what
can hit, and usability is checked conservatively: a position is recognized
when a state or window block is cached on the inserting request's own chain.

Losing the last cached copy of an A entry kills every node whose delta holds
it and their descendants; losing a state or window entry makes the nodes that
read it unusable. Cascades run over nodes, not blocks.

An A or W block that holds a second cached copy of an entry is redundant: a
hit takes any copy. When one is released, one copy is kept (a written copy a
request holds, else the released one, the most recent, else any idle written
copy) and the other idle copies are uncached and go to the front of the free
queue. Mamba states are left alone: the copy a running request holds can
still be rewritten or moved.

Hooks are called by BlockPool while it mutates its queues, so they only record
work (and update counts); `drain` acts on it at a safe point.
"""

import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_group_id,
    make_block_hash_with_group_id,
)

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool

logger = init_logger(__name__)

# Seconds between two log lines with the freed counts.
_LOG_INTERVAL_S = 60.0

# Indices into `DeadEntryTracker.num_freed`.
FREED_ATTN, FREED_STATE, FREED_SWA = 0, 1, 2


def _as_tuple(groups: int | Iterable[int]) -> tuple[int, ...]:
    return (groups,) if isinstance(groups, int) else tuple(groups)


class Node:
    """A usable position (or a formerly usable one with live children)."""

    __slots__ = ("key", "parent", "children", "delta", "state", "usable")

    def __init__(
        self,
        key: BlockHash,
        parent: "Node | None",
        delta: list[BlockHashWithGroupId],
        state: list[BlockHashWithGroupId],
    ) -> None:
        self.key = key
        self.parent = parent
        self.children: set[Node] = set()
        self.delta = delta
        self.state = state
        self.usable = True


class DeadEntryTracker:
    def __init__(
        self,
        block_pool: "BlockPool",
        attn_group_ids: int | Iterable[int],
        state_group_ids: int | Iterable[int],
        swa_window_blocks: dict[int, int] | None = None,
    ):
        """Track the given groups of `block_pool`.

        Args:
            block_pool: The pool all tracked groups allocate from.
            attn_group_ids: Full-attention groups.
            state_group_ids: Mamba groups. May be empty if there are
                sliding-window groups: a position is then usable once its
                windows are complete.
            swa_window_blocks: Sliding-window groups, each with the number of
                contiguous blocks a hit needs (`cdiv(window - 1,
                block_size)`).

        """
        self.block_pool = block_pool
        self.attn = _as_tuple(attn_group_ids)
        self.states = _as_tuple(state_group_ids)
        self.swa_window_blocks = dict(swa_window_blocks or {})
        assert self.attn and (self.states or self.swa_window_blocks)
        assert all(n >= 1 for n in self.swa_window_blocks.values())
        self._tracked = frozenset((*self.attn, *self.states, *self.swa_window_blocks))
        # Cached copies per entry.
        self.cached: defaultdict[BlockHashWithGroupId, int] = defaultdict(int)
        # Live nodes that need each entry.
        self.refs: defaultdict[BlockHashWithGroupId, int] = defaultdict(int)
        self.nodes: dict[BlockHash, Node] = {}
        # Nodes whose delta (A) or state (S, W) holds an entry.
        self._delta_nodes: defaultdict[BlockHashWithGroupId, set[Node]] = defaultdict(
            set
        )
        self._state_nodes: defaultdict[BlockHashWithGroupId, set[Node]] = defaultdict(
            set
        )
        # Work recorded by the hooks.
        self._inserted: list[tuple[int, Sequence[BlockHash], int]] = []
        self._lost: list[BlockHashWithGroupId] = []
        self._released: list[KVCacheBlock] = []
        self._duplicates: list[KVCacheBlock] = []
        # Entries whose count reached 0 or left 0 during this drain.
        self._to_zero: set[BlockHashWithGroupId] = set()
        self._from_zero: set[BlockHashWithGroupId] = set()
        # Dead blocks moved ahead of the LRU-cached ones, entries kept.
        self._queued: set[int] = set()
        self._draining = False
        self.num_freed = [0, 0, 0]  # [attention blocks, states, W blocks]
        self.num_duplicates_freed = 0
        self.num_requeued = 0
        self._num_logged = [0, 0, 0]
        self._num_duplicates_logged = 0
        self._last_log = time.monotonic()

    # ---- hooks (record only) -------------------------------------------
    def on_insert(self, group_id: int, block_hashes: Sequence[BlockHash], unit: int):
        """`block_hashes[unit]` (a request's hashes, one per block) was
        cached in `group_id`."""
        if group_id not in self._tracked:
            return
        self.cached[make_block_hash_with_group_id(block_hashes[unit], group_id)] += 1
        if group_id not in self.attn:
            self._inserted.append((group_id, block_hashes, unit))

    def on_remove(self, group_id: int, block_hash: BlockHash, rekey: bool = False):
        """A cache entry went away."""
        if group_id not in self._tracked:
            return
        key = make_block_hash_with_group_id(block_hash, group_id)
        count = self.cached.get(key, 0) - 1
        if count > 0:
            self.cached[key] = count
            return
        self.cached.pop(key, None)
        if key in self._delta_nodes or key in self._state_nodes:
            self._lost.append(key)

    def on_release(
        self,
        group_id: int,
        block_hash: BlockHash,
        block: KVCacheBlock | None = None,
    ):
        """A block's last reference went away (e.g. a request finished, or a
        W block slid out of a running request's window)."""
        if group_id not in self._tracked or block is None:
            return
        self._queued.discard(block.block_id)
        self._released.append(block)
        key = make_block_hash_with_group_id(block_hash, group_id)
        if group_id not in self.states and self.cached.get(key, 0) > 1:
            self._duplicates.append(block)

    def on_lru_evict(self, block: KVCacheBlock) -> None:
        """LRU is reusing the cached `block` (`BlockPool.get_new_blocks`)."""
        self._queued.discard(block.block_id)

    def reset(self):
        self.__init__(  # type: ignore[misc]
            self.block_pool, self.attn, self.states, self.swa_window_blocks
        )

    # ---- node bookkeeping ------------------------------------------------
    def _ref(self, key: BlockHashWithGroupId) -> None:
        count = self.refs[key] + 1
        self.refs[key] = count
        if count == 1:
            self._from_zero.add(key)

    def _unref(self, key: BlockHashWithGroupId) -> None:
        count = self.refs[key] - 1
        if count > 0:
            self.refs[key] = count
            return
        del self.refs[key]
        self._to_zero.add(key)

    def _is_usable(self, block_hashes: Sequence[BlockHash], unit: int) -> bool:
        block_hash = block_hashes[unit]
        for g in self.states:
            if not self.cached.get(make_block_hash_with_group_id(block_hash, g)):
                return False
        for g, window in self.swa_window_blocks.items():
            for k in range(window):
                if unit - k < 0:
                    break  # reached the start of the sequence
                key = make_block_hash_with_group_id(block_hashes[unit - k], g)
                if not self.cached.get(key):
                    return False
        return True

    def _state_keys(
        self, block_hashes: Sequence[BlockHash], unit: int
    ) -> list[BlockHashWithGroupId]:
        keys = [
            make_block_hash_with_group_id(block_hashes[unit], g) for g in self.states
        ]
        for g, window in self.swa_window_blocks.items():
            for k in range(window):
                if unit - k < 0:
                    break
                keys.append(make_block_hash_with_group_id(block_hashes[unit - k], g))
        return keys

    def _check(self, block_hashes: Sequence[BlockHash], unit: int) -> None:
        """Make the position at `unit` of the request a usable node if its
        states and windows are cached."""
        if not 0 <= unit < len(block_hashes):
            return
        node = self.nodes.get(block_hashes[unit])
        if node is not None and node.usable:
            return
        if not self._is_usable(block_hashes, unit):
            return
        state = self._state_keys(block_hashes, unit)
        if node is not None:
            # A formerly usable position kept for its children.
            node.state = state
            self._set_usable(node)
            return
        parent = None
        start = 0
        for k in range(unit - 1, -1, -1):
            parent = self.nodes.get(block_hashes[k])
            if parent is not None:
                start = k + 1
                break
        delta = [
            make_block_hash_with_group_id(block_hashes[k], g)
            for k in range(start, unit + 1)
            for g in self.attn
        ]
        node = Node(block_hashes[unit], parent, delta, state)
        self.nodes[node.key] = node
        if parent is not None:
            parent.children.add(node)
        for key in delta:
            self._ref(key)
            self._delta_nodes[key].add(node)
        node.usable = False
        self._set_usable(node)

    def _set_usable(self, node: Node) -> None:
        node.usable = True
        for key in node.state:
            self._ref(key)
            self._state_nodes[key].add(node)

    def _set_unusable(self, node: Node) -> None:
        if not node.usable:
            return
        node.usable = False
        for key in node.state:
            self._unref(key)
            nodes = self._state_nodes.get(key)
            if nodes is not None:
                nodes.discard(node)
                if not nodes:
                    del self._state_nodes[key]
        self._maybe_die(node)

    def _detach(self, node: Node) -> None:
        """Drop a node that is neither usable nor has children."""
        assert not node.usable and not node.children
        del self.nodes[node.key]
        for key in node.delta:
            self._unref(key)
            nodes = self._delta_nodes.get(key)
            if nodes is not None:
                nodes.discard(node)
                if not nodes:
                    del self._delta_nodes[key]
        if node.parent is not None:
            node.parent.children.discard(node)

    def _maybe_die(self, node: Node | None) -> None:
        while node is not None and not node.usable and not node.children:
            parent = node.parent
            self._detach(node)
            node = parent

    def _kill(self, node: Node) -> None:
        """`node`'s prefix lost an A entry: it and every node below it go."""
        if node.key not in self.nodes or self.nodes[node.key] is not node:
            return
        stack = [node]
        order: list[Node] = []
        while stack:
            cur = stack.pop()
            order.append(cur)
            stack.extend(cur.children)
        parent = node.parent
        for cur in reversed(order):  # children first
            self._set_unusable_no_cascade(cur)
            self._detach(cur)
        self._maybe_die(parent)

    def _set_unusable_no_cascade(self, node: Node) -> None:
        if not node.usable:
            return
        node.usable = False
        for key in node.state:
            self._unref(key)
            nodes = self._state_nodes.get(key)
            if nodes is not None:
                nodes.discard(node)
                if not nodes:
                    del self._state_nodes[key]

    # ---- freeing (lazy) --------------------------------------------------
    def _count_freed(self, group_id: int) -> None:
        if group_id in self.states:
            self.num_freed[FREED_STATE] += 1
        elif group_id in self.swa_window_blocks:
            self.num_freed[FREED_SWA] += 1
        else:
            self.num_freed[FREED_ATTN] += 1

    def _queue_if_dead(self, block: KVCacheBlock) -> None:
        if block.ref_cnt or block.block_hash is None:
            return
        if block.block_id in self._queued:
            return
        keys = self.block_pool.cached_block_keys(block)
        if not keys or any(self.refs.get(key) for key in keys):
            return
        if self.block_pool.queue_cached_block_first(block):
            self._queued.add(block.block_id)
            self._count_freed(get_group_id(keys[0]))

    def _requeue(self, key: BlockHashWithGroupId) -> None:
        for block in self.block_pool.cached_blocks_for(key):
            if block.block_id in self._queued and not block.ref_cnt:
                self._queued.discard(block.block_id)
                if self.block_pool.requeue_cached_block_last(block):
                    self.num_requeued += 1

    def _redundant(self, block: KVCacheBlock) -> bool:
        """Every entry of `block` has another cached copy."""
        pool = self.block_pool
        keys = pool.cached_block_keys(block)
        return bool(keys) and all(
            any(b is not block for b in pool.cached_blocks_for(key)) for key in keys
        )

    def _drop_duplicates(self, block: KVCacheBlock) -> None:
        """`block` was released while another copy of its entry is cached:
        keep one copy and move the redundant idle ones to the free-queue
        head. The kept copy must hold its contents (a copy cached for a step
        that has not run can still be uncached, e.g. by a preemption): one a
        request holds, else `block` (released last, so the most recent), else
        any idle written copy."""
        pool = self.block_pool
        if block.ref_cnt or block.block_hash is None or not self._redundant(block):
            return
        copies = {
            b.block_id: b
            for key in pool.cached_block_keys(block)
            for b in pool.cached_blocks_for(key)
            if b is not block
        }.values()
        written = [b for b in (*copies, block) if not pool.is_block_unmaterialized(b)]
        keeper = next((b for b in written if b.ref_cnt), None)
        if keeper is None and block in written:
            keeper = block
        if keeper is None and written:
            keeper = written[0]
        if keeper is None:
            return
        victims = [b for b in (*copies, block) if b is not keeper and not b.ref_cnt]
        for victim in victims:
            if self._redundant(victim) and pool.drop_cached_block(victim):
                self._queued.discard(victim.block_id)
                self.num_duplicates_freed += 1

    # ---- drain -----------------------------------------------------------
    def drain(self) -> None:
        """Act on the recorded events: update nodes, then move the blocks of
        entries no live node needs ahead of the LRU-cached ones."""
        if self._draining:
            return
        self._draining = True
        try:
            # Losses first: a node is not built on an entry that is gone.
            lost, self._lost = self._lost, []
            for key in lost:
                if self.cached.get(key):
                    continue  # cached again since
                if get_group_id(key) in self.attn:
                    for node in list(self._delta_nodes.get(key, ())):
                        self._kill(node)
                else:
                    for node in list(self._state_nodes.get(key, ())):
                        self._set_unusable(node)
            inserted, self._inserted = self._inserted, []
            for group_id, block_hashes, unit in inserted:
                if group_id in self.states:
                    self._check(block_hashes, unit)
                else:
                    for k in range(self.swa_window_blocks[group_id]):
                        self._check(block_hashes, unit + k)
            duplicates, self._duplicates = self._duplicates, []
            for block in duplicates:
                self._drop_duplicates(block)
            released, self._released = self._released, []
            for block in released:
                self._queue_if_dead(block)
            to_zero, self._to_zero = self._to_zero, set()
            from_zero, self._from_zero = self._from_zero, set()
            for key in from_zero:
                if self.refs.get(key):
                    self._requeue(key)
            for key in to_zero:
                if not self.refs.get(key):
                    for block in self.block_pool.cached_blocks_for(key):
                        self._queue_if_dead(block)
        finally:
            self._draining = False
        self._maybe_log()

    def _maybe_log(self) -> None:
        if (
            self.num_freed == self._num_logged
            and self.num_duplicates_freed == self._num_duplicates_logged
        ):
            return
        now = time.monotonic()
        if now - self._last_log < _LOG_INTERVAL_S:
            return
        self._last_log = now
        self._num_logged = list(self.num_freed)
        self._num_duplicates_logged = self.num_duplicates_freed
        logger.info(
            "Queued dead prefix-cache entries for eviction so far: %d attention "
            "blocks, %d Mamba states, %d sliding-window blocks; freed %d "
            "duplicate copies.",
            *self.num_freed,
            self.num_duplicates_freed,
        )

    # ---- inspection (tests) ----------------------------------------------
    def is_queued(self, block: KVCacheBlock) -> bool:
        return block.block_id in self._queued

    def live(self, key: BlockHashWithGroupId) -> bool:
        return bool(self.refs.get(key))

    def check(self) -> None:
        """Assert the counts match the nodes (tests)."""
        refs: defaultdict[BlockHashWithGroupId, int] = defaultdict(int)
        for node in self.nodes.values():
            assert node.usable or node.children, node.key
            for key in node.delta:
                refs[key] += 1
            if node.usable:
                for key in node.state:
                    refs[key] += 1
            for child in node.children:
                assert child.parent is node
        assert refs == self.refs, (refs, dict(self.refs))
