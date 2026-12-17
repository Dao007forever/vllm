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
  last blocks up to p that hold the group's hit window, or every block from
  the start if p is closer to it.

The groups' managers declare which of these a hit reads
(`SingleTypeKVCacheManager.prefix_hit_reads`).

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
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, cast

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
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


def _suffix(group_id: int) -> bytes:
    """The bytes a group's keys end with (`key == block_hash + suffix`)."""
    return make_block_hash_with_group_id(BlockHash(b""), group_id)


# A key's group suffix is `key[_SUFFIX_START:]`.
_SUFFIX_START = -len(_suffix(0))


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
                contiguous blocks a hit needs.

        """
        self.block_pool = block_pool
        self.attn = _as_tuple(attn_group_ids)
        self.states = _as_tuple(state_group_ids)
        self.swa_window_blocks = dict(swa_window_blocks or {})
        assert self.attn and (self.states or self.swa_window_blocks)
        assert all(n >= 1 for n in self.swa_window_blocks.values())
        self._tracked = frozenset((*self.attn, *self.states, *self.swa_window_blocks))
        # Keys are built and classified by their group suffix: cheaper than
        # packing or unpacking the group id.
        self._attn_sfx = tuple(_suffix(g) for g in self.attn)
        self._state_sfx = tuple(_suffix(g) for g in self.states)
        self._swa_sfx = tuple(
            (_suffix(g), window) for g, window in self.swa_window_blocks.items()
        )
        self._tracked_sfx = frozenset(_suffix(g) for g in self._tracked)
        self._kind = {
            **{sfx: FREED_ATTN for sfx in self._attn_sfx},
            **{sfx: FREED_STATE for sfx in self._state_sfx},
            **{sfx: FREED_SWA for sfx, _ in self._swa_sfx},
        }
        # Read-only views of the pool: its cache index, secondary keys and
        # blocks by id.
        self._cached, self._dup_ids = block_pool.cached_block_hash_to_block.tables()
        self._extra_keys = block_pool.cached_block_hashes_by_block
        self._blocks = block_pool.blocks
        self.nodes: dict[BlockHash, Node] = {}
        # The live nodes that need each entry: in their delta (A entries) or
        # their state (S and W entries, usable nodes only). A lone node is
        # stored bare, not in a set: most entries have one, and a set per
        # entry would make the cyclic GC collect far more often.
        self.users: dict[BlockHashWithGroupId, Node | set[Node]] = {}
        # Work recorded by the hooks.
        self._inserted: list[tuple[int, Sequence[BlockHash], int]] = []
        self._lost: list[BlockHashWithGroupId] = []
        self._released: list[KVCacheBlock] = []
        self._duplicates: list[KVCacheBlock] = []
        # Entries that lost their last user or got a first one during this
        # drain.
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
    def watches_inserts(self, group_id: int) -> bool:
        """Whether `on_insert` wants the group's insertions (S and W)."""
        return group_id in self.states or group_id in self.swa_window_blocks

    def on_insert(self, group_id: int, block_hashes: Sequence[BlockHash], unit: int):
        """`block_hashes[unit]` (a request's hashes, one per block) was
        cached in `group_id`."""
        if group_id in self.states or group_id in self.swa_window_blocks:
            self._inserted.append((group_id, block_hashes, unit))

    def on_remove(self, key: BlockHashWithGroupId) -> None:
        """A cached copy of `key` went away (the pool has unmapped it)."""
        if key in self.users and key not in self._cached:
            self._lost.append(key)

    def on_release(self, blocks: Iterable[KVCacheBlock]) -> None:
        """The last references to these cached blocks went away (e.g. a
        request finished, or W blocks slid out of a running request's
        window)."""
        for block in blocks:
            primary = block.block_hash
            assert primary is not None
            extra = self._extra_keys.get(block.block_id)
            for key in (primary,) if extra is None else (primary, *extra):
                sfx = key[_SUFFIX_START:]
                if sfx not in self._tracked_sfx:
                    continue
                self._queued.discard(block.block_id)
                self._released.append(block)
                if key in self._dup_ids and self._kind[sfx] != FREED_STATE:
                    self._duplicates.append(block)

    def on_lru_evict(self, block: KVCacheBlock) -> None:
        """LRU is reusing the cached `block` (`BlockPool.get_new_blocks`)."""
        self._queued.discard(block.block_id)

    def reset(self):
        self.__init__(  # type: ignore[misc]
            self.block_pool, self.attn, self.states, self.swa_window_blocks
        )

    # ---- node bookkeeping ------------------------------------------------
    def _add_user(self, key: BlockHashWithGroupId, node: Node) -> None:
        users = self.users.get(key)
        if users is None:
            self.users[key] = node
            self._from_zero.add(key)
        elif isinstance(users, set):
            users.add(node)
        else:
            self.users[key] = {users, node}

    def _remove_user(self, key: BlockHashWithGroupId, node: Node) -> None:
        users = self.users[key]
        if isinstance(users, set):
            users.discard(node)
            if users:
                return
        del self.users[key]
        self._to_zero.add(key)

    def _usable_state(
        self, block_hashes: Sequence[BlockHash], unit: int
    ) -> list[BlockHashWithGroupId] | None:
        """The S and W keys a resume at `unit` reads, or None if one is not
        cached."""
        cached = self._cached
        block_hash = block_hashes[unit]
        state: list[bytes] = []
        for sfx in self._state_sfx:
            key = block_hash + sfx
            if key not in cached:
                return None
            state.append(key)
        for sfx, window in self._swa_sfx:
            # The window ends at `unit`, or starts at the sequence start.
            for k in range(unit, max(unit - window, -1), -1):
                key = block_hashes[k] + sfx
                if key not in cached:
                    return None
                state.append(key)
        return cast(list[BlockHashWithGroupId], state)

    def _check(self, block_hashes: Sequence[BlockHash], unit: int) -> None:
        """Make the position at `unit` of the request a usable node if its
        states and windows are cached."""
        nodes = self.nodes
        node = nodes.get(block_hashes[unit])
        if node is not None and node.usable:
            return
        state = self._usable_state(block_hashes, unit)
        if state is None:
            return
        if node is not None:
            # A formerly usable position kept for its children.
            node.state = state
            self._set_usable(node)
            return
        parent = None
        k = unit - 1
        while k >= 0:
            parent = nodes.get(block_hashes[k])
            if parent is not None:
                break
            k -= 1
        delta = cast(
            list[BlockHashWithGroupId],
            [h + sfx for h in block_hashes[k + 1 : unit + 1] for sfx in self._attn_sfx],
        )
        node = Node(block_hashes[unit], parent, delta, state)
        nodes[node.key] = node
        if parent is not None:
            parent.children.add(node)
        if self.users.keys().isdisjoint(delta):
            # Usually the whole delta is new: add it in bulk.
            self.users.update(dict.fromkeys(delta, node))
            self._from_zero.update(delta)
        else:
            for key in delta:
                self._add_user(key, node)
        self._set_usable(node)

    def _set_usable(self, node: Node) -> None:
        node.usable = True
        for key in node.state:
            self._add_user(key, node)

    def _set_unusable(self, node: Node) -> None:
        if not node.usable:
            return
        node.usable = False
        for key in node.state:
            self._remove_user(key, node)
        self._maybe_die(node)

    def _detach(self, node: Node) -> None:
        """Drop a node that is neither usable nor has children."""
        assert not node.usable and not node.children
        del self.nodes[node.key]
        users, to_zero = self.users, self._to_zero
        for key in node.delta:
            if users[key] is node:  # the usual sole user: `_remove_user`, inlined
                del users[key]
                to_zero.add(key)
            else:
                self._remove_user(key, node)
        if node.parent is not None:
            node.parent.children.discard(node)

    def _maybe_die(self, node: Node | None) -> None:
        while node is not None and not node.usable and not node.children:
            parent = node.parent
            self._detach(node)
            node = parent

    def _kill(self, node: Node) -> None:
        """`node`'s prefix lost an A entry: it and every node below it go."""
        if self.nodes.get(node.key) is not node:
            return
        stack = [node]
        order: list[Node] = []
        while stack:
            cur = stack.pop()
            order.append(cur)
            stack.extend(cur.children)
        parent = node.parent
        for cur in reversed(order):  # children first
            if cur.usable:
                cur.usable = False
                for key in cur.state:
                    self._remove_user(key, cur)
            self._detach(cur)
        self._maybe_die(parent)

    # ---- freeing (lazy) --------------------------------------------------
    def _queue_dead(self, blocks: Iterable[KVCacheBlock]) -> None:
        """Move the idle blocks among `blocks` whose entries are all dead
        ahead of the LRU-cached ones, in order."""
        users, queued, extra_keys = self.users, self._queued, self._extra_keys
        dead = []
        for block in blocks:
            key = block.block_hash
            if block.ref_cnt or key is None or key in users:
                continue
            block_id = block.block_id
            if block_id in queued:
                continue
            extra = extra_keys.get(block_id)
            if extra and any(k in users for k in extra):
                continue
            queued.add(block_id)  # a block listed twice moves once
            dead.append(block)
        if not dead:
            return
        moved = self.block_pool.queue_cached_blocks_first(dead)
        if len(moved) < len(dead):
            moved_ids = {block.block_id for block in moved}
            for block in dead:
                if block.block_id not in moved_ids:
                    queued.discard(block.block_id)
        for block in moved:
            assert block.block_hash is not None
            sfx = block.block_hash[_SUFFIX_START:]
            self.num_freed[self._kind.get(sfx, FREED_ATTN)] += 1

    def _requeue(self, key: BlockHashWithGroupId) -> None:
        queued = self._queued
        dup_ids = self._dup_ids.get(key)
        for block_id in (self._cached[key],) if dup_ids is None else list(dup_ids):
            if block_id in queued:
                block = self._blocks[block_id]
                if not block.ref_cnt:
                    queued.discard(block_id)
                    if self.block_pool.requeue_cached_block_last(block):
                        self.num_requeued += 1

    def _redundant(self, block: KVCacheBlock) -> bool:
        """Every entry of `block` has another cached copy."""
        block_id = block.block_id
        return block.block_hash is not None and all(
            key in self._dup_ids or self._cached.get(key, block_id) != block_id
            for key in self.block_pool.cached_block_keys(block)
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
        block_id = block.block_id
        others: dict[int, KVCacheBlock] = {}
        for key in pool.cached_block_keys(block):
            dup_ids = self._dup_ids.get(key)
            for other_id in (self._cached[key],) if dup_ids is None else dup_ids:
                if other_id != block_id:
                    others.setdefault(other_id, self._blocks[other_id])
        copies = others.values()
        written = [b for b in (*copies, block) if not pool.is_block_unmaterialized(b)]
        keeper = next((b for b in written if b.ref_cnt), None)
        if keeper is None and any(b is block for b in written):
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
        if self._draining or not (
            self._lost or self._inserted or self._duplicates or self._released
        ):
            return
        self._draining = True
        try:
            # Losses first: a node is not built on an entry that is gone.
            if self._lost:
                lost, self._lost = self._lost, []
                for key in lost:
                    if key in self._cached:
                        continue  # cached again since
                    users = self.users.get(key)
                    if users is None:
                        continue
                    affected = list(users) if isinstance(users, set) else [users]
                    if key[_SUFFIX_START:] in self._attn_sfx:
                        for node in affected:
                            self._kill(node)
                    else:
                        for node in affected:
                            self._set_unusable(node)
            if self._inserted:
                inserted, self._inserted = self._inserted, []
                # A position's verdict depends only on its hash (the chain up
                # to it) and the cache, which does not change in this loop: a
                # second check of a hash is a no-op.
                checked: set[BlockHash] = set()
                for group_id, block_hashes, unit in inserted:
                    end = unit + self.swa_window_blocks.get(group_id, 1)
                    for k in range(unit, min(end, len(block_hashes))):
                        block_hash = block_hashes[k]
                        if block_hash not in checked:
                            checked.add(block_hash)
                            self._check(block_hashes, k)
            if self._duplicates:
                duplicates, self._duplicates = self._duplicates, []
                for block in duplicates:
                    self._drop_duplicates(block)
            if self._released:
                released, self._released = self._released, []
                self._queue_dead(released)
            users, cached, dup_ids = self.users, self._cached, self._dup_ids
            to_zero, from_zero = self._to_zero, self._from_zero
            # Only an entry with a queued (dead) block needs work.
            if from_zero:
                self._from_zero = set()
                queued = self._queued
                if not (
                    queued.isdisjoint(map(cached.get, from_zero))
                    and dup_ids.keys().isdisjoint(from_zero)
                ):
                    for key in from_zero:
                        if key in users and (
                            cached.get(key) in queued or key in dup_ids
                        ):
                            self._requeue(key)
            if to_zero:
                self._to_zero = set()
                blocks = self._blocks
                candidates = []
                for key in to_zero:
                    if key in users:
                        continue
                    ids = dup_ids.get(key)
                    if ids is None:
                        block_id = cached.get(key)
                        if block_id is not None:
                            candidates.append(blocks[block_id])
                    else:
                        candidates.extend(blocks[block_id] for block_id in ids)
                self._queue_dead(candidates)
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
        return key in self.users

    def check(self) -> None:
        """Assert the users match the nodes (tests)."""
        users: dict[BlockHashWithGroupId, set[Node]] = {}
        for node in self.nodes.values():
            assert node.usable or node.children, node.key
            for key in (*node.delta, *(node.state if node.usable else ())):
                assert node not in users.setdefault(key, set()), key
                users[key].add(node)
            for child in node.children:
                assert child.parent is node
        actual = {
            key: set(users) if isinstance(users, set) else {users}
            for key, users in self.users.items()
        }
        assert users == actual, (users, actual)
