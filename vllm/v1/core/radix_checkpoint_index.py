# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Radix tree of resumable hybrid KV checkpoints, private to RadixBlockPool."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import Protocol

from vllm.utils.gc_utils import gc_untrack
from vllm.utils.math_utils import round_down
from vllm.v1.core.block_pool import BlockHashToBlockMap
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashList,
    BlockHashWithGroupId,
    KVCacheBlock,
    make_block_hash_with_group_id,
)
from vllm.v1.core.prefix_cache_lookup import get_required_context_block_range
from vllm.v1.kv_cache_interface import PrefixLookupGroup
from vllm.v1.request import Request


@dataclass(slots=True)
class CheckpointNode:
    """Logical resumable checkpoint spanning prefix and bounded-window groups."""

    node_id: int
    key: BlockHash
    parent: BlockHash | None
    num_tokens: int
    prefix_keys: tuple[BlockHashWithGroupId, ...]
    partial_prefix_keys: tuple[BlockHashWithGroupId, ...]
    window_keys: tuple[BlockHashWithGroupId, ...]
    edge_hashes: tuple[BlockHash, ...]
    children: set[BlockHash] = field(default_factory=set)
    edges: dict[BlockHash, CheckpointNode] = field(default_factory=dict)
    resumable: bool = True
    is_split_node: bool = False
    pins: int = 0
    is_decode: bool = False
    is_branch_point: bool = False
    is_turn_tip: bool = False
    tips_below: int = 0
    last_accessed: int = 0
    hits: int = 0


class CheckpointView(Protocol):
    """Read-only view of a checkpoint, as eviction policies see it."""

    @property
    def node_id(self) -> int: ...
    @property
    def key(self) -> BlockHash: ...
    @property
    def parent(self) -> BlockHash | None: ...
    @property
    def num_tokens(self) -> int: ...
    @property
    def children(self) -> AbstractSet[BlockHash]: ...
    @property
    def resumable(self) -> bool: ...
    @property
    def pins(self) -> int: ...
    @property
    def is_decode(self) -> bool: ...
    @property
    def is_branch_point(self) -> bool: ...
    @property
    def is_turn_tip(self) -> bool: ...
    @property
    def tips_below(self) -> int: ...
    @property
    def last_accessed(self) -> int: ...
    @property
    def hits(self) -> int: ...


class CheckpointTreeView(Protocol):
    """Read-only queries an eviction policy may make of the tree."""

    def get_parent(self, node: CheckpointView) -> CheckpointView | None: ...

    def freeable_blocks(self, node: CheckpointView, limit: int = ...) -> int: ...


class CheckpointEvictionPolicy(Protocol):
    """Ranks checkpoints for eviction; the tree decides how to evict.

    The tree reports every change that can move a node's rank. Evicting a
    leaf removes it; evicting an interior node drops its window state and
    keeps it as the shared prefix of its children.
    """

    def on_insert(self, tree: CheckpointTreeView, node: CheckpointView) -> None:
        """`node` was added."""

    def on_touch(self, tree: CheckpointTreeView, node: CheckpointView) -> None:
        """`node` was used, directly or by a request below a branch point."""

    def on_hit(self, tree: CheckpointTreeView, node: CheckpointView) -> None:
        """A request adopted `node`'s blocks as a prefix-cache hit."""

    def on_update(self, tree: CheckpointTreeView, node: CheckpointView) -> None:
        """`node`'s pins, children, flags or keys changed."""

    def on_remove(self, tree: CheckpointTreeView, node: CheckpointView) -> None:
        """`node` was removed."""

    def victims(self, tree: CheckpointTreeView) -> Iterator[CheckpointView]:
        """Evictable nodes, best victim first."""
        ...

    def clear(self) -> None: ...


class PreferRecentPromptsPolicy:
    """Protect running/branching prompts; reclaim superseded interiors first.

    Tier order (evicted first -> last):
      1. Superseded non-branch linear interior windows (>=2 turns behind).
      2. Unified normal LRU: leaves, 1-hop interiors, branch points.

    Soft-pinned nodes keep their tier and LRU slot but are offered only after
    every unpinned node, in the same order (graceful degradation under
    overload), so releasing a request does not refresh what it hit.
    """

    def __init__(self) -> None:
        self._superseded: dict[int, CheckpointView] = {}
        self._lru: dict[int, CheckpointView] = {}
        self._tiers = (self._superseded, self._lru)
        # node_id -> tier (1..2); absent nodes are not evictable.
        self._tier_of: dict[int, int] = {}

    def tier_of(self, node: CheckpointView) -> int:
        """The node's tier (1..2), or 0 if it is not evictable."""
        return self._tier_of.get(node.node_id, 0)

    @staticmethod
    def _target_tier(node: CheckpointView) -> int:
        if node.pins > 0 and not node.resumable:
            return 0
        if not node.children:
            return 2
        if not node.resumable:
            return 0
        if node.is_branch_point or len(node.children) >= 2:
            return 2
        return 1 if node.tips_below >= 2 else 2

    def _place(self, node: CheckpointView, *, mru: bool) -> None:
        nid = node.node_id
        want = self._target_tier(node)
        cur = self._tier_of.get(nid, 0)
        if cur == want:
            # Never refresh Tier 1 on touch so oldest-superseded-first holds.
            if mru and cur not in (0, 1):
                tier_map = self._tiers[cur - 1]
                del tier_map[nid]
                tier_map[nid] = node
            return
        if cur != 0:
            del self._tiers[cur - 1][nid]
        if want != 0:
            self._tiers[want - 1][nid] = node
            self._tier_of[nid] = want
        else:
            del self._tier_of[nid]

    def on_insert(self, tree: CheckpointTreeView, node: CheckpointView) -> None:
        self._place(node, mru=True)

    def on_touch(self, tree: CheckpointTreeView, node: CheckpointView) -> None:
        self._place(node, mru=True)

    def on_hit(self, tree: CheckpointTreeView, node: CheckpointView) -> None:
        pass

    def on_update(self, tree: CheckpointTreeView, node: CheckpointView) -> None:
        self._place(node, mru=False)

    def on_remove(self, tree: CheckpointTreeView, node: CheckpointView) -> None:
        if (cur := self._tier_of.pop(node.node_id, 0)) != 0:
            del self._tiers[cur - 1][node.node_id]

    def victims(self, tree: CheckpointTreeView) -> Iterator[CheckpointView]:
        # Skipping pinned nodes costs one step per pinned node.
        for tier_map in self._tiers:
            yield from (n for n in tier_map.values() if n.pins == 0)
        for tier_map in self._tiers:
            yield from (n for n in tier_map.values() if n.pins > 0)

    def clear(self) -> None:
        for tier_map in self._tiers:
            tier_map.clear()
        self._tier_of.clear()


# How many policy candidates `evict_one` passes over looking for one that
# frees a block, before it falls back to the policy's first choice.
_MAX_SKIPPED_VICTIMS = 32


class RadixCheckpointIndex:
    """Hash-addressed radix index of resumable hybrid KV checkpoints.

    A key is live while a checkpoint needs it. The index holds no blocks and
    never calls the pool. It reads the pool's key map to check that the keys
    it records are cached, and the pool's held copy of each live key to count
    what an eviction would free. Each call that changes which keys are live
    returns those keys, for the pool to pick or drop their held copies.
    """

    def __init__(
        self,
        key_map: BlockHashToBlockMap,
        held_copies: Mapping[BlockHashWithGroupId, KVCacheBlock],
        prefix_groups: tuple[PrefixLookupGroup, ...],
        window_groups: tuple[PrefixLookupGroup, ...],
        alignment_tokens: int,
        hash_block_size: int,
        policy: CheckpointEvictionPolicy | None = None,
    ) -> None:
        self._key_map = key_map
        self._held_copies = held_copies
        self._prefix_groups = prefix_groups
        self._window_groups = window_groups
        assert alignment_tokens > 0 and alignment_tokens % hash_block_size == 0
        self._alignment = alignment_tokens
        self._hash_block_size = hash_block_size
        self._edge_step = alignment_tokens // hash_block_size
        self._policy: CheckpointEvictionPolicy = (
            policy if policy is not None else PreferRecentPromptsPolicy()
        )

        # Groups already carry DCP-scaled block sizes from coordinator init.
        win_sizes = [g.block_size for g in window_groups]
        self.dense_checkpoint_stride = (
            math.lcm(alignment_tokens, *win_sizes) if win_sizes else alignment_tokens
        )
        self._group_suffixes: dict[int, bytes] = {
            gid: make_block_hash_with_group_id(BlockHash(b""), gid)
            for g in (*prefix_groups, *window_groups)
            for gid in g.group_ids
        }

        self._nodes_by_key: dict[BlockHash, CheckpointNode] = {}
        self._nodes_by_id: dict[int, CheckpointNode] = {}
        self._root_edges: dict[BlockHash, CheckpointNode] = {}
        # Most keys belong to a single node: store bare int to avoid set allocs.
        self._key_to_nodes: dict[BlockHashWithGroupId, int | set[int]] = gc_untrack({})
        # Read-only view for the pool: the keys some checkpoint needs.
        self.live_keys: Mapping[BlockHashWithGroupId, object] = self._key_to_nodes
        self._req_pins: dict[str, set[int]] = {}
        self._req_last_checkpoint: dict[str, BlockHash] = {}
        self._req_max_checkpoint: dict[str, tuple[int, BlockHash]] = {}
        self._next_node_id = 1
        self._clock = 0
        self.max_tokens = 0
        # Keys whose liveness changed during the current public call. Ordered
        # so the deepest blocks of each released batch go first.
        self._changed_keys: list[BlockHashWithGroupId] = []

    def is_key_live(self, key: BlockHashWithGroupId) -> bool:
        return key in self._key_to_nodes

    def has_checkpoint(self, key: BlockHash) -> bool:
        return key in self._nodes_by_key

    def get_parent(self, node: CheckpointView) -> CheckpointNode | None:
        return self._nodes_by_key.get(node.parent) if node.parent else None

    def freeable_blocks(self, node: CheckpointView, limit: int = 1 << 30) -> int:
        """Idle blocks that evicting `node` now would free, counted up to `limit`.

        An interior node frees its window and partial keys. A leaf frees all
        its keys, and those of the dead ancestors only it keeps alive.
        """
        n: CheckpointNode | None = self._nodes_by_id[node.node_id]
        if n.children:
            return self._count_idle_sole_keys(
                n.node_id, (n.window_keys, n.partial_prefix_keys), limit
            )
        count = 0
        while n is not None and count < limit:
            count += self._count_idle_sole_keys(
                n.node_id,
                (n.window_keys, n.partial_prefix_keys, n.prefix_keys),
                limit - count,
            )
            p = self.get_parent(n)
            n = (
                p
                if p is not None
                and not p.resumable
                and p.pins == 0
                and len(p.children) == 1
                else None
            )
        return count

    def _count_idle_sole_keys(
        self,
        node_id: int,
        key_groups: tuple[tuple[BlockHashWithGroupId, ...], ...],
        limit: int,
    ) -> int:
        owners = self._key_to_nodes
        held_copies = self._held_copies
        count = 0
        for keys in key_groups:
            for k in keys:
                if (
                    owners.get(k) == node_id
                    and (b := held_copies.get(k)) is not None
                    and b.ref_cnt == 0
                ):
                    count += 1
                    if count >= limit:
                        return count
        return count

    def _register_key(self, key: BlockHashWithGroupId, node_id: int) -> bool:
        """Register `node_id` as an owner of `key`. Returns True if newly live."""
        cur = self._key_to_nodes.get(key)
        if cur is None:
            self._key_to_nodes[key] = node_id
            return True
        if isinstance(cur, int):
            if cur != node_id:
                self._key_to_nodes[key] = {cur, node_id}
        else:
            cur.add(node_id)
        return False

    def _unregister_key(self, key: BlockHashWithGroupId, node_id: int) -> bool:
        """Remove `node_id` as owner of `key`. Returns True if key died."""
        cur = self._key_to_nodes.get(key)
        if cur is None:
            return False
        if isinstance(cur, int):
            if cur == node_id:
                del self._key_to_nodes[key]
                return True
            return False
        cur.discard(node_id)
        if not cur:
            del self._key_to_nodes[key]
            return True
        if len(cur) == 1:
            self._key_to_nodes[key] = next(iter(cur))
        return False

    def _register_keys(
        self,
        node_id: int,
        keys: Sequence[BlockHashWithGroupId],
        newly_live: list[BlockHashWithGroupId],
    ) -> None:
        for k in keys:
            if self._register_key(k, node_id):
                newly_live.append(k)

    def _unregister_keys(
        self,
        node_id: int,
        keys: Sequence[BlockHashWithGroupId],
        dead_keys: list[BlockHashWithGroupId],
    ) -> None:
        for k in keys:
            if self._unregister_key(k, node_id):
                dead_keys.append(k)

    def _take_changed_keys(self) -> list[BlockHashWithGroupId]:
        changed = self._changed_keys
        self._changed_keys = []
        return changed

    def _revive_keys(self, keys: list[BlockHashWithGroupId]) -> None:
        self._changed_keys.extend(keys)

    def _release_dead_keys(self, dead_keys: list[BlockHashWithGroupId]) -> None:
        # Reverse so deeper token-chain tail blocks are reused first.
        self._changed_keys.extend(reversed(dead_keys))

    def _build_prefix_keys(
        self,
        block_hashes: BlockHashList,
        parent_tokens: int,
        num_tokens: int,
        pool_map: BlockHashToBlockMap,
    ) -> tuple[
        tuple[BlockHashWithGroupId, ...],
        tuple[BlockHashWithGroupId, ...],
        bool,
    ]:
        h = self._hash_block_size
        full_keys: list[BlockHashWithGroupId] = []
        partial_keys: list[BlockHashWithGroupId] = []
        suffixes = self._group_suffixes
        for group in self._prefix_groups:
            ebs = group.block_size
            scale = ebs // h
            start_blk = parent_tokens // ebs
            end_blk = num_tokens // ebs
            for b in range(start_blk, end_blk):
                bh = block_hashes[(b + 1) * scale - 1]
                for gid in group.group_ids:
                    k = BlockHashWithGroupId(bh + suffixes[gid])
                    if pool_map.get_one_block(k) is None:
                        return (), (), False
                    full_keys.append(k)
            if num_tokens % ebs != 0:
                partial_bh = block_hashes[num_tokens // h - 1]
                full_idx = (end_blk + 1) * scale - 1
                alt_bh = (
                    block_hashes[full_idx] if full_idx < len(block_hashes) else None
                )
                for gid in group.group_ids:
                    suffix = suffixes[gid]
                    pk = BlockHashWithGroupId(partial_bh + suffix)
                    if pool_map.get_one_block(pk) is not None:
                        partial_keys.append(pk)
                    elif alt_bh is not None:
                        ak = BlockHashWithGroupId(alt_bh + suffix)
                        if pool_map.get_one_block(ak) is None:
                            return (), (), False
                        partial_keys.append(ak)
                    else:
                        return (), (), False
        return tuple(full_keys), tuple(partial_keys), True

    def _build_window_keys(
        self,
        block_hashes: BlockHashList,
        num_tokens: int,
        num_request_tokens: int,
        pool_map: BlockHashToBlockMap,
    ) -> tuple[tuple[BlockHashWithGroupId, ...], bool]:
        h = self._hash_block_size
        win_keys: list[BlockHashWithGroupId] = []
        suffixes = self._group_suffixes
        for group in self._window_groups:
            ebs = group.block_size
            if (
                not group.manager_cls.supports_fine_grained_hash_lookup
                and num_tokens % ebs != 0
            ):
                return (), False
            first_b, end_b = get_required_context_block_range(
                group, num_tokens, num_request_tokens
            )
            for b in range(first_b, end_b):
                block_end = min(num_tokens, (b + 1) * ebs)
                bh = block_hashes[block_end // h - 1]
                for gid in group.group_ids:
                    k = BlockHashWithGroupId(bh + suffixes[gid])
                    if pool_map.get_one_block(k) is None:
                        return (), False
                    win_keys.append(k)
        return tuple(win_keys), True

    def _edge_slice(
        self,
        block_hashes: Sequence[BlockHash],
        start_tokens: int,
        end_tokens: int,
    ) -> tuple[BlockHash, ...]:
        h = self._hash_block_size
        step = self._edge_step
        return tuple(
            block_hashes[start_tokens // h + step - 1 : end_tokens // h : step]
        )

    def _link_child(self, parent: CheckpointNode | None, child: CheckpointNode) -> None:
        first_hash = child.edge_hashes[0]
        if parent is None:
            self._root_edges[first_hash] = child
        else:
            parent.children.add(child.key)
            parent.edges[first_hash] = child

    def _unlink_child(
        self, parent: CheckpointNode | None, child: CheckpointNode
    ) -> None:
        first_hash = child.edge_hashes[0]
        if parent is None:
            self._root_edges.pop(first_hash, None)
        else:
            parent.children.discard(child.key)
            parent.edges.pop(first_hash, None)

    def _split_prefix_keys(
        self,
        child_prefix_keys: tuple[BlockHashWithGroupId, ...],
        parent_tokens: int,
        split_tokens: int,
        child_tokens: int,
    ) -> tuple[tuple[BlockHashWithGroupId, ...], tuple[BlockHashWithGroupId, ...]]:
        if not child_prefix_keys:
            return (), ()
        head: list[BlockHashWithGroupId] = []
        tail: list[BlockHashWithGroupId] = []
        pos = 0
        for group in self._prefix_groups:
            ebs = group.block_size
            ng = len(group.group_ids)
            n_total = (child_tokens // ebs - parent_tokens // ebs) * ng
            n_head = (split_tokens // ebs - parent_tokens // ebs) * ng
            head.extend(child_prefix_keys[pos : pos + n_head])
            tail.extend(child_prefix_keys[pos + n_head : pos + n_total])
            pos += n_total
        assert pos == len(child_prefix_keys)
        return tuple(head), tuple(tail)

    def _merge_prefix_keys(
        self,
        parent_prefix_keys: tuple[BlockHashWithGroupId, ...],
        child_prefix_keys: tuple[BlockHashWithGroupId, ...],
        gp_tokens: int,
        parent_tokens: int,
        child_tokens: int,
    ) -> tuple[BlockHashWithGroupId, ...]:
        if not parent_prefix_keys:
            return child_prefix_keys
        if not child_prefix_keys:
            return parent_prefix_keys
        if len(self._prefix_groups) == 1:
            return parent_prefix_keys + child_prefix_keys
        merged: list[BlockHashWithGroupId] = []
        p_pos = c_pos = 0
        for group in self._prefix_groups:
            ebs = group.block_size
            ng = len(group.group_ids)
            n_p = (parent_tokens // ebs - gp_tokens // ebs) * ng
            n_c = (child_tokens // ebs - parent_tokens // ebs) * ng
            merged.extend(parent_prefix_keys[p_pos : p_pos + n_p])
            merged.extend(child_prefix_keys[c_pos : c_pos + n_c])
            p_pos += n_p
            c_pos += n_c
        assert p_pos == len(parent_prefix_keys) and c_pos == len(child_prefix_keys)
        return tuple(merged)

    def _collapse_split_node(self, node: CheckpointNode) -> CheckpointNode | None:
        """Merge a redundant unary synthetic split node into its sole child."""
        grandparent = self.get_parent(node)
        gp_tokens = grandparent.num_tokens if grandparent is not None else 0
        (child_key,) = node.children
        child = self._nodes_by_key[child_key]
        moved_pfx = node.prefix_keys
        if moved_pfx:
            merged_pfx = self._merge_prefix_keys(
                moved_pfx,
                child.prefix_keys,
                gp_tokens,
                node.num_tokens,
                child.num_tokens,
            )
            self._register_keys(child.node_id, moved_pfx, [])
            child.prefix_keys = merged_pfx
        self._unlink_child(grandparent, node)
        self._unlink_child(node, child)
        child.edge_hashes = node.edge_hashes + child.edge_hashes
        child.parent = node.parent
        self._link_child(grandparent, child)
        self._policy.on_remove(self, node)
        self._nodes_by_key.pop(node.key, None)
        self._nodes_by_id.pop(node.node_id, None)
        for k in moved_pfx:
            self._unregister_key(k, node.node_id)
        node.prefix_keys = ()
        self._policy.on_update(self, child)
        return grandparent

    def _reparent_split_child(
        self,
        parent_node: CheckpointNode | None,
        split_child: CheckpointNode,
        mid_node: CheckpointNode,
        split_keys: tuple[
            tuple[BlockHashWithGroupId, ...], tuple[BlockHashWithGroupId, ...]
        ]
        | None = None,
    ) -> None:
        if split_keys is None:
            parent_tokens = parent_node.num_tokens if parent_node is not None else 0
            moved_pfx, child_pfx = self._split_prefix_keys(
                split_child.prefix_keys,
                parent_tokens,
                mid_node.num_tokens,
                split_child.num_tokens,
            )
        else:
            moved_pfx, child_pfx = split_keys
        self._unlink_child(parent_node, split_child)
        split_child.edge_hashes = split_child.edge_hashes[len(mid_node.edge_hashes) :]
        split_child.parent = mid_node.key
        self._link_child(mid_node, split_child)
        if moved_pfx:
            split_child.prefix_keys = child_pfx
            for k in moved_pfx:
                self._unregister_key(k, split_child.node_id)
        mid_node.tips_below = self._count_tips_below(mid_node)
        self._link_child(parent_node, mid_node)
        self._policy.on_update(self, split_child)

    def _walk_tree(
        self,
        block_hashes: Sequence[BlockHash],
        max_tokens: int,
        *,
        hit_limit: int = 0,
        hit_alignment: int = 0,
        start_node: CheckpointNode | None = None,
    ) -> tuple[
        CheckpointNode | None, CheckpointNode | None, CheckpointNode | None, int
    ]:
        """Walk compressed edges top-down up to `max_tokens`.

        Returns `(best_resumable, parent, split_child, matched_tokens)`.
        When `split_child` is not None, the query matched `parent -> split_child`
        partially up to `matched_tokens` (`parent < matched_tokens < split_child`).
        """
        h = self._hash_block_size
        align = self._alignment
        step = self._edge_step
        parent = start_node
        best: CheckpointNode | None = None
        t = start_node.num_tokens if start_node is not None else 0
        edges = start_node.edges if start_node is not None else self._root_edges
        while t + align <= max_tokens:
            base_idx = (t + align) // h - 1
            child = edges.get(block_hashes[base_idx])
            if child is None:
                return best, parent, None, t
            if (
                child.num_tokens <= max_tokens
                and block_hashes[child.num_tokens // h - 1] == child.key
            ):
                parent = child
                t = child.num_tokens
                if (
                    hit_limit
                    and child.resumable
                    and t <= hit_limit
                    and t % hit_alignment == 0
                ):
                    best = child
                edges = child.edges
                continue
            # First step matched; binary-search the monotonic chained prefix hashes.
            limit_idx = min(len(child.edge_hashes), (max_tokens - t) // align)
            lo, hi = 1, limit_idx
            edge_hashes = child.edge_hashes
            while lo < hi:
                mid = (lo + hi) // 2
                if block_hashes[base_idx + mid * step] == edge_hashes[mid]:
                    lo = mid + 1
                else:
                    hi = mid
            return best, parent, child, t + lo * align
        return best, parent, None, t

    def _pin_node(self, request_id: str, node: CheckpointNode) -> None:
        pinned = self._req_pins.setdefault(request_id, set())
        if node.node_id not in pinned:
            pinned.add(node.node_id)
            node.pins += 1
            self._policy.on_update(self, node)

    def _touch_chain(self, node: CheckpointNode) -> None:
        self._clock += 1
        # Touch `node` and proven branch-point ancestors; let non-branching
        # linear ancestors age behind active child turns/decode tips.
        targets: list[CheckpointNode] = [node]
        curr = self._nodes_by_key.get(node.parent) if node.parent else None
        while curr is not None:
            if curr.is_branch_point or len(curr.children) >= 2:
                targets.append(curr)
            curr = self._nodes_by_key.get(curr.parent) if curr.parent else None
        for ancestor in reversed(targets):
            ancestor.last_accessed = self._clock
            self._policy.on_touch(self, ancestor)

    def _recompute_tips_upward(self, start: CheckpointNode | None) -> None:
        curr = start
        updated: list[CheckpointNode] = []
        while curr is not None:
            total = self._count_tips_below(curr)
            if total == curr.tips_below:
                break
            curr.tips_below = total
            updated.append(curr)
            curr = self._nodes_by_key.get(curr.parent) if curr.parent else None
        for node in reversed(updated):
            self._policy.on_update(self, node)

    def _count_tips_below(self, node: CheckpointNode) -> int:
        """Turn tips at or below `node`'s children, capped at 2."""
        total = 0
        for ck in node.children:
            child = self._nodes_by_key.get(ck)
            if child is not None:
                total += child.is_turn_tip + child.tips_below
                if total >= 2:
                    return 2
        return total

    def _record_request_checkpoint(self, request_id: str, node: CheckpointNode) -> None:
        self._req_last_checkpoint[request_id] = node.key
        prev_max = self._req_max_checkpoint.get(request_id)
        if prev_max is None or node.num_tokens >= prev_max[0]:
            self._req_max_checkpoint[request_id] = (node.num_tokens, node.key)

    def mark_turn_tip(self, key: BlockHash) -> None:
        """Mark `key` as a completed turn tip for 1-turn rollback tracking."""
        node = self._nodes_by_key.get(key)
        if node is None or node.is_turn_tip:
            return
        node.is_turn_tip = True
        self._policy.on_update(self, node)
        self._recompute_tips_upward(self.get_parent(node))

    def index_checkpoint(
        self,
        request: Request,
        num_tokens: int,
        *,
        is_decode: bool,
        is_branch_point: bool = False,
    ) -> tuple[CheckpointNode | None, list[BlockHashWithGroupId]]:
        """Index or refresh a verified resumable checkpoint at `num_tokens`.

        A prompt checkpoint is pinned for the request; a decode one is not.
        Returns the node, or None if the checkpoint is not resumable, and the
        keys that became live.
        """
        node = self._index_checkpoint(
            request,
            num_tokens,
            is_decode=is_decode,
            is_branch_point=is_branch_point,
        )
        return node, self._take_changed_keys()

    def _index_checkpoint(
        self,
        request: Request,
        num_tokens: int,
        *,
        is_decode: bool,
        is_branch_point: bool,
    ) -> CheckpointNode | None:
        h = self._hash_block_size
        if (
            num_tokens <= 0
            or num_tokens % self._alignment != 0
            or num_tokens > len(request.block_hashes) * h
        ):
            return None

        block_hashes = request.block_hashes
        key = block_hashes[num_tokens // h - 1]
        pool_map = self._key_map

        existing = self._nodes_by_key.get(key)
        if existing is not None:
            newly_live: list[BlockHashWithGroupId] = []
            if not existing.resumable:
                req_tok = max(request.num_tokens, num_tokens + 1)
                win_keys, ok = self._build_window_keys(
                    block_hashes, num_tokens, req_tok, pool_map
                )
                if not ok:
                    return None
                parent_tok = 0
                if existing.parent is not None:
                    p = self._nodes_by_key.get(existing.parent)
                    parent_tok = p.num_tokens if p is not None else 0
                _, partial_keys, ok_p = self._build_prefix_keys(
                    block_hashes, parent_tok, num_tokens, pool_map
                )
                if not ok_p:
                    return None
                existing.window_keys = win_keys
                existing.partial_prefix_keys = partial_keys
                existing.resumable = True
                existing.is_split_node = False
                self._register_keys(existing.node_id, win_keys, newly_live)
                self._register_keys(existing.node_id, partial_keys, newly_live)
                self._revive_keys(newly_live)
            if not is_decode:
                existing.is_decode = False
            if is_branch_point:
                existing.is_branch_point = True
            self._touch_chain(existing)
            if existing.parent is not None and (
                p := self._nodes_by_key.get(existing.parent)
            ):
                self._policy.on_update(self, p)
            if not is_decode:
                self._pin_node(request.request_id, existing)
                self._record_request_checkpoint(request.request_id, existing)
            return existing

        hint_key = self._req_last_checkpoint.get(request.request_id)
        start_node: CheckpointNode | None = None
        if (
            hint_key is not None
            and (hint := self._nodes_by_key.get(hint_key)) is not None
            and 0 < hint.num_tokens < num_tokens
            and block_hashes[hint.num_tokens // h - 1] == hint_key
        ):
            start_node = hint
        _, parent_node, split_child, matched = self._walk_tree(
            block_hashes, num_tokens, start_node=start_node
        )
        parent_tokens = parent_node.num_tokens if parent_node is not None else 0
        diverged = split_child is not None and matched < num_tokens
        effective_parent_tokens = matched if diverged else parent_tokens
        req_tok = max(request.num_tokens, num_tokens + 1)

        prefix_keys, partial_keys, ok_p = self._build_prefix_keys(
            block_hashes, effective_parent_tokens, num_tokens, pool_map
        )
        if not ok_p:
            return None
        win_keys, ok_w = self._build_window_keys(
            block_hashes, num_tokens, req_tok, pool_map
        )
        if not ok_w:
            return None

        self._clock += 1
        if diverged:
            assert split_child is not None
            split_len = (matched - parent_tokens) // self._alignment
            split_pfx, child_pfx = self._split_prefix_keys(
                split_child.prefix_keys,
                parent_tokens,
                matched,
                split_child.num_tokens,
            )
            split_id = self._next_node_id
            self._next_node_id += 1
            split_edge = split_child.edge_hashes[:split_len]
            split_key = split_edge[-1]
            split_node = CheckpointNode(
                node_id=split_id,
                key=split_key,
                parent=parent_node.key if parent_node is not None else None,
                num_tokens=matched,
                prefix_keys=split_pfx,
                partial_prefix_keys=(),
                window_keys=(),
                edge_hashes=split_edge,
                resumable=False,
                is_split_node=True,
                is_branch_point=True,
                last_accessed=self._clock,
            )
            self._nodes_by_key[split_key] = split_node
            self._nodes_by_id[split_id] = split_node
            self._register_keys(split_id, split_pfx, [])
            self._reparent_split_child(
                parent_node, split_child, split_node, (split_pfx, child_pfx)
            )
            self._policy.on_insert(self, split_node)
            parent_node = split_node
            parent_tokens = matched
            split_child = None

        node_id = self._next_node_id
        self._next_node_id += 1
        node = CheckpointNode(
            node_id=node_id,
            key=key,
            parent=parent_node.key if parent_node is not None else None,
            num_tokens=num_tokens,
            prefix_keys=prefix_keys,
            partial_prefix_keys=partial_keys,
            window_keys=win_keys,
            edge_hashes=self._edge_slice(block_hashes, parent_tokens, num_tokens),
            is_decode=is_decode,
            is_branch_point=is_branch_point,
            last_accessed=self._clock,
        )

        self._nodes_by_key[key] = node
        self._nodes_by_id[node_id] = node
        if num_tokens > self.max_tokens:
            self.max_tokens = num_tokens

        newly_live: list[BlockHashWithGroupId] = []
        self._register_keys(node_id, prefix_keys, newly_live)
        self._register_keys(node_id, partial_keys, newly_live)
        self._register_keys(node_id, win_keys, newly_live)

        if split_child is not None:
            self._reparent_split_child(parent_node, split_child, node)
        else:
            self._link_child(parent_node, node)

        if parent_node is not None:
            if len(parent_node.children) >= 2:
                parent_node.is_branch_point = True
            self._recompute_tips_upward(parent_node)
            self._policy.on_update(self, parent_node)

        self._policy.on_insert(self, node)
        self._revive_keys(newly_live)

        if not is_decode:
            self._pin_node(request.request_id, node)
            self._record_request_checkpoint(request.request_id, node)
        return node

    def find_checkpoint_and_prefix(
        self,
        block_hashes: Sequence[BlockHash],
        hit_limit: int,
        max_length: int,
        alignment: int,
    ) -> tuple[CheckpointNode | None, int]:
        """Walk the radix tree top-down for the longest resumable checkpoint
        <= `hit_limit` aligned to `alignment`, and the deepest prefix <=
        `max_length` matched along an in-tree edge."""
        if not self._root_edges:
            return None, 0
        h = self._hash_block_size
        capped = round_down(min(max_length, len(block_hashes) * h), self._alignment)
        if capped <= 0:
            return None, 0
        best, _, _, matched = self._walk_tree(
            block_hashes,
            capped,
            hit_limit=round_down(min(hit_limit, capped), alignment),
            hit_alignment=alignment,
        )
        return best, matched

    def find_checkpoint(
        self,
        block_hashes: Sequence[BlockHash],
        max_length: int,
        alignment: int,
    ) -> CheckpointNode | None:
        """Find longest resumable checkpoint <= `max_length` aligned to `alignment`."""
        node, _ = self.find_checkpoint_and_prefix(
            block_hashes, max_length, max_length, alignment
        )
        return node

    def on_hit_admitted(self, request_id: str, hit_key: BlockHash) -> None:
        """Touch and soft-pin the checkpoint when a request adopts its blocks."""
        node = self._nodes_by_key.get(hit_key)
        if node is None:
            return
        node.hits += 1
        self._policy.on_hit(self, node)
        self._touch_chain(node)
        self._pin_node(request_id, node)
        self._record_request_checkpoint(request_id, node)

    def on_request_finished(
        self,
        request_id: str,
        *,
        preempted: bool = False,
    ) -> tuple[BlockHash | None, list[BlockHashWithGroupId]]:
        """Release soft pins held by `request_id`.

        A pin does not move a checkpoint in the eviction order. A finished
        request touches only its longest checkpoint, where its conversation
        resumes; a preempted one touches every checkpoint it pinned.
        Returns its longest checkpoint's key and the keys that died.
        """
        key = self._on_request_finished(request_id, preempted=preempted)
        return key, self._take_changed_keys()

    def _on_request_finished(
        self, request_id: str, *, preempted: bool
    ) -> BlockHash | None:
        self._req_last_checkpoint.pop(request_id, None)
        max_ckpt = self._req_max_checkpoint.pop(request_id, None)
        if (
            not preempted
            and max_ckpt is not None
            and (tip := self._nodes_by_key.get(max_ckpt[1])) is not None
        ):
            self._clock += 1
            tip.last_accessed = self._clock
            self._policy.on_touch(self, tip)
        pinned = self._req_pins.pop(request_id, None)
        if pinned:
            nodes = sorted(
                (
                    node
                    for nid in pinned
                    if (node := self._nodes_by_id.get(nid)) is not None
                ),
                key=lambda n: (n.last_accessed, n.num_tokens),
            )
            for node in nodes:
                node.pins -= 1
                if preempted:
                    self._touch_chain(node)
                else:
                    self._policy.on_update(self, node)
                if node.parent is not None and (
                    p := self._nodes_by_key.get(node.parent)
                ):
                    self._policy.on_update(self, p)
            # Re-check any unpinned dead ancestor cascade once pins drop to 0.
            for nid in pinned:
                node = self._nodes_by_id.get(nid)
                if node is None or node.resumable or node.pins != 0:
                    continue
                if not node.children:
                    dead_keys: list[BlockHashWithGroupId] = []
                    self._remove_node(node, dead_keys)
                    self._release_dead_keys(dead_keys)
                elif node.is_split_node and len(node.children) == 1:
                    gp = self._collapse_split_node(node)
                    if gp is not None:
                        self._recompute_tips_upward(gp)
                        self._policy.on_update(self, gp)
        return max_ckpt[1] if max_ckpt is not None else None

    def _remove_node(
        self, node: CheckpointNode, dead_keys: list[BlockHashWithGroupId]
    ) -> None:
        self._drop_node(node, dead_keys)
        self._detach_from_parent(node, dead_keys)

    def _drop_node(
        self, node: CheckpointNode, dead_keys: list[BlockHashWithGroupId]
    ) -> None:
        """Forget `node` and release its keys, leaving its parent's link."""
        self._policy.on_remove(self, node)
        self._nodes_by_key.pop(node.key, None)
        self._nodes_by_id.pop(node.node_id, None)
        nid = node.node_id
        # Window keys go first so that, reversed, deep FA tail blocks are
        # reused before window blocks.
        self._unregister_keys(nid, node.window_keys, dead_keys)
        self._unregister_keys(nid, node.partial_prefix_keys, dead_keys)
        self._unregister_keys(nid, node.prefix_keys, dead_keys)
        node.prefix_keys = ()
        node.partial_prefix_keys = ()
        node.window_keys = ()
        node.resumable = False

    def _detach_from_parent(
        self, node: CheckpointNode, dead_keys: list[BlockHashWithGroupId]
    ) -> None:
        """Unlink `node`; iteratively prune dead ancestors and collapse
        redundant unary split nodes."""
        curr = node
        while True:
            parent = self.get_parent(curr)
            self._unlink_child(parent, curr)
            if parent is None:
                return
            if not parent.resumable and not parent.children and parent.pins == 0:
                self._drop_node(parent, dead_keys)
                curr = parent
                continue
            if (
                parent.is_split_node
                and not parent.resumable
                and parent.pins == 0
                and len(parent.children) == 1
            ):
                parent = self._collapse_split_node(parent)
                if parent is None:
                    return
            self._recompute_tips_upward(parent)
            self._policy.on_update(self, parent)
            return

    def _evict_node_window(self, node: CheckpointNode) -> None:
        dead_keys: list[BlockHashWithGroupId] = []
        nid = node.node_id
        self._unregister_keys(nid, node.window_keys, dead_keys)
        self._unregister_keys(nid, node.partial_prefix_keys, dead_keys)
        node.window_keys = ()
        node.partial_prefix_keys = ()
        node.resumable = False
        if not node.children and node.pins == 0:
            self._remove_node(node, dead_keys)
        else:
            self._policy.on_update(self, node)
            if node.parent is not None and (p := self._nodes_by_key.get(node.parent)):
                self._policy.on_update(self, p)
        self._release_dead_keys(dead_keys)

    def _evict_leaf_and_cascade(self, node: CheckpointNode) -> None:
        assert not node.children
        dead_keys: list[BlockHashWithGroupId] = []
        self._remove_node(node, dead_keys)
        self._release_dead_keys(dead_keys)

    def _kill_subtree(self, root: CheckpointNode) -> None:
        dead_keys: list[BlockHashWithGroupId] = []
        stack = [root]
        order: list[CheckpointNode] = []
        while stack:
            curr = stack.pop()
            order.append(curr)
            for ck in curr.children:
                if (child := self._nodes_by_key.get(ck)) is not None:
                    stack.append(child)
        for curr in reversed(order):
            self._drop_node(curr, dead_keys)
            curr.children.clear()
            curr.edges.clear()
        self._detach_from_parent(root, dead_keys)
        self._release_dead_keys(dead_keys)

    def evict_window(self, key: BlockHash) -> list[BlockHashWithGroupId]:
        """Make the checkpoint at `key` non-resumable; return the keys that
        died."""
        node = self._nodes_by_key.get(key)
        if node is not None and node.resumable:
            self._evict_node_window(node)
        return self._take_changed_keys()

    def evict_one(self) -> list[BlockHashWithGroupId] | None:
        """Evict the policy's best victim that frees a block.

        If none of the first candidates frees a block now, evicts the first.
        Returns the keys that died, or None if there was no victim.
        """
        if not self._evict_one():
            return None
        return self._take_changed_keys()

    def _evict_one(self) -> bool:
        first: CheckpointNode | None = None
        victim: CheckpointNode | None = None
        for i, view in enumerate(self._policy.victims(self)):
            node = self._nodes_by_id[view.node_id]
            if self.freeable_blocks(node, limit=1):
                victim = node
                break
            if first is None:
                first = node
            if i >= _MAX_SKIPPED_VICTIMS:
                break
        if victim is None:
            victim = first
        if victim is None:
            return False
        if victim.children:
            self._evict_node_window(victim)
        else:
            self._evict_leaf_and_cascade(victim)
        return True

    def on_key_removed(
        self,
        key: BlockHashWithGroupId,
        promoted_to: BlockHashWithGroupId | None = None,
    ) -> list[BlockHashWithGroupId]:
        """Handle the last block of `key` losing it, or its partial->full
        promotion to `promoted_to`. Returns the keys whose liveness changed:
        `key`, the keys that died with it, and `promoted_to` if it became live.
        """
        self._on_key_removed(key, promoted_to)
        return self._take_changed_keys()

    def _on_key_removed(
        self,
        key: BlockHashWithGroupId,
        promoted_to: BlockHashWithGroupId | None,
    ) -> None:
        owners = self._key_to_nodes.pop(key, None)
        if owners is None:
            return
        self._changed_keys.append(key)
        owner_ids = (owners,) if isinstance(owners, int) else tuple(owners)

        if promoted_to is not None:
            for nid in owner_ids:
                node = self._nodes_by_id.get(nid)
                if node is None:
                    continue
                if key in node.partial_prefix_keys:
                    node.partial_prefix_keys = tuple(
                        promoted_to if k == key else k for k in node.partial_prefix_keys
                    )
                elif key in node.prefix_keys:
                    node.prefix_keys = tuple(
                        promoted_to if k == key else k for k in node.prefix_keys
                    )
                elif key in node.window_keys:
                    node.window_keys = tuple(
                        promoted_to if k == key else k for k in node.window_keys
                    )
                if self._register_key(promoted_to, nid):
                    self._changed_keys.append(promoted_to)
            return

        for nid in owner_ids:
            node = self._nodes_by_id.get(nid)
            if node is None:
                continue
            if key in node.prefix_keys:
                node.prefix_keys = tuple(k for k in node.prefix_keys if k != key)
                self._kill_subtree(node)
            else:
                node.window_keys = tuple(k for k in node.window_keys if k != key)
                node.partial_prefix_keys = tuple(
                    k for k in node.partial_prefix_keys if k != key
                )
                self._evict_node_window(node)

    def reset(self) -> None:
        """Clear all checkpoint state on prefix-cache reset."""
        self._nodes_by_key.clear()
        self._nodes_by_id.clear()
        self._root_edges.clear()
        self._key_to_nodes.clear()
        self._req_pins.clear()
        self._req_last_checkpoint.clear()
        self._req_max_checkpoint.clear()
        self.max_tokens = 0
        self._changed_keys.clear()
        self._policy.clear()

    def check_invariants(self) -> None:
        """Assert structural and key-ownership invariants (for testing)."""
        assert len(self._nodes_by_key) == len(self._nodes_by_id)
        expected_owners: dict[BlockHashWithGroupId, set[int]] = {}
        expected_pins: dict[int, int] = {}
        for pinned_ids in self._req_pins.values():
            for nid in pinned_ids:
                expected_pins[nid] = expected_pins.get(nid, 0) + 1

        expected_roots: dict[BlockHash, CheckpointNode] = {}
        for key, node in self._nodes_by_key.items():
            assert node.key == key
            assert self._nodes_by_id.get(node.node_id) is node
            assert node.pins == expected_pins.get(node.node_id, 0)
            parent_tokens = 0
            if node.parent is not None:
                p = self._nodes_by_key[node.parent]
                assert key in p.children
                assert p.edges.get(node.edge_hashes[0]) is node
                parent_tokens = p.num_tokens
            else:
                expected_roots[node.edge_hashes[0]] = node
            assert node.num_tokens > parent_tokens
            assert len(node.edge_hashes) == (
                (node.num_tokens - parent_tokens) // self._alignment
            )
            assert node.edge_hashes[-1] == key
            expected_pfx_len = sum(
                (node.num_tokens // g.block_size - parent_tokens // g.block_size)
                * len(g.group_ids)
                for g in self._prefix_groups
            )
            assert len(node.prefix_keys) == expected_pfx_len
            assert len(node.edges) == len(node.children)
            if node.is_split_node:
                assert not node.resumable and (len(node.children) >= 2 or node.pins > 0)
            for eh, child in node.edges.items():
                assert child.key in node.children
                assert self._nodes_by_key[child.key] is child
                assert child.parent == key
                assert child.edge_hashes[0] == eh
            for ck in node.children:
                assert self._nodes_by_key[ck].parent == key
            for k in (*node.prefix_keys, *node.partial_prefix_keys, *node.window_keys):
                expected_owners.setdefault(k, set()).add(node.node_id)

        assert self._root_edges == expected_roots
        assert set(self._req_last_checkpoint) <= set(self._req_pins)
        assert set(self._req_max_checkpoint) <= set(self._req_pins)
        assert set(self._key_to_nodes) == set(expected_owners)
        for k, owners in self._key_to_nodes.items():
            owner_set = {owners} if isinstance(owners, int) else owners
            assert owner_set == expected_owners[k]
