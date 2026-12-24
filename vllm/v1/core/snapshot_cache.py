# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import weakref
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from itertools import islice
from typing import TYPE_CHECKING, cast

from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_group_id,
)

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.snapshot_block_pool import SnapshotBlockPool
    from vllm.v1.kv_cache_interface import PrefixLookupGroup

# Limit key moves, list shifts and edge concatenation per unary collapse.
_MAX_COLLAPSE_ITEMS = 64


@dataclass(slots=True)
class SnapshotNode:
    # The immediate radix parent may be a routing fork without cached state.
    parent: BlockHash | None
    num_tokens: int
    # Only resumable nodes have first_block. A tombstone keeps complete
    # full-context keys, while a routing fork has neither list.
    first_block: list[int]
    keys: list[list[BlockHashWithGroupId]]
    completed_prompt: bool = False
    edge_hashes: tuple[BlockHash, ...] = ()
    edges: dict[BlockHash, SnapshotNode] = field(default_factory=dict)

    @property
    def key(self) -> BlockHash:
        return self.edge_hashes[-1]

    @property
    def is_snapshot(self) -> bool:
        return bool(self.first_block)

    @property
    def is_branch(self) -> bool:
        edges = self.edges
        while len(edges) == 1:
            child = next(iter(edges.values()))
            if child.is_snapshot:
                return False
            edges = child.edges
        return bool(edges)

    @property
    def children(self) -> set[BlockHash]:
        """Nearest live descendants across any intervening routing forks."""
        return {child.key for child in self.descendants()}

    def descendants(self, *, prefix: bool = False) -> Iterator[SnapshotNode]:
        """Stop at the nearest snapshot or, for full context, prefix owner."""
        pending = list(self.edges.values())
        while pending:
            child = pending.pop()
            if child.is_snapshot or (prefix and child.keys):
                yield child
            else:
                pending.extend(child.edges.values())

    def key_offset(self, gid: int, size: int) -> int:
        end = (
            cdiv(self.num_tokens, size) if self.is_snapshot else self.num_tokens // size
        )
        return end - len(self.keys[gid])

    def inherited_range(self, gid: int, size: int, first_block: int) -> tuple[int, int]:
        """Return the complete blocks still in context."""
        offset = self.key_offset(gid, size)
        start = max(first_block, offset)
        end = self.num_tokens // size
        if start >= end:
            return 0, 0
        return start - offset, end - offset


class SnapshotCache:
    """Index resumable prefixes and evict their blocks together."""

    def __init__(
        self,
        hash_block_size: int,
        groups: Sequence[PrefixLookupGroup],
        block_pools: list[BlockPool],
    ) -> None:
        self.hash_block_size = hash_block_size
        self.block_pools: list[SnapshotBlockPool] = cast(
            list["SnapshotBlockPool"], block_pools
        )
        # Disjoint lookups into the same tree. Only live snapshots can hit.
        self.nodes: dict[BlockHash, SnapshotNode] = {}
        self._forks: dict[BlockHash, SnapshotNode] = {}
        self._root_edges: dict[BlockHash, SnapshotNode] = {}
        self.set_radix_alignment(hash_block_size)
        # A pool-local key can belong to live snapshots or retained prefixes.
        self._key_to_nodes: dict[
            tuple[weakref.ref[SnapshotBlockPool], BlockHashWithGroupId],
            BlockHash | set[BlockHash],
        ] = {}
        self.max_tokens = 0
        self._evict_first: OrderedDict[BlockHash, None] = OrderedDict()
        self.lru: OrderedDict[BlockHash, None] = OrderedDict()

        # Prefill can rebuild optional context if the next request needs it.
        self.optional_context_groups = [
            g for g in groups if g.manager_cls.can_refill_context
        ]
        self.fixed_context_groups = [
            g for g in groups if not g.manager_cls.can_refill_context
        ]
        self.block_sizes = {
            i: g.block_size for g in self.fixed_context_groups for i in g.group_ids
        }
        self._full_context_gids = frozenset(
            i
            for g in self.fixed_context_groups
            if g.manager_cls.requires_full_context
            for i in g.group_ids
        )

    def set_radix_alignment(self, alignment: int) -> None:
        """Align compressed radix edges to the coordinator's hit granularity."""
        assert not self.nodes
        assert alignment > 0 and alignment % self.hash_block_size == 0
        self.step_tokens = alignment
        self.edge_step = alignment // self.hash_block_size

    def snapshot_parent(
        self, node: SnapshotNode, *, prefix: bool = False
    ) -> SnapshotNode | None:
        """Find the nearest ancestor that supplies inherited blocks."""
        key = node.parent
        while key is not None:
            if (parent := self.nodes.get(key)) is not None:
                return parent
            parent = self._forks[key]
            if prefix and parent.keys:
                return parent
            key = parent.parent
        return None

    def _parent_edges(self, node: SnapshotNode) -> dict[BlockHash, SnapshotNode]:
        if node.parent is None:
            return self._root_edges
        return (self.nodes.get(node.parent) or self._forks[node.parent]).edges

    def _walk(
        self,
        block_hashes: Sequence[BlockHash],
        max_tokens: int,
        *,
        parent: SnapshotNode | None = None,
        hit_limit: int = 0,
        hit_alignment: int = 0,
    ) -> tuple[BlockHash | None, SnapshotNode | None, SnapshotNode | None, int]:
        h = self.hash_block_size
        step_tok = self.step_tokens
        step = self.edge_step
        best: BlockHash | None = None
        t = parent.num_tokens if parent else 0
        edges = parent.edges if parent else self._root_edges
        while t + step_tok <= max_tokens:
            base_idx = (t + step_tok) // h - 1
            child = edges.get(block_hashes[base_idx])
            if child is None:
                return best, parent, None, t
            edge_hashes = child.edge_hashes
            end = child.num_tokens
            if end <= max_tokens and block_hashes[end // h - 1] == edge_hashes[-1]:
                parent = child
                t = end
                if t <= hit_limit and child.first_block and t % hit_alignment == 0:
                    best = edge_hashes[-1]
                edges = child.edges
                continue
            limit_idx = min(len(edge_hashes), (max_tokens - t) // step_tok)
            lo, hi = 1, limit_idx
            while lo < hi:
                mid = (lo + hi) // 2
                if block_hashes[base_idx + mid * step] == edge_hashes[mid]:
                    lo = mid + 1
                else:
                    hi = mid
            return best, parent, child, t + lo * step_tok
        return best, parent, None, t

    def _attach(
        self, key: BlockHash, node: SnapshotNode, hashes: Sequence[BlockHash]
    ) -> None:
        """Extend the path from the snapshot used to build this suffix."""
        h = self.hash_block_size
        assert node.num_tokens > 0 and node.num_tokens % self.step_tokens == 0
        assert key == hashes[node.num_tokens // h - 1]
        fork = self._forks.pop(key, None)
        if fork is not None:
            node.parent = fork.parent
            node.edge_hashes = fork.edge_hashes
            node.edges = fork.edges
            self._parent_edges(node)[node.edge_hashes[0]] = node
            return

        parent = self.nodes[node.parent] if node.parent is not None else None
        _, parent, child, matched = self._walk(hashes, node.num_tokens, parent=parent)
        start = parent.num_tokens if parent else 0
        node.parent = parent.key if parent else None
        edges = parent.edges if parent else self._root_edges
        if child is not None:
            # Split either at a new snapshot or at a divergence between paths.
            count = (matched - start) // self.step_tokens
            branch = (
                node
                if matched == node.num_tokens
                else SnapshotNode(node.parent, matched, [], [])
            )
            branch.edge_hashes = child.edge_hashes[:count]
            edges[branch.edge_hashes[0]] = branch
            child.edge_hashes = child.edge_hashes[count:]
            child.parent = branch.key
            branch.edges[child.edge_hashes[0]] = child
            if branch is node:
                return
            self._forks[branch.key] = branch
            node.parent = branch.key
            edges = branch.edges
            start = matched

        step = self.edge_step
        node.edge_hashes = tuple(
            hashes[start // h + step - 1 : node.num_tokens // h : step]
        )
        edges[node.edge_hashes[0]] = node

    def _can_collapse(self, node: SnapshotNode, child: SnapshotNode) -> bool:
        cost = len(node.edge_hashes) + len(child.edge_hashes)
        if node.keys:
            if not child.keys:
                return False
            cost += sum(
                self._retained_count(node, g) + len(child.keys[g])
                for g in self._full_context_gids
            )
        return cost <= _MAX_COLLAPSE_ITEMS

    def _prune(self, node: SnapshotNode) -> None:
        """Drop dead ancestors iteratively, compact at most one unary edge."""
        while not node.edges:
            self._forks.pop(node.key, None)
            del self._parent_edges(node)[node.edge_hashes[0]]
            if node.parent is None or node.parent not in self._forks:
                return
            node = self._forks[node.parent]
            if not node.edges:
                self._release_node(node)
        if len(node.edges) != 1:
            return
        (child,) = node.edges.values()
        if not self._can_collapse(node, child):
            return
        for gid, keys in enumerate(node.keys):
            if keys:
                pool_ref = self.block_pools[gid]._weak_self
                for k in keys:
                    self._register_key(pool_ref, k, child.key)
                    self._unregister_key(pool_ref, k, node.key)
                child.keys[gid][:0] = keys
        child.edge_hashes = node.edge_hashes + child.edge_hashes
        child.parent = node.parent
        self._parent_edges(node)[node.edge_hashes[0]] = child
        del self._forks[node.key]

    def find_snapshot_and_prefix(
        self,
        block_hashes: Sequence[BlockHash],
        hit_limit: int,
        max_length: int,
        alignment: int,
    ) -> tuple[BlockHash | None, int]:
        """Walk the radix tree for the longest aligned hit up to hit_limit
        and the deepest shared prefix up to max_length."""
        if not self._root_edges:
            return None, 0
        capped = round_down(
            min(max_length, len(block_hashes) * self.hash_block_size), self.step_tokens
        )
        if capped <= 0:
            return None, 0
        best, _, _, matched = self._walk(
            block_hashes,
            capped,
            hit_limit=round_down(min(hit_limit, capped), alignment),
            hit_alignment=alignment,
        )
        return best, matched

    def find_snapshot(
        self,
        block_hashes: Sequence[BlockHash],
        max_length: int,
        alignment: int,
    ) -> BlockHash | None:
        """Find the longest indexed prefix at an aligned token boundary."""
        hit, _ = self.find_snapshot_and_prefix(
            block_hashes, max_length, max_length, alignment
        )
        return hit

    def _register_key(
        self,
        pool_ref: weakref.ref[SnapshotBlockPool],
        key: BlockHashWithGroupId,
        snap_key: BlockHash,
    ) -> bool:
        scoped = (pool_ref, key)
        owners = self._key_to_nodes.get(scoped)
        if owners is None:
            self._key_to_nodes[scoped] = snap_key
            return True
        if isinstance(owners, set):
            owners.add(snap_key)
        elif owners != snap_key:
            self._key_to_nodes[scoped] = {owners, snap_key}
        return False

    def _unregister_key(
        self,
        pool_ref: weakref.ref[SnapshotBlockPool],
        key: BlockHashWithGroupId,
        snap_key: BlockHash,
    ) -> bool:
        scoped = (pool_ref, key)
        owners = self._key_to_nodes.get(scoped)
        if owners is None:
            return False
        if isinstance(owners, set):
            owners.discard(snap_key)
            if len(owners) == 1:
                self._key_to_nodes[scoped] = next(iter(owners))
            return False
        if owners != snap_key:
            return False
        del self._key_to_nodes[scoped]
        return True

    @staticmethod
    def _owners(
        owners: BlockHash | set[BlockHash],
    ) -> tuple[BlockHash, ...] | set[BlockHash]:
        return owners if isinstance(owners, set) else (owners,)

    def get_snapshot_blocks(
        self,
        node: SnapshotNode | None,
        blocks_by_group: list[list[KVCacheBlock]],
        null_block: KVCacheBlock,
    ) -> int:
        if node is None:
            return 0
        for gid, size in self.block_sizes.items():
            pool = self.block_pools[gid]
            first = node.first_block[gid]
            # Fill the missing prefix backwards, resolving each logical key via
            # its owning pool's holder.
            offset = node.key_offset(gid, size)
            blocks = pool.resolve_keys(node.keys[gid])
            if offset:
                blocks[:0] = [null_block] * offset
            ancestor = node
            while offset > first:
                ancestor = self.snapshot_parent(
                    ancestor, prefix=gid in self._full_context_gids
                )
                assert ancestor is not None
                start, end = ancestor.inherited_range(gid, size, first)
                resolved = pool.resolve_keys(ancestor.keys[gid][start:end])
                blocks[offset - len(resolved) : offset] = resolved
                offset -= len(resolved)
            blocks_by_group[gid] = blocks
        return node.num_tokens

    def finish_request(self, key: BlockHash) -> None:
        """Mark this prompt complete and keep the last two prompts in LRU order."""
        node = self.nodes.get(key)
        if node is None or node.completed_prompt:
            return
        node.completed_prompt = True

        # Deprioritize the oldest of three consecutive prompt snapshots.
        for _ in range(2):
            node = self.snapshot_parent(node)
            if node is None or not node.completed_prompt:
                return
        if len(node.children) <= 2:
            self._deprioritize(node.key)

    def _deprioritize(self, key: BlockHash) -> None:
        if key in self.lru:
            self._evict_first[key] = self.lru.pop(key)

    def _iter_candidates(self) -> Iterator[BlockHash]:
        """Yield snapshot keys in baseline eviction order without mutating queues."""
        yield from self._evict_first
        shared: list[BlockHash] = []
        for key in self.lru:
            if self.nodes[key].is_branch:
                shared.append(key)
            else:
                yield key
        yield from shared

    def _retained_count(self, node: SnapshotNode, gid: int) -> int:
        """A non-resumable parent supplies only complete full-context keys."""
        if gid not in self._full_context_gids:
            return 0
        partial = node.is_snapshot and node.num_tokens % self.block_sizes[gid] != 0
        return max(0, len(node.keys[gid]) - int(partial))

    def evict(self, pool: SnapshotBlockPool, num_blocks: int) -> None:
        """Evict snapshots until the requesting pool can satisfy the allocation."""
        # Give shared prefixes and snapshots without idle keys in this pool
        # one trip to the back of the queue before draining in LRU order.
        remaining = len(self._evict_first) + len(self.lru)
        while pool.free_block_queue.num_free_blocks < num_blocks:
            queue = self._evict_first or self.lru
            key, _ = queue.popitem(last=False)
            node = self.nodes[key]
            if remaining > 0 and (
                (queue is self.lru and node.is_branch)
                or not any(
                    (block := pool._holder.get(k)) is not None and not block.ref_cnt
                    for gid, keys in enumerate(node.keys)
                    if self.block_pools[gid]._weak_self is pool._weak_self
                    for k in keys
                )
            ):
                self.lru[key] = None
            else:
                self._evict(key)
            remaining -= 1

    def touch(self, key: BlockHash) -> None:
        """Refresh only the matched snapshot."""
        if key in self.lru:
            self.lru.move_to_end(key)
        elif key in self._evict_first:
            self.lru[key] = self._evict_first.pop(key)

    def insert(
        self,
        prefix_hash: BlockHash,
        node: SnapshotNode,
        num_prompt_tokens: int,
        *,
        block_hashes: Sequence[BlockHash],
        preferred_blocks: Sequence[Sequence[KVCacheBlock]] | None = None,
    ) -> None:
        parent_key = node.parent
        parent = self.nodes[parent_key] if parent_key is not None else None
        self._attach(prefix_hash, node, block_hashes)
        owner = (
            self.snapshot_parent(node, prefix=True)
            if node.parent != parent_key
            else parent
        )
        self.nodes[prefix_hash] = node
        self.max_tokens = max(self.max_tokens, node.num_tokens)
        for gid, (pool, keys) in enumerate(zip(self.block_pools, node.keys)):
            pool_ref = pool._weak_self
            # The builder starts at the last resumable snapshot. A nearer
            # tombstone already owns the complete prefix through its boundary.
            skip = 0
            if (
                gid in self._full_context_gids
                and owner is not None
                and owner is not parent
            ):
                size = self.block_sizes[gid]
                skip = max(0, owner.num_tokens // size - node.key_offset(gid, size))
                del keys[:skip]
            if keys:
                prefs = preferred_blocks[gid] if preferred_blocks is not None else None
                newly_live = [
                    (k, prefs[i] if prefs is not None else None)
                    for i, k in enumerate(keys, start=skip)
                    if self._register_key(pool_ref, k, prefix_hash)
                ]
                if newly_live:
                    pool.apply_key_changes(newly_live=newly_live)

            # Each bounded window holds its overlap independently. This avoids
            # distributing keys across branches when the parent is evicted.
            if (
                parent is not None
                and gid in self.block_sizes
                and gid not in self._full_context_gids
            ):
                start, end = parent.inherited_range(
                    gid, self.block_sizes[gid], node.first_block[gid]
                )
                if start < end:
                    inherited = parent.keys[gid][start:end]
                    for k in inherited:
                        self._register_key(pool_ref, k, prefix_hash)
                    keys[:0] = inherited

        if node.edges and self._full_context_gids:
            # A late prefix takes ownership of complete blocks its children
            # previously stored in their own suffixes.
            for child in node.descendants(prefix=True):
                for gid in self._full_context_gids:
                    size = self.block_sizes[gid]
                    keys = child.keys[gid]
                    offset = child.key_offset(gid, size)
                    count = node.num_tokens // size - offset
                    if count > 0:
                        self._release_keys(child.key, gid, keys[:count])
                        del keys[:count]

        decode = node.num_tokens > num_prompt_tokens
        if decode:
            self._evict_first[prefix_hash] = None
        else:
            self.lru[prefix_hash] = None

        if decode and parent_key is not None:
            if self.nodes[parent_key].num_tokens <= num_prompt_tokens:
                self.touch(parent_key)
            else:
                self._deprioritize(parent_key)

    def add_optional_blocks(
        self,
        node: SnapshotNode,
        node_key: BlockHash,
        gid: int,
        blocks: list[KVCacheBlock],
    ) -> None:
        pool = self.block_pools[gid]
        pool_ref = pool._weak_self
        newly_live = []
        for block in blocks:
            k = block.block_hash
            if k is not None and (pool_ref, k) not in self._key_to_nodes:
                node.keys[gid].append(k)
                self._register_key(pool_ref, k, node_key)
                newly_live.append((k, block))
        if newly_live:
            pool.apply_key_changes(newly_live=newly_live)

    def on_key_promoted(
        self,
        pool: SnapshotBlockPool,
        old_key: BlockHashWithGroupId,
        promoted_to: BlockHashWithGroupId,
    ) -> bool:
        """Redirect append-only full-context keys on partial->full promotion."""
        gid = get_group_id(old_key)
        if gid not in self._full_context_gids:
            return False
        pool_ref = pool._weak_self
        owners = self._key_to_nodes.pop((pool_ref, old_key), None)
        if owners is None:
            return False
        for snap_key in self._owners(owners):
            node = self.nodes.get(snap_key) or self._forks[snap_key]
            node.keys[gid] = [
                promoted_to if k == old_key else k for k in node.keys[gid]
            ]
            self._register_key(pool_ref, promoted_to, snap_key)
        return True

    def on_key_lost(self, pool: SnapshotBlockPool, key: BlockHashWithGroupId) -> None:
        """Invalidate snapshots affected by the loss of `key` in `pool`."""
        pool_ref = pool._weak_self
        gid = get_group_id(key)
        if gid not in self.block_sizes:
            owners = self._key_to_nodes.pop((pool_ref, key), None)
            if owners is not None:
                for snap_key in self._owners(owners):
                    if (node := self.nodes.get(snap_key)) is not None:
                        node.keys[gid] = [k for k in node.keys[gid] if k != key]
            return
        # Pruning can change the owner of another occurrence of this key.
        while (owners := self._key_to_nodes.get((pool_ref, key))) is not None:
            snap_key = next(iter(owners)) if isinstance(owners, set) else owners
            node = self.nodes.get(snap_key) or self._forks[snap_key]
            keep = self._retained_count(node, gid)
            if keep and (keep == len(node.keys[gid]) or node.keys[gid][-1] != key):
                self._invalidate_subtree(node)
            else:
                self._evict(snap_key)

    def _invalidate_subtree(self, root: SnapshotNode) -> None:
        """Every descendant depends on this lost full-attention block."""
        pending = [root]
        while pending:
            node = pending.pop()
            pending.extend(node.edges.values())
            key = node.key
            self.nodes.pop(key, None)
            self._forks.pop(key, None)
            self.lru.pop(key, None)
            self._evict_first.pop(key, None)
            self._release_node(node)
        root.edges.clear()
        self._prune(root)
        if not self.nodes:
            self.max_tokens = 0

    def _preview_releases(
        self,
        node: SnapshotNode,
        evicted: set[BlockHash],
        remaining: dict[BlockHash, int],
        copies: dict[BlockHash, SnapshotNode],
    ) -> Iterator[tuple[int, BlockHashWithGroupId]]:
        """Simulate pruning and the block order of small unary merges."""
        while True:
            children = remaining.get(node.key, len(node.edges))
            for gid, keys in enumerate(node.keys):
                keep = self._retained_count(node, gid)
                start = keep if children else 0
                end = keep if node.key in evicted else len(keys)
                for i in range(start, end):
                    yield gid, keys[i]
            if children:
                break
            if node.parent is None:
                return
            key = node.parent
            node = copies.get(key) or self.nodes.get(key) or self._forks[key]
            remaining[key] = remaining.get(key, len(node.edges)) - 1
            if node.is_snapshot and key not in evicted:
                return

        if children != 1 or not node.keys:
            return
        child = next(
            c
            for c in node.edges.values()
            if (c.is_snapshot and c.key not in evicted)
            or remaining.get(c.key, len(c.edges))
        )
        child = copies.get(child.key, child)
        if not self._can_collapse(node, child):
            return
        groups = child.keys.copy()
        for gid in self._full_context_gids:
            keep = self._retained_count(node, gid)
            if keep:
                groups[gid] = node.keys[gid][:keep] + groups[gid]
        copies[child.key] = replace(
            child, keys=groups, edge_hashes=node.edge_hashes + child.edge_hashes
        )
        copies[node.key] = replace(node, keys=[])

    def preview_evictions(self, limit: int) -> Iterator[KVCacheBlock]:
        """Preview distinct lazy offload candidates without changing ownership."""
        evicted: set[BlockHash] = set()
        remaining: dict[BlockHash, int] = {}
        copies: dict[BlockHash, SnapshotNode] = {}
        released: dict[BlockHashWithGroupId, int] = {}
        dead: set[BlockHashWithGroupId] = set()
        yielded = 0
        for key in islice(self._iter_candidates(), limit):
            node = copies.get(key, self.nodes[key])
            for gid, k in self._preview_releases(node, evicted, remaining, copies):
                gpool = self.block_pools[gid]
                owners = self._key_to_nodes[(gpool._weak_self, k)]
                if isinstance(owners, set):
                    released[k] = released.get(k, 0) + 1
                    if released[k] < len(owners):
                        continue
                dead.add(k)
                blk = gpool._holder.get(k)
                if blk is None or blk.ref_cnt or blk.block_hash is None:
                    continue
                if all(bk in dead for bk in gpool.live_keys_on_block(blk)):
                    yield blk
                    yielded += 1
                    if yielded >= limit:
                        return
            evicted.add(key)

    def clear(self) -> None:
        by_pool: dict[weakref.ref[SnapshotBlockPool], list[BlockHashWithGroupId]] = {}
        for pool_ref, key in list(self._key_to_nodes):
            by_pool.setdefault(pool_ref, []).append(key)
        self._key_to_nodes.clear()
        for pool_ref, keys in by_pool.items():
            if (pool := pool_ref()) is not None:
                pool.apply_key_changes(dead=keys)
        self.nodes.clear()
        self.max_tokens = 0
        self._forks.clear()
        self._root_edges.clear()
        self.lru.clear()
        self._evict_first.clear()

    def _evict(self, prefix_hash: BlockHash) -> None:
        self._evict_first.pop(prefix_hash, None)
        self.lru.pop(prefix_hash, None)
        node = self.nodes.pop(prefix_hash)
        if not self.nodes:
            self.max_tokens = 0
        if node.edges:
            for gid, keys in enumerate(node.keys):
                keep = self._retained_count(node, gid)
                if keep < len(keys):
                    self._release_keys(prefix_hash, gid, keys[keep:])
                    del keys[keep:]
            node.first_block = []
            node.completed_prompt = False
            if not any(node.keys):
                node.keys = []
            self._forks[prefix_hash] = node
        else:
            parent = self.snapshot_parent(node)
            if parent is not None and parent.is_branch:
                self.touch(parent.key)
            self._release_node(node)
        self._prune(node)

    def _release_node(self, node: SnapshotNode) -> None:
        for gid, keys in enumerate(node.keys):
            if keys:
                self._release_keys(node.key, gid, keys)

    def _release_keys(
        self, owner: BlockHash, gid: int, keys: list[BlockHashWithGroupId]
    ) -> None:
        pool = self.block_pools[gid]
        pool_ref = pool._weak_self
        dead = [k for k in keys if self._unregister_key(pool_ref, k, owner)]
        if dead:
            pool.apply_key_changes(dead=dead)
