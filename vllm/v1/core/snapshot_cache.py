# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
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
    from vllm.v1.core.snapshot_block_pool import LogicalBlock, SnapshotBlockPool
    from vllm.v1.kv_cache_interface import PrefixLookupGroup

# Bound how many non-reclaimable candidates `evict` skips before falling back
# to a progress victim in the requesting pool.
_MAX_EVICT_LOOKAHEAD = 32
# Cap per-group block checks on long full-context prefixes.
_MAX_PREFIX_BLOCK_SCAN = 16
# How far to look down a chain of overlapping windows before choosing a victim.
_MAX_WINDOW_COALESCE_HOPS = 8
# Limit key moves, list shifts and edge concatenation per unary collapse.
_MAX_COLLAPSE_ITEMS = 64
# Bound ancestor hops in finish_request when skipping intermediate chunks.
_MAX_TURN_WALK_HOPS = 64


def _sample_blocks(
    blocks: Sequence[LogicalBlock],
) -> Iterator[LogicalBlock]:
    """Yield blocks tail-first, bounding full scans on long prefixes."""
    n = len(blocks)
    if n <= _MAX_PREFIX_BLOCK_SCAN:
        yield from reversed(blocks)
        return
    half = _MAX_PREFIX_BLOCK_SCAN // 2
    yield from reversed(blocks[-half:])
    yield from reversed(blocks[:half])


@dataclass(slots=True)
class SnapshotNode:
    # The immediate radix parent may be a routing fork without cached state.
    parent: BlockHash | None
    num_tokens: int
    # Only resumable nodes have first_block. A tombstone keeps complete
    # full-context blocks, while a routing fork has neither list.
    first_block: list[int]
    blocks: list[list[LogicalBlock]]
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
        pending = [iter(self.edges.values())]
        while pending:
            child = next(pending[-1], None)
            if child is None:
                pending.pop()
            elif child.is_snapshot or (prefix and child.blocks):
                yield child
            else:
                pending.append(iter(child.edges.values()))

    def key_offset(self, gid: int, size: int) -> int:
        end = (
            cdiv(self.num_tokens, size) if self.is_snapshot else self.num_tokens // size
        )
        return end - len(self.blocks[gid])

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
            if prefix and parent.blocks:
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
        if node.blocks:
            if not child.blocks:
                return False
            cost += sum(
                self._retained_count(node, g) + len(child.blocks[g])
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
        for gid, blocks in enumerate(node.blocks):
            if blocks:
                for block in blocks:
                    block.add_owner(child.key)
                    block.remove_owner(node.key)
                child.blocks[gid][:0] = blocks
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

    def get_snapshot_blocks(
        self,
        node: SnapshotNode | None,
        blocks_by_group: list[list[KVCacheBlock]],
        null_block: KVCacheBlock,
    ) -> int:
        if node is None:
            return 0
        for gid, size in self.block_sizes.items():
            first = node.first_block[gid]
            # Resolve local holders first, then fill inherited ranges backwards.
            offset = node.key_offset(gid, size)
            blocks = [block.holder for block in node.blocks[gid]]
            if offset:
                blocks[:0] = [null_block] * offset
            ancestor = node
            while offset > first:
                ancestor = self.snapshot_parent(
                    ancestor, prefix=gid in self._full_context_gids
                )
                assert ancestor is not None
                start, end = ancestor.inherited_range(gid, size, first)
                resolved = [block.holder for block in ancestor.blocks[gid][start:end]]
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

        # For prompts A → ... → B → ... → C, walk past intermediate prefill
        # chunks and decode snapshots to deprioritize A and any non-branch
        # intermediates behind both B and C.
        completed = 0
        for _ in range(_MAX_TURN_WALK_HOPS):
            node = self.snapshot_parent(node)
            if node is None:
                return
            key = node.key
            if node.completed_prompt:
                completed += 1
                if completed == 2:
                    # A third live continuation protects the shared prefix.
                    if next(islice(node.descendants(), 2, 3), None) is None:
                        self._deprioritize(key)
                    return
            elif completed == 1 and not node.is_branch:
                self._deprioritize(key)

    def _deprioritize(self, key: BlockHash) -> None:
        if key in self.lru:
            self._evict_first[key] = self.lru.pop(key)

    def _iter_candidates(self) -> Iterator[BlockHash]:
        """Yield snapshot blocks in baseline eviction order without mutating queues."""
        yield from self._evict_first
        shared: list[BlockHash] = []
        for key in self.lru:
            if self.nodes[key].is_branch:
                shared.append(key)
            else:
                yield key
        yield from shared

    def _retained_count(self, node: SnapshotNode, gid: int) -> int:
        """A non-resumable parent supplies only complete full-context blocks."""
        if gid not in self._full_context_gids:
            return 0
        partial = node.is_snapshot and node.num_tokens % self.block_sizes[gid] != 0
        return max(0, len(node.blocks[gid]) - int(partial))

    def _unblocks_window(
        self,
        node: SnapshotNode,
        owners: set[BlockHash],
        count: int,
        remaining: Mapping[BlockHash, int] | None,
    ) -> bool:
        """Evict older overlapping windows before sacrificing a resumable tip."""
        if count > _MAX_WINDOW_COALESCE_HOPS + 1:
            return False
        for _ in range(count - 1):
            if len(node.edges) != 1:
                return False
            node = next(iter(node.edges.values()))
            if node.key not in owners:
                return False
        return bool(
            node.edges
            if remaining is None
            else remaining.get(node.key, len(node.edges))
        )

    def _reclaim_tier_in_pool(
        self,
        snap_key: BlockHash,
        node: SnapshotNode,
        pool: SnapshotBlockPool,
        *,
        remaining: Mapping[BlockHash, int] | None = None,
        released: Mapping[LogicalBlock, int] | None = None,
        released_keys: Mapping[int, int] | None = None,
    ) -> int:
        """Prefer reclaiming a block, then dropping a shared or retained key."""
        pool_ref = pool._weak_self
        has_children = (
            bool(node.edges)
            if remaining is None
            else bool(remaining.get(snap_key, len(node.edges)))
        )
        tier = 0
        candidate_keys: dict[int, int] = {}

        for gid, blocks in enumerate(node.blocks):
            if not blocks or self.block_pools[gid]._weak_self is not pool_ref:
                continue
            keep = self._retained_count(node, gid) if has_children else 0
            for logical in _sample_blocks(blocks):
                blk = logical.holder
                if blk.pool is not pool_ref or blk.ref_cnt or blk.block_hash is None:
                    continue
                if keep and (keep == len(blocks) or logical is not blocks[-1]):
                    tier = max(tier, 1)
                    continue
                owners = logical.owners
                if isinstance(owners, set):
                    count = len(owners) - (released.get(logical, 0) if released else 0)
                    if count > 1:
                        if (
                            has_children
                            and gid not in self._full_context_gids
                            and self._unblocks_window(node, owners, count, remaining)
                        ):
                            return 3
                        tier = 2
                        continue
                # Count only keys losing their last owner in this eviction.
                ident = id(blk)
                candidate_keys[ident] = candidate_keys.get(ident, 0) + 1
                prior = released_keys.get(ident, 0) if released_keys else 0
                if prior + candidate_keys[ident] == pool.hold_counts[blk.block_id]:
                    return 3
                tier = 2
        return tier

    def _select_victim(
        self,
        pool: SnapshotBlockPool,
        candidates: Iterator[BlockHash],
        *,
        remaining: Mapping[BlockHash, int] | None = None,
        released: Mapping[LogicalBlock, int] | None = None,
        released_keys: Mapping[int, int] | None = None,
    ) -> BlockHash | None:
        fallback_tier = 0
        fallback_key: BlockHash | None = None
        first_overall: BlockHash | None = None
        for skipped, key in enumerate(candidates, start=1):
            if first_overall is None:
                first_overall = key
            tier = self._reclaim_tier_in_pool(
                key,
                self.nodes[key],
                pool,
                remaining=remaining,
                released=released,
                released_keys=released_keys,
            )
            if tier == 3:
                return key
            if tier > fallback_tier:
                fallback_tier = tier
                fallback_key = key
            if skipped >= _MAX_EVICT_LOOKAHEAD and fallback_key is not None:
                break
        return fallback_key if fallback_key is not None else first_overall

    def evict(self, pool: SnapshotBlockPool, num_blocks: int) -> None:
        """Evict snapshots until the requesting pool can satisfy the allocation."""
        while pool.free_block_queue.num_free_blocks < num_blocks:
            key = self._select_victim(pool, self._iter_candidates())
            assert key is not None
            self._evict(key)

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
        for gid, (pool, blocks) in enumerate(zip(self.block_pools, node.blocks)):
            # The builder starts at the last resumable snapshot. A nearer
            # tombstone already owns the complete prefix through its boundary.
            if (
                gid in self._full_context_gids
                and owner is not None
                and owner is not parent
            ):
                size = self.block_sizes[gid]
                skip = max(0, owner.num_tokens // size - node.key_offset(gid, size))
                del blocks[:skip]
            for block in blocks:
                pool.retain(block, prefix_hash)

            # Each bounded window holds its overlap independently. This avoids
            # distributing blocks across branches when the parent is evicted.
            if (
                parent is not None
                and gid in self.block_sizes
                and gid not in self._full_context_gids
            ):
                start, end = parent.inherited_range(
                    gid, self.block_sizes[gid], node.first_block[gid]
                )
                if start < end:
                    inherited = parent.blocks[gid][start:end]
                    for block in inherited:
                        block.add_owner(prefix_hash)
                    blocks[:0] = inherited

        if node.edges and self._full_context_gids:
            # A late prefix takes ownership of complete blocks its children
            # previously stored in their own suffixes.
            for child in node.descendants(prefix=True):
                for gid in self._full_context_gids:
                    size = self.block_sizes[gid]
                    blocks = child.blocks[gid]
                    offset = child.key_offset(gid, size)
                    count = node.num_tokens // size - offset
                    if count > 0:
                        self._release_blocks(child.key, gid, blocks[:count])
                        del blocks[:count]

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
        for block in blocks:
            key = block.block_hash
            if key is not None and not pool.is_key_held(key):
                logical = pool.logical_block(key, block)
                pool.retain(logical, node_key)
                node.blocks[gid].append(logical)

    def on_key_promoted(
        self,
        pool: SnapshotBlockPool,
        logical: LogicalBlock,
        promoted_to: BlockHashWithGroupId,
    ) -> bool:
        """Rekey an append-only block in place, merging into a live target if needed."""
        gid = get_group_id(logical.key)
        if gid not in self._full_context_gids:
            return False
        target = pool.logical_blocks.get(promoted_to)
        if target is None:
            del pool.logical_blocks[logical.key]
            logical.key = promoted_to
            pool.logical_blocks[promoted_to] = logical
        else:
            owners = logical.owners
            assert owners is not None
            for key in owners if isinstance(owners, set) else (owners,):
                node = self.nodes.get(key) or self._forks[key]
                group = node.blocks[gid]
                group[group.index(logical)] = target
                target.add_owner(key)
            pool.drop_logical_block(logical)
        return True

    def on_key_lost(self, pool: SnapshotBlockPool, logical: LogicalBlock) -> None:
        """Pruning can change the owner of another occurrence of this block."""
        gid = get_group_id(logical.key)
        while (owners := logical.owners) is not None:
            snap_key = next(iter(owners)) if isinstance(owners, set) else owners
            node = self.nodes.get(snap_key) or self._forks[snap_key]
            if gid not in self.block_sizes:
                node.blocks[gid].remove(logical)
                pool.release(logical, snap_key)
                continue
            keep = self._retained_count(node, gid)
            if keep and (
                keep == len(node.blocks[gid]) or node.blocks[gid][-1] is not logical
            ):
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
    ) -> Iterator[tuple[int, LogicalBlock]]:
        """Simulate pruning and the block order of small unary merges."""
        while True:
            children = remaining.get(node.key, len(node.edges))
            for gid, blocks in enumerate(node.blocks):
                keep = self._retained_count(node, gid)
                start = keep if children else 0
                end = keep if node.key in evicted else len(blocks)
                for i in range(start, end):
                    yield gid, blocks[i]
            if children:
                break
            if node.parent is None:
                return
            key = node.parent
            node = copies.get(key) or self.nodes.get(key) or self._forks[key]
            remaining[key] = remaining.get(key, len(node.edges)) - 1
            if node.is_snapshot and key not in evicted:
                return

        if children != 1 or not node.blocks:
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
        groups = child.blocks.copy()
        for gid in self._full_context_gids:
            keep = self._retained_count(node, gid)
            if keep:
                groups[gid] = node.blocks[gid][:keep] + groups[gid]
        copies[child.key] = replace(
            child, blocks=groups, edge_hashes=node.edge_hashes + child.edge_hashes
        )
        copies[node.key] = replace(node, blocks=[])

    def preview_evictions(
        self, limit: int, pool: SnapshotBlockPool | None = None
    ) -> Iterator[KVCacheBlock]:
        """Preview distinct lazy offload candidates without changing ownership."""
        evicted: set[BlockHash] = set()
        remaining: dict[BlockHash, int] = {}
        copies: dict[BlockHash, SnapshotNode] = {}
        released: dict[LogicalBlock, int] = {}
        released_keys: dict[int, int] = {}
        yielded = 0
        for _ in range(limit):
            candidates = (k for k in self._iter_candidates() if k not in evicted)
            key = (
                next(candidates, None)
                if pool is None
                else self._select_victim(
                    pool,
                    candidates,
                    remaining=remaining,
                    released=released,
                    released_keys=released_keys,
                )
            )
            if key is None:
                return
            node = copies.get(key, self.nodes[key])
            for gid, logical in self._preview_releases(
                node, evicted, remaining, copies
            ):
                gpool = self.block_pools[gid]
                owners = logical.owners
                if isinstance(owners, set):
                    released[logical] = released.get(logical, 0) + 1
                    if released[logical] < len(owners):
                        continue
                blk = logical.holder
                if blk.ref_cnt or blk.block_hash is None:
                    continue
                # Physical block IDs may repeat across pools.
                ident = id(blk)
                released_keys[ident] = released_keys.get(ident, 0) + 1
                if released_keys[ident] == gpool.hold_counts[blk.block_id]:
                    yield blk
                    yielded += 1
                    if yielded >= limit:
                        return
            evicted.add(key)

    def clear(self) -> None:
        for pool in self.block_pools:
            pool.clear_logical_blocks()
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
            for gid, blocks in enumerate(node.blocks):
                keep = self._retained_count(node, gid)
                if keep < len(blocks):
                    self._release_blocks(prefix_hash, gid, blocks[keep:])
                    del blocks[keep:]
            node.first_block = []
            node.completed_prompt = False
            if not any(node.blocks):
                node.blocks = []
            self._forks[prefix_hash] = node
        else:
            parent = self.snapshot_parent(node)
            if parent is not None and parent.is_branch:
                self.touch(parent.key)
            self._release_node(node)
        self._prune(node)

    def _release_node(self, node: SnapshotNode) -> None:
        for gid, blocks in enumerate(node.blocks):
            if blocks:
                self._release_blocks(node.key, gid, blocks)

    def _release_blocks(
        self, owner: BlockHash, gid: int, blocks: list[LogicalBlock]
    ) -> None:
        pool = self.block_pools[gid]
        for block in blocks:
            pool.release(block, owner)
