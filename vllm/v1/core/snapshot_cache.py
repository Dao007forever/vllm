# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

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
    from vllm.v1.core.snapshot_block_pool import LogicalBlock, SnapshotBlockPool
    from vllm.v1.kv_cache_interface import PrefixLookupGroup

# Limit key moves and list shifts per unary collapse.
_MAX_COLLAPSE_ITEMS = 64


@dataclass(slots=True)
class SnapshotNode:
    # An evicted parent can still supply complete full-context blocks.
    parent: BlockHash | None
    num_tokens: int
    # Only resumable nodes have first_block.
    first_block: list[int]
    blocks: list[list[LogicalBlock]]
    completed_prompt: bool = False
    prefix_hash: BlockHash | None = None
    edges: dict[BlockHash, SnapshotNode] = field(default_factory=dict)

    @property
    def key(self) -> BlockHash:
        assert self.prefix_hash is not None
        return self.prefix_hash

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
        """Nearest live descendants across any intervening tombstones."""
        return {child.key for child in self.descendants()}

    def descendants(self) -> Iterator[SnapshotNode]:
        """Stop at the nearest live snapshot on each branch."""
        pending = [iter(self.edges.values())]
        while pending:
            child = next(pending[-1], None)
            if child is None:
                pending.pop()
            elif child.is_snapshot:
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

    def _attach(
        self, key: BlockHash, node: SnapshotNode, hashes: Sequence[BlockHash]
    ) -> None:
        node.prefix_hash = key
        retained = self._forks.pop(key, None)
        if retained is not None:
            # Restore the original prefix ownership even if another snapshot
            # was inserted between this boundary and its parent in the meantime.
            node.parent = retained.parent
            node.edges = retained.edges
            for gid in self._full_context_gids:
                size = self.block_sizes[gid]
                complete = node.num_tokens // size - node.key_offset(gid, size)
                node.blocks[gid][:complete] = (
                    retained.blocks[gid] if retained.blocks else []
                )
        elif self._forks:
            # The builder starts at the nearest resumable parent. Check the
            # intervening boundaries for a retained prefix on the same path.
            start = self.nodes[node.parent].num_tokens if node.parent is not None else 0
            for pos in range(
                node.num_tokens - self.hash_block_size, start, -self.hash_block_size
            ):
                prefix = hashes[pos // self.hash_block_size - 1]
                if prefix in self._forks:
                    node.parent = prefix
                    break
        self._parent_edges(node)[key] = node

    def _can_collapse(self, node: SnapshotNode, child: SnapshotNode) -> bool:
        cost = 0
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
            del self._parent_edges(node)[node.key]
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
        edges = self._parent_edges(node)
        del edges[node.key]
        child.parent = node.parent
        edges[child.key] = child
        del self._forks[node.key]

    def find_snapshot(
        self,
        block_hashes: Sequence[BlockHash],
        max_length: int,
        alignment: int,
    ) -> BlockHash | None:
        """Find the longest indexed prefix at an aligned token boundary."""
        if not self.nodes:
            return None
        max_length = min(max_length, self.max_tokens)
        end = round_down(max_length, alignment) // self.hash_block_size
        step = alignment // self.hash_block_size
        for pos in range(end, 0, -step):
            key = block_hashes[pos - 1]
            if key in self.nodes:
                return key
        return None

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

        # Deprioritize the oldest of three consecutive prompt snapshots.
        for _ in range(2):
            node = self.snapshot_parent(node)
            if node is None or not node.completed_prompt:
                return
        # A third live continuation protects the shared prefix.
        if next(islice(node.descendants(), 2, 3), None) is None:
            self._deprioritize(node.key)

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
                    not logical.holder.ref_cnt
                    for gid, blocks in enumerate(node.blocks)
                    if self.block_pools[gid]._weak_self is pool._weak_self
                    for logical in blocks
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
        copies[child.key] = replace(child, blocks=groups)
        copies[node.key] = replace(node, blocks=[])

    def preview_evictions(self, limit: int) -> Iterator[KVCacheBlock]:
        """Preview distinct lazy offload candidates without changing ownership."""
        evicted: set[BlockHash] = set()
        remaining: dict[BlockHash, int] = {}
        copies: dict[BlockHash, SnapshotNode] = {}
        released: dict[LogicalBlock, int] = {}
        released_keys: dict[int, int] = {}
        yielded = 0
        for key in islice(self._iter_candidates(), limit):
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
