# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from itertools import chain, islice
from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
from vllm.v1.core.prefix_cache_lookup import find_cached_suffix
from vllm.v1.core.single_type_kv_cache_manager import MambaManager

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.snapshot_block_pool import SnapshotBlockPool
    from vllm.v1.kv_cache_interface import PrefixLookupGroup
    from vllm.v1.request import Request


@dataclass(slots=True, eq=False)
class SnapshotNode:
    key: BlockHash
    up: SnapshotNode | None
    num_tokens: int
    # Each group needs blocks from first_block onwards. Only the suffix
    # beyond the parent's complete blocks is stored here.
    first_block: list[int]
    blocks: list[list[KVCacheBlock]]
    # Streaming requests rebuild their hash lists in place after preemption.
    # Keep only the aligned hashes on the incoming edge.
    edge_hashes: tuple[BlockHash, ...] = ()
    edges: dict[BlockHash, SnapshotNode] = field(default_factory=dict)
    completed_prompt: bool = False
    # Attention KV without recurrent state, for a connector to complete.
    kv_only: bool = False

    @property
    def parent(self) -> SnapshotNode | None:
        """Nearest snapshot ancestor, skipping routing forks."""
        node = self.up
        while node is not None and not node.first_block:
            node = node.up
        return node

    @property
    def is_branch(self) -> bool:
        # A routing fork always has at least two children.
        return len(self.edges) > 1 or (
            bool(self.edges) and not next(iter(self.edges.values())).first_block
        )

    def children(self) -> Iterator[SnapshotNode]:
        """Nearest snapshots below this prefix, through any routing forks."""
        pending = [iter(self.edges.values())]
        while pending:
            child = next(pending[-1], None)
            if child is None:
                pending.pop()
            elif child.first_block:
                yield child
            else:
                pending.append(iter(child.edges.values()))


class SnapshotCache:
    """Index resumable prefixes and evict their blocks together."""

    def __init__(
        self,
        hash_block_size: int,
        hit_granularity: int,
        groups: Sequence[PrefixLookupGroup],
        block_pools: list[BlockPool],
    ) -> None:
        self.hash_block_size = hash_block_size
        # Snapshots end at multiples of this many tokens.
        self.hit_granularity = hit_granularity
        self.block_pools = block_pools
        self.nodes: dict[BlockHash, SnapshotNode] = {}
        self.root = SnapshotNode(
            BlockHash(b""), None, 0, [0 for _ in block_pools], [[] for _ in block_pools]
        )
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
        self.block_sizes = {i: g.block_size for g in groups for i in g.group_ids}
        full = (g.group_ids for g in groups if g.manager_cls.requires_full_context)
        self.full_context_ids = set(chain.from_iterable(full))

    def _walk(
        self,
        hashes: Sequence[BlockHash],
        end: int,
        hit_limit: int,
        *,
        include_kv_only: bool = False,
    ) -> tuple[SnapshotNode, SnapshotNode, SnapshotNode | None, int]:
        """Return the best snapshot, last vertex, split edge and shared length."""
        step, size = self.hit_granularity, self.hash_block_size
        best = node = self.root
        while node.num_tokens + step <= end:
            child = node.edges.get(hashes[(node.num_tokens + step) // size - 1])
            if child is None:
                break
            if (
                child.num_tokens > end
                or hashes[child.num_tokens // size - 1] != child.key
            ):
                # Prefix hashes agree up to the first mismatch on this edge.
                start = node.num_tokens // step
                lo = start + 1
                hi = min(end, child.num_tokens) // step
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    idx = mid * step // size - 1
                    if hashes[idx] == child.edge_hashes[mid - start - 1]:
                        lo = mid
                    else:
                        hi = mid - 1
                return best, node, child, lo * step
            node = child
            if (
                node.first_block
                and node.num_tokens <= hit_limit
                and (include_kv_only or not node.kv_only)
            ):
                best = node
        return best, node, None, node.num_tokens

    def find_snapshot_and_prefix(
        self, hashes: Sequence[BlockHash], limit: int, end: int
    ) -> tuple[SnapshotNode, int]:
        """A draft window can limit the hit without shortening the shared prefix."""
        best, _, _, shared = self._walk(hashes, end, limit)
        return best, shared

    @staticmethod
    def _link(parent: SnapshotNode, child: SnapshotNode) -> None:
        parent.edges[child.edge_hashes[0]] = child
        child.up = parent

    def _insert_edge(
        self,
        node: SnapshotNode,
        hashes: Sequence[BlockHash],
        parent: SnapshotNode,
        child: SnapshotNode | None,
        shared: int,
    ) -> None:
        if shared == node.num_tokens and child is None:
            # Replace a routing fork with a snapshot at the same boundary.
            assert not parent.first_block and parent.up is not None
            node.edge_hashes = parent.edge_hashes
            node.edges = parent.edges
            for edge in node.edges.values():
                edge.up = node
            self._link(parent.up, node)
            return

        if child is not None:
            # Split the existing edge at the new snapshot or a divergence.
            count = (shared - parent.num_tokens) // self.hit_granularity
            prefix = child.edge_hashes[:count]
            child.edge_hashes = child.edge_hashes[count:]
            branch = (
                node
                if shared == node.num_tokens
                else SnapshotNode(prefix[-1], parent, shared, [], [])
            )
            branch.edge_hashes = prefix
            self._link(parent, branch)
            self._link(branch, child)
            if branch is node:
                return
            parent = branch

        size = self.hash_block_size
        stride = self.hit_granularity // size
        node.edge_hashes = tuple(
            hashes[
                parent.num_tokens // size + stride - 1 : node.num_tokens
                // size : stride
            ]
        )
        self._link(parent, node)

    def _splice(self, node: SnapshotNode) -> None:
        assert node.up is not None
        (child,) = node.edges.values()
        child.edge_hashes = node.edge_hashes + child.edge_hashes
        self._link(node.up, child)

    def _unlink(self, node: SnapshotNode) -> None:
        """Keep only branching forks and splice out unary edges."""
        parent = node.up
        assert parent is not None
        if len(node.edges) > 1:
            node.first_block = []
            node.blocks = []
        elif node.edges:
            self._splice(node)
        else:
            del parent.edges[node.edge_hashes[0]]
            if not parent.first_block and len(parent.edges) == 1:
                self._splice(parent)

    def get_snapshot_blocks(
        self,
        node: SnapshotNode,
        blocks_by_group: list[list[KVCacheBlock]],
        null_block: KVCacheBlock,
    ) -> int:
        for gid in chain.from_iterable(g.group_ids for g in self.fixed_context_groups):
            size = self.block_sizes[gid]
            first = node.first_block[gid]
            # Fill the missing prefix backwards, leaving nulls before the window.
            offset = cdiv(node.num_tokens, size) - len(node.blocks[gid])
            blocks = [null_block] * offset
            blocks.extend(node.blocks[gid])
            ancestor = node
            while offset > first:
                ancestor = ancestor.parent
                assert ancestor is not None
                inherited = self._inherited_slice(ancestor, node, gid)
                ancestor_blocks = ancestor.blocks[gid][inherited]
                blocks[offset - len(ancestor_blocks) : offset] = ancestor_blocks
                offset -= len(ancestor_blocks)
            blocks_by_group[gid] = blocks
        return node.num_tokens

    def finish_request(self, key: BlockHash) -> None:
        """Mark this prompt complete and keep the last two prompts in LRU order."""
        node = self.nodes.get(key)
        if node is None or node.completed_prompt:
            return
        node.completed_prompt = True

        # For consecutive prompts A → B → C, evict A first. Intermediate
        # prefill chunks and decode snapshots break the chain.
        for _ in range(2):
            node = node.parent
            if node is None or not node.completed_prompt:
                return
        if not node.is_branch:
            self._deprioritize(node.key)

    def _deprioritize(self, key: BlockHash) -> None:
        if key in self.lru:
            self._evict_first[key] = self.lru.pop(key)

    def evict(self, pool: SnapshotBlockPool, num_blocks: int) -> None:
        """Evict snapshots until the requesting pool can satisfy the allocation."""
        group_ids = {gid for gid, p in enumerate(self.block_pools) if p == pool}
        # Children inherit full-context blocks, so a parent only releases the others.
        parent_ids = group_ids - self.full_context_ids
        while pool.free_block_queue.num_free_blocks < num_blocks:
            for key in chain(self._evict_first, self.lru):
                node = self.nodes[key]
                gids = parent_ids if node.edges else group_ids
                # A block is freed if this snapshot holds the only reference to it.
                # Others reference contiguous blocks, so check both ends.
                ends = ((b[0], b[-1]) for gid in gids if (b := node.blocks[gid]))
                frees_block = any(
                    b.total_ref_cnt == 1 for b in chain.from_iterable(ends)
                )
                # Evict shared prefixes last.
                if frees_block and not node.is_branch:
                    break
            else:
                # Overlapping snapshots may only free a block together.
                key = next(iter(self._evict_first or self.lru))
            self.remove(key)

    def touch(self, key: BlockHash) -> None:
        """Refresh only the matched snapshot."""
        if key in self.lru:
            self.lru.move_to_end(key)
        elif key in self._evict_first:
            self.lru[key] = self._evict_first.pop(key)

    def insert(self, request: Request, pos: int, kv_only: bool = False) -> None:
        """Index the prefix ending at `pos` if its blocks are cached."""
        idx = pos // self.hash_block_size - 1
        key = request.block_hashes[idx]
        saved = self.nodes.get(key)
        same_kind = saved is not None and saved.kv_only == kv_only
        if same_kind and not self.optional_context_groups:
            return

        # Collect the blocks beyond the longest prefix we already store.
        parent, vertex, child, shared = self._walk(
            request.block_hashes, pos, pos - self.hit_granularity, include_kv_only=True
        )
        first_block = [0] * len(self.block_pools)
        blocks: list[list[KVCacheBlock]] = [[] for _ in self.block_pools]
        for group in (*self.fixed_context_groups, *self.optional_context_groups):
            first, end = group.get_required_context_block_range(pos, pos)
            if kv_only and issubclass(group.manager_cls, MambaManager):
                first = end
            # Only complete blocks can be inherited from the parent.
            start = max(first, parent.num_tokens // group.block_size)
            pool = self.block_pools[group.group_ids[0]]
            cached = find_cached_suffix(group, pool, request.block_hashes, start, pos)
            if len(cached) < end - start:
                if not group.manager_cls.can_refill_context:
                    return
                # Start the window after the gap.
                first = end - len(cached)
            for i, gid in enumerate(group.group_ids):
                first_block[gid] = max(first, parent.first_block[gid])
                blocks[gid] = [matches[i] for matches in cached]
        # Chunked local attention needs no blocks at a chunk boundary.
        if not any(blocks):
            return

        node = SnapshotNode(key, parent, pos, first_block, blocks, kv_only=kv_only)
        if saved is not None:
            # Replace a saved snapshot only to fill in its draft window.
            if same_kind and sum(first_block) >= sum(saved.first_block):
                return
            node.completed_prompt = saved.completed_prompt
            self.remove(key)
            _, vertex, child, shared = self._walk(request.block_hashes, pos, 0)
        self.nodes[key] = node
        self.max_tokens = max(self.max_tokens, pos)
        # A snapshot holds one reference to each block it stores.
        for pool, group_blocks in zip(self.block_pools, blocks):
            pool.retain_cache_blocks(group_blocks)

        self._insert_edge(node, request.block_hashes, vertex, child, shared)
        for descendant in node.children():
            self._drop_inherited_blocks(node, descendant)

        if parent.kv_only and not parent.is_branch:
            # The new snapshot holds the same KV.
            self.remove(parent.key)
            parent = node.parent or self.root

        # Evict decode snapshots first, but keep KV that the next turn extends.
        if pos <= request.num_prompt_tokens or kv_only:
            self.lru[key] = None
            return
        self._evict_first[key] = None
        if parent.num_tokens <= request.num_prompt_tokens:
            self.touch(parent.key)
        else:
            self._deprioritize(parent.key)

    def preview_evictions(self, limit: int) -> Iterator[KVCacheBlock]:
        """Preview lazy offload candidates without changing snapshot ownership."""
        # Snapshots extended with the blocks they would inherit.
        extended: dict[SnapshotNode, SnapshotNode] = {}
        shared = []
        successor: dict[SnapshotNode, SnapshotNode | None] = {}
        for key in islice(chain(self._evict_first, self.lru), limit):
            node = self.nodes[key]
            # Shared prefixes are normally evicted last.
            if node.is_branch:
                shared.append(node)
                continue

            # Skip children already evicted in this preview.
            child = next(iter(node.edges.values()), None)
            while child in successor:
                child = successor[child]
            successor[node] = child
            node = extended.get(node, node)
            if child is None:
                yield from chain.from_iterable(node.blocks)
                continue

            blocks = extended.get(child, child).blocks.copy()
            for gid in self.block_sizes:
                inherited = self._inherited_slice(node, child, gid)
                blocks[gid] = node.blocks[gid][inherited] + blocks[gid]
                yield from node.blocks[gid][: inherited.start]
                yield from node.blocks[gid][inherited.stop :]
            extended[child] = replace(child, blocks=blocks)

        # A full drain eventually releases the shared prefixes as well.
        for node in islice(shared, max(0, limit - len(self.nodes))):
            yield from chain.from_iterable(extended.get(node, node).blocks)

    def clear(self) -> None:
        for node in self.nodes.values():
            for pool, blocks in zip(self.block_pools, node.blocks):
                pool.release_cache_blocks(blocks)
        self.nodes.clear()
        self.root.edges.clear()
        self.max_tokens = 0
        self.lru.clear()
        self._evict_first.clear()

    def invalidate(self) -> None:
        """Drop snapshots that lost a required block, directly or by inheritance."""
        # An invalidated block has lost its hash. IDs are local to each pool.
        # Visit parents first. Eviction transfers only the blocks a child needs,
        # so we check inherited blocks when we reach that child.
        for key in sorted(self.nodes, key=lambda k: self.nodes[k].num_tokens):
            node = self.nodes[key]
            assert node.parent is not None
            for group in self.optional_context_groups:
                for gid in group.group_ids:
                    # Start the window after the last lost block.
                    blocks, first = node.blocks[gid], node.first_block[gid]
                    while any(b.block_hash is None for b in blocks):
                        self.block_pools[gid].release_cache_blocks((blocks.pop(0),))
                        first = node.num_tokens // group.block_size - len(blocks)
                    node.first_block[gid] = max(first, node.parent.first_block[gid])
            if any(b.block_hash is None for b in chain.from_iterable(node.blocks)):
                self.remove(key)

    def remove(self, key: BlockHash) -> None:
        self.lru.pop(key, None)
        self._evict_first.pop(key, None)
        node = self.nodes.pop(key)
        if not self.nodes:
            self.max_tokens = 0
        parent = node.parent
        assert parent is not None
        children = list(node.children())

        for i, child in enumerate(children):
            # Invalidation can drop blocks from the start of a draft window.
            child.first_block = list(map(max, child.first_block, node.first_block))
            for gid in self.block_sizes:
                inherited = self._inherited_slice(node, child, gid)
                blocks = node.blocks[gid][inherited]
                child.blocks[gid] = blocks + child.blocks[gid]
                # The last child takes over the references. Others need their own.
                if i + 1 < len(children):
                    self.block_pools[gid].retain_cache_blocks(blocks)
                else:
                    del node.blocks[gid][inherited]
        for pool, blocks in zip(self.block_pools, node.blocks):
            pool.release_cache_blocks(blocks)
        self._unlink(node)
        if not children and parent.edges:
            self.touch(parent.key)

    def _inherited_slice(
        self, ancestor: SnapshotNode, node: SnapshotNode, gid: int
    ) -> slice:
        """Which of the ancestor's stored blocks the node inherits."""
        size = self.block_sizes[gid]
        offset = cdiv(ancestor.num_tokens, size) - len(ancestor.blocks[gid])
        start = max(0, node.first_block[gid] - offset)
        # A partial last block can't be inherited.
        end = max(start, ancestor.num_tokens // size - offset)
        return slice(start, end)

    def _drop_inherited_blocks(self, parent: SnapshotNode, child: SnapshotNode) -> None:
        """The parent now stores the blocks they share, so the child no longer does."""
        for gid in self.block_sizes:
            inherited = self._inherited_slice(parent, child, gid)
            blocks = parent.blocks[gid][inherited]
            del child.blocks[gid][: len(blocks)]
            self.block_pools[gid].release_cache_blocks(blocks)
