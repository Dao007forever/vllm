# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Coordinator-level logical radix index for hybrid prefix-cache eviction."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol

from vllm.utils.gc_utils import gc_untrack
from vllm.utils.math_utils import round_down
from vllm.v1.core.block_pool import BlockHashToBlockMap, BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashList,
    BlockHashWithGroupId,
    KVCacheBlock,
    make_block_hash_with_group_id,
)
from vllm.v1.core.prefix_cache_lookup import get_required_context_block_range
from vllm.v1.core.radix_single_type_kv_cache_manager import RadixManagerMixin
from vllm.v1.kv_cache_interface import PrefixLookupGroup
from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager

EvictionAction = Literal["window", "leaf"]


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
    children: set[BlockHash] = field(default_factory=set)
    resumable: bool = True
    pins: int = 0
    is_decode: bool = False
    is_branch_point: bool = False
    is_turn_tip: bool = False
    tips_below: int = 0
    last_accessed: int = 0
    _tier: int = 0  # Managed by CheckpointEvictionPolicy (0 = none, 1..4 = tier).


class CheckpointEvictionPolicy(Protocol):
    """Pluggable victim-selection strategy over logical checkpoint nodes."""

    def on_insert(self, index: RadixCheckpointIndex, node: CheckpointNode) -> None: ...

    def on_touch(self, index: RadixCheckpointIndex, node: CheckpointNode) -> None: ...

    def on_update(self, index: RadixCheckpointIndex, node: CheckpointNode) -> None: ...

    def on_remove(self, index: RadixCheckpointIndex, node: CheckpointNode) -> None: ...

    def select_victim(
        self, index: RadixCheckpointIndex
    ) -> tuple[CheckpointNode, EvictionAction] | None: ...

    def clear(self) -> None: ...


class PreferRecentPromptsPolicy:
    """Protect running/branching prompts; reclaim superseded interiors first.

    Tier order (evicted first -> last):
      1. Superseded non-branch linear interior windows (>=2 turns behind).
      2. Unified normal LRU: unpinned leaves, 1-hop interiors, branch points.
      3. Soft-pinned resumable nodes (graceful degradation under >95% load).
    """

    def __init__(self) -> None:
        self._superseded: dict[int, CheckpointNode] = {}
        self._lru: dict[int, CheckpointNode] = {}
        self._pinned: dict[int, CheckpointNode] = {}
        self._tiers: tuple[dict[int, CheckpointNode], ...] = (
            self._superseded,
            self._lru,
            self._pinned,
        )

    def _target_tier(self, index: RadixCheckpointIndex, node: CheckpointNode) -> int:
        del index
        if node.pins > 0:
            return 3 if node.resumable else 0
        if not node.children:
            return 2
        if not node.resumable:
            return 0
        if node.is_branch_point or len(node.children) >= 2:
            return 2
        return 1 if node.tips_below >= 2 else 2

    def _place(
        self,
        index: RadixCheckpointIndex,
        node: CheckpointNode,
        *,
        mru: bool,
    ) -> None:
        want = self._target_tier(index, node)
        cur = node._tier
        if cur == want:
            # Never refresh Tier 1 on touch so oldest-superseded-first holds.
            if mru and cur not in (0, 1):
                tier_map = self._tiers[cur - 1]
                tier_map.pop(node.node_id, None)
                tier_map[node.node_id] = node
            return
        if cur != 0:
            self._tiers[cur - 1].pop(node.node_id, None)
        node._tier = want
        if want != 0:
            self._tiers[want - 1][node.node_id] = node

    def on_insert(self, index: RadixCheckpointIndex, node: CheckpointNode) -> None:
        self._place(index, node, mru=True)

    def on_touch(self, index: RadixCheckpointIndex, node: CheckpointNode) -> None:
        self._place(index, node, mru=True)

    def on_update(self, index: RadixCheckpointIndex, node: CheckpointNode) -> None:
        self._place(index, node, mru=False)

    def on_remove(self, index: RadixCheckpointIndex, node: CheckpointNode) -> None:
        del index
        if node._tier != 0:
            self._tiers[node._tier - 1].pop(node.node_id, None)
            node._tier = 0

    def select_victim(
        self, index: RadixCheckpointIndex
    ) -> tuple[CheckpointNode, EvictionAction] | None:
        del index
        if self._superseded:
            node = next(iter(self._superseded.values()))
            return node, "window"
        if self._lru:
            node = next(iter(self._lru.values()))
            return node, ("leaf" if not node.children else "window")
        if self._pinned:
            node = next(iter(self._pinned.values()))
            return node, ("leaf" if not node.children else "window")
        return None

    def clear(self) -> None:
        for tier_map in self._tiers:
            tier_map.clear()


class TailFirstLRUPolicy(PreferRecentPromptsPolicy):
    """Leaf-first LRU baseline (evicts unpinned leaves before any interior)."""

    def select_victim(
        self, index: RadixCheckpointIndex
    ) -> tuple[CheckpointNode, EvictionAction] | None:
        del index
        for node in self._lru.values():
            if not node.children:
                return node, "leaf"
        if self._superseded:
            node = next(iter(self._superseded.values()))
            return node, "window"
        if self._lru:
            node = next(iter(self._lru.values()))
            return node, "window"
        if self._pinned:
            node = next(iter(self._pinned.values()))
            return node, ("leaf" if not node.children else "window")
        return None


class RadixCheckpointIndex:
    """Hash-addressed radix index of resumable hybrid KV checkpoints.

    Holds no `KVCacheBlock` pointers; coordinates physical Zone 1/2 placement
    with `BlockPool` via `BlockHashWithGroupId` liveness and eviction hooks.
    """

    def __init__(
        self,
        block_pool: BlockPool,
        prefix_groups: tuple[PrefixLookupGroup, ...],
        window_groups: tuple[PrefixLookupGroup, ...],
        alignment_tokens: int,
        hash_block_size: int,
        policy: CheckpointEvictionPolicy | None = None,
    ) -> None:
        self._block_pool = block_pool
        self._prefix_groups = prefix_groups
        self._window_groups = window_groups
        self._alignment = alignment_tokens
        self._hash_block_size = hash_block_size
        self._policy: CheckpointEvictionPolicy = (
            policy if policy is not None else PreferRecentPromptsPolicy()
        )

        # Groups already carry DCP-scaled block sizes from coordinator init.
        fa_sizes = [g.block_size for g in prefix_groups]
        self._fa_split_alignment = math.lcm(*fa_sizes) if fa_sizes else 0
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
        # Most keys belong to a single node: store bare int to avoid set allocs.
        self._key_to_nodes: dict[BlockHashWithGroupId, int | set[int]] = gc_untrack({})
        self._req_pins: dict[str, set[int]] = {}
        self._req_last_checkpoint: dict[str, BlockHash] = {}
        self._req_max_checkpoint: dict[str, tuple[int, BlockHash]] = {}
        self._next_node_id = 1
        self._clock = 0
        self.max_tokens = 0
        self._in_eviction = False

    def is_key_live(self, key: BlockHashWithGroupId) -> bool:
        """O(1) liveness predicate queried by BlockPool on free / deprioritize."""
        return key in self._key_to_nodes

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

    def _reprioritize_keys(self, keys: list[BlockHashWithGroupId]) -> None:
        if not keys:
            return
        pool = self._block_pool
        pool_map = pool.cached_block_hash_to_block
        blocks: list[KVCacheBlock] = []
        for k in keys:
            blocks.extend(pool_map.get_all_blocks(k))
        if blocks:
            pool.reprioritize_cached_blocks(blocks)

    def _deprioritize_dead_keys(self, dead_keys: list[BlockHashWithGroupId]) -> int:
        if not dead_keys:
            return 0
        pool = self._block_pool
        pool_map = pool.cached_block_hash_to_block
        blocks: list[KVCacheBlock] = []
        # Reverse so deeper token-chain tail keys sit closer to Zone-1 head.
        for k in reversed(dead_keys):
            blocks.extend(pool_map.get_all_blocks(k))
        return pool.deprioritize_cached_blocks(blocks) if blocks else 0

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

    def _find_parent_node(
        self, request: Request, num_tokens: int
    ) -> CheckpointNode | None:
        h = self._hash_block_size
        align = self._alignment
        block_hashes = request.block_hashes
        hint_key = self._req_last_checkpoint.get(request.request_id)
        if (
            hint_key is not None
            and (hint := self._nodes_by_key.get(hint_key)) is not None
            and 0 < hint.num_tokens < num_tokens
            and hint.num_tokens <= len(block_hashes) * h
            and block_hashes[hint.num_tokens // h - 1] == hint_key
        ):
            return hint
        for t in range(num_tokens - align, 0, -align):
            if (cand := self._nodes_by_key.get(block_hashes[t // h - 1])) is not None:
                return cand
        return None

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
            total = 0
            for ck in curr.children:
                child = self._nodes_by_key.get(ck)
                if child is not None:
                    total += (1 if child.is_turn_tip else 0) + child.tips_below
                    if total >= 2:
                        total = 2
                        break
            if total == curr.tips_below:
                break
            curr.tips_below = total
            updated.append(curr)
            curr = self._nodes_by_key.get(curr.parent) if curr.parent else None
        for node in reversed(updated):
            self._policy.on_update(self, node)

    def mark_turn_tip(self, key: BlockHash) -> None:
        """Mark `key` as a completed turn tip for 1-turn rollback tracking."""
        node = self._nodes_by_key.get(key)
        if node is None or node.is_turn_tip:
            return
        node.is_turn_tip = True
        parent = self._nodes_by_key.get(node.parent) if node.parent else None
        self._recompute_tips_upward(parent)

    def index_checkpoint(
        self,
        request: Request,
        num_tokens: int,
        *,
        is_decode: bool,
        pin_for_request: bool = True,
        is_branch_point: bool = False,
    ) -> CheckpointNode | None:
        """Index or refresh a verified resumable checkpoint at `num_tokens`."""
        h = self._hash_block_size
        if (
            num_tokens <= 0
            or num_tokens % self._alignment != 0
            or num_tokens > len(request.block_hashes) * h
        ):
            return None

        block_hashes = request.block_hashes
        key = block_hashes[num_tokens // h - 1]
        pool_map = self._block_pool.cached_block_hash_to_block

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
                for k in win_keys:
                    if self._register_key(k, existing.node_id):
                        newly_live.append(k)
                for k in partial_keys:
                    if self._register_key(k, existing.node_id):
                        newly_live.append(k)
                self._reprioritize_keys(newly_live)
            if not is_decode:
                existing.is_decode = False
            if is_branch_point:
                existing.is_branch_point = True
            self._touch_chain(existing)
            if existing.parent is not None and (
                p := self._nodes_by_key.get(existing.parent)
            ):
                self._policy.on_update(self, p)
            if pin_for_request:
                self._pin_node(request.request_id, existing)
            self._req_last_checkpoint[request.request_id] = key
            prev_max = self._req_max_checkpoint.get(request.request_id)
            if prev_max is None or num_tokens >= prev_max[0]:
                self._req_max_checkpoint[request.request_id] = (num_tokens, key)
            return existing

        parent_node = self._find_parent_node(request, num_tokens)
        parent_tokens = parent_node.num_tokens if parent_node is not None else 0
        req_tok = max(request.num_tokens, num_tokens + 1)

        prefix_keys, partial_keys, ok_p = self._build_prefix_keys(
            block_hashes, parent_tokens, num_tokens, pool_map
        )
        if not ok_p:
            return None
        win_keys, ok_w = self._build_window_keys(
            block_hashes, num_tokens, req_tok, pool_map
        )
        if not ok_w:
            return None

        self._clock += 1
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
            is_decode=is_decode,
            is_branch_point=is_branch_point,
            last_accessed=self._clock,
        )

        # Split existing edges only at full FA block boundaries.
        split_children: list[CheckpointNode] = []
        if (
            prefix_keys
            and self._fa_split_alignment > 0
            and num_tokens % self._fa_split_alignment == 0
        ):
            probe = prefix_keys[-1]
            owners = self._key_to_nodes.get(probe)
            cand_ids = (
                (owners,)
                if isinstance(owners, int)
                else (tuple(owners) if owners is not None else ())
            )
            parent_key = node.parent
            for cid in cand_ids:
                cnode = self._nodes_by_id.get(cid)
                if (
                    cnode is not None
                    and cnode.parent == parent_key
                    and cnode.num_tokens > num_tokens
                    and len(cnode.prefix_keys) >= len(prefix_keys)
                    and cnode.prefix_keys[: len(prefix_keys)] == prefix_keys
                ):
                    split_children.append(cnode)

        self._nodes_by_key[key] = node
        self._nodes_by_id[node_id] = node
        if num_tokens > self.max_tokens:
            self.max_tokens = num_tokens

        newly_live = []
        for k in prefix_keys:
            if self._register_key(k, node_id):
                newly_live.append(k)
        for k in partial_keys:
            if self._register_key(k, node_id):
                newly_live.append(k)
        for k in win_keys:
            if self._register_key(k, node_id):
                newly_live.append(k)

        for cnode in split_children:
            if parent_node is not None:
                parent_node.children.discard(cnode.key)
            cnode.parent = key
            node.children.add(cnode.key)
            trimmed = cnode.prefix_keys[: len(prefix_keys)]
            cnode.prefix_keys = cnode.prefix_keys[len(prefix_keys) :]
            for k in trimmed:
                self._unregister_key(k, cnode.node_id)
            self._policy.on_update(self, cnode)

        if len(node.children) >= 2:
            node.is_branch_point = True
        if node.children:
            total = 0
            for ck in node.children:
                c = self._nodes_by_key[ck]
                total += (1 if c.is_turn_tip else 0) + c.tips_below
                if total >= 2:
                    total = 2
                    break
            node.tips_below = total

        if parent_node is not None:
            parent_node.children.add(key)
            if len(parent_node.children) >= 2:
                parent_node.is_branch_point = True
            self._recompute_tips_upward(parent_node)
            self._policy.on_update(self, parent_node)

        self._policy.on_insert(self, node)
        self._reprioritize_keys(newly_live)

        if pin_for_request:
            self._pin_node(request.request_id, node)
        self._req_last_checkpoint[request.request_id] = key
        prev_max = self._req_max_checkpoint.get(request.request_id)
        if prev_max is None or num_tokens >= prev_max[0]:
            self._req_max_checkpoint[request.request_id] = (num_tokens, key)
        return node

    def find_checkpoint(
        self,
        block_hashes: Sequence[BlockHash],
        max_length: int,
        alignment: int,
    ) -> CheckpointNode | None:
        """Find longest resumable checkpoint <= `max_length` aligned to `alignment`."""
        if not self._nodes_by_key:
            return None
        h = self._hash_block_size
        capped = min(max_length, self.max_tokens, len(block_hashes) * h)
        end = round_down(capped, alignment) // h
        step = alignment // h
        for pos in range(end, 0, -step):
            node = self._nodes_by_key.get(block_hashes[pos - 1])
            if node is not None and node.resumable:
                return node
        return None

    def _resolve_blocks_at(
        self,
        hit_length: int,
        block_hashes: Sequence[BlockHash],
        num_request_tokens: int,
        managers: Sequence[SingleTypeKVCacheManager],
        *,
        local: bool = True,
    ) -> dict[int, list[KVCacheBlock]] | None:
        pool = self._block_pool
        null_block = pool.null_block
        h = self._hash_block_size
        resolved: dict[int, list[KVCacheBlock]] = {}

        for group in self._prefix_groups:
            partial_key = (
                block_hashes[hit_length // h - 1]
                if local and hit_length % group.block_size != 0
                else None
            )
            for gid in group.group_ids:
                mgr = managers[gid]
                assert isinstance(mgr, RadixManagerMixin)
                blks = mgr.get_cached_blocks(block_hashes, 0, hit_length)
                if blks is None:
                    return None
                if (
                    partial_key is not None
                    and blks
                    and pool.is_block_unmaterialized(blks[-1])
                ):
                    cached = pool.get_cached_block(partial_key, [gid])
                    if cached and not pool.is_block_unmaterialized(cached[0]):
                        blks[-1] = cached[0]
                resolved[gid] = blks

        for group in self._window_groups:
            if (
                not group.manager_cls.supports_fine_grained_hash_lookup
                and hit_length % group.block_size != 0
            ):
                return None
            first_b, _ = get_required_context_block_range(
                group, hit_length, num_request_tokens
            )
            for gid in group.group_ids:
                mgr = managers[gid]
                assert isinstance(mgr, RadixManagerMixin)
                blks = mgr.get_cached_blocks(block_hashes, first_b, hit_length)
                if blks is None:
                    return None
                resolved[gid] = ([null_block] * first_b) + blks if first_b else blks

        return resolved

    def resolve_checkpoint_blocks(
        self,
        node: CheckpointNode | None,
        block_hashes: Sequence[BlockHash],
        num_request_tokens: int,
        managers: Sequence[SingleTypeKVCacheManager],
        blocks_by_group: list[list[KVCacheBlock]],
        *,
        local: bool = True,
    ) -> int:
        """Populate `blocks_by_group` for `node` using each manager's block lookup."""
        if node is None or not node.resumable:
            return 0
        resolved = self._resolve_blocks_at(
            node.num_tokens,
            block_hashes,
            num_request_tokens,
            managers,
            local=local,
        )
        if resolved is None:
            return 0
        for gid, blks in resolved.items():
            blocks_by_group[gid] = blks
        return node.num_tokens

    def resolve_boundary_blocks(
        self,
        block_hashes: Sequence[BlockHash],
        boundary: int,
        num_request_tokens: int,
        managers: Sequence[SingleTypeKVCacheManager],
        blocks_by_group: list[list[KVCacheBlock]],
        *,
        local: bool = True,
    ) -> bool:
        """Resolve all indexed groups at an unindexed retained boundary."""
        resolved = self._resolve_blocks_at(
            boundary, block_hashes, num_request_tokens, managers, local=local
        )
        if resolved is None:
            return False
        for gid, blks in resolved.items():
            blocks_by_group[gid] = blks
        return True

    def on_hit_admitted(self, request_id: str, hit_key: BlockHash) -> None:
        """Touch and soft-pin the checkpoint when a request adopts its blocks."""
        node = self._nodes_by_key.get(hit_key)
        if node is None:
            return
        self._touch_chain(node)
        self._pin_node(request_id, node)
        self._req_last_checkpoint[request_id] = hit_key
        prev_max = self._req_max_checkpoint.get(request_id)
        if prev_max is None or node.num_tokens >= prev_max[0]:
            self._req_max_checkpoint[request_id] = (node.num_tokens, hit_key)

    def on_request_finished(
        self,
        request_id: str,
        *,
        preempted: bool = False,
        completed: bool = False,
    ) -> BlockHash | None:
        """Release soft pins held by `request_id`; return max prompt key."""
        self._req_last_checkpoint.pop(request_id, None)
        max_ckpt = self._req_max_checkpoint.pop(request_id, None)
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
        if completed and max_ckpt is not None:
            self.mark_turn_tip(max_ckpt[1])
        if pinned:
            # Re-check any unpinned dead ancestor cascade once pins drop to 0.
            for nid in pinned:
                node = self._nodes_by_id.get(nid)
                if (
                    node is not None
                    and not node.resumable
                    and not node.children
                    and node.pins == 0
                ):
                    dead_keys: list[BlockHashWithGroupId] = []
                    self._remove_node(node, dead_keys)
                    self._deprioritize_dead_keys(dead_keys)
        return max_ckpt[1] if max_ckpt is not None else None

    def _remove_node(
        self, node: CheckpointNode, dead_keys: list[BlockHashWithGroupId]
    ) -> None:
        self._policy.on_remove(self, node)
        self._nodes_by_key.pop(node.key, None)
        self._nodes_by_id.pop(node.node_id, None)
        nid = node.node_id
        # Collect window keys before prefix keys so `reversed(dead_keys)` places
        # deeper FA tail blocks at the head of Zone 1 ahead of window blocks.
        for k in node.window_keys:
            if self._unregister_key(k, nid):
                dead_keys.append(k)
        for k in node.partial_prefix_keys:
            if self._unregister_key(k, nid):
                dead_keys.append(k)
        for k in node.prefix_keys:
            if self._unregister_key(k, nid):
                dead_keys.append(k)
        node.prefix_keys = ()
        node.partial_prefix_keys = ()
        node.window_keys = ()
        node.resumable = False

        if node.parent is not None and (parent := self._nodes_by_key.get(node.parent)):
            parent.children.discard(node.key)
            if not parent.resumable and not parent.children and parent.pins == 0:
                self._remove_node(parent, dead_keys)
            else:
                self._recompute_tips_upward(parent)
                self._policy.on_update(self, parent)

    def _evict_node_window(self, node: CheckpointNode) -> int:
        dead_keys: list[BlockHashWithGroupId] = []
        nid = node.node_id
        for k in node.window_keys:
            if self._unregister_key(k, nid):
                dead_keys.append(k)
        for k in node.partial_prefix_keys:
            if self._unregister_key(k, nid):
                dead_keys.append(k)
        node.window_keys = ()
        node.partial_prefix_keys = ()
        node.resumable = False
        if not node.children and node.pins == 0:
            self._remove_node(node, dead_keys)
        else:
            self._policy.on_update(self, node)
            if node.parent is not None and (p := self._nodes_by_key.get(node.parent)):
                self._policy.on_update(self, p)
        return self._deprioritize_dead_keys(dead_keys)

    def _evict_leaf_and_cascade(self, node: CheckpointNode) -> int:
        assert not node.children
        dead_keys: list[BlockHashWithGroupId] = []
        self._remove_node(node, dead_keys)
        return self._deprioritize_dead_keys(dead_keys)

    def _kill_subtree(self, root: CheckpointNode) -> int:
        dead_keys: list[BlockHashWithGroupId] = []
        parent_key = root.parent
        stack = [root]
        order: list[CheckpointNode] = []
        while stack:
            curr = stack.pop()
            order.append(curr)
            for ck in curr.children:
                if (child := self._nodes_by_key.get(ck)) is not None:
                    stack.append(child)
        for curr in reversed(order):
            self._policy.on_remove(self, curr)
            self._nodes_by_key.pop(curr.key, None)
            self._nodes_by_id.pop(curr.node_id, None)
            nid = curr.node_id
            for k in curr.window_keys:
                if self._unregister_key(k, nid):
                    dead_keys.append(k)
            for k in curr.partial_prefix_keys:
                if self._unregister_key(k, nid):
                    dead_keys.append(k)
            for k in curr.prefix_keys:
                if self._unregister_key(k, nid):
                    dead_keys.append(k)
            curr.children.clear()
            curr.resumable = False
        if parent_key is not None and (parent := self._nodes_by_key.get(parent_key)):
            parent.children.discard(root.key)
            if not parent.resumable and not parent.children and parent.pins == 0:
                self._remove_node(parent, dead_keys)
            else:
                self._recompute_tips_upward(parent)
                self._policy.on_update(self, parent)
        return self._deprioritize_dead_keys(dead_keys)

    def make_room(self, shortfall: int) -> None:
        """Evict logical checkpoints (Zone 2 -> Zone 1) until `shortfall` is met."""
        if self._in_eviction or shortfall <= 0:
            return
        self._in_eviction = True
        try:
            while shortfall > 0:
                victim = self._policy.select_victim(self)
                if victim is None:
                    break
                node, action = victim
                if action == "window":
                    freed = self._evict_node_window(node)
                else:
                    freed = self._evict_leaf_and_cascade(node)
                shortfall -= freed
        finally:
            self._in_eviction = False

    def on_key_evicted(
        self,
        key: BlockHashWithGroupId,
        promoted_to: BlockHashWithGroupId | None = None,
    ) -> None:
        """Handle last-block key removal or partial->full promotion from BlockPool."""
        owners = self._key_to_nodes.pop(key, None)
        if owners is None:
            return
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
                self._register_key(promoted_to, nid)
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
        self._key_to_nodes.clear()
        self._req_pins.clear()
        self._req_last_checkpoint.clear()
        self._req_max_checkpoint.clear()
        self.max_tokens = 0
        self._policy.clear()

    def check_invariants(self) -> None:
        """Assert structural and key-ownership invariants (for testing)."""
        assert len(self._nodes_by_key) == len(self._nodes_by_id)
        expected_owners: dict[BlockHashWithGroupId, set[int]] = {}
        expected_pins: dict[int, int] = {}
        for pinned_ids in self._req_pins.values():
            for nid in pinned_ids:
                expected_pins[nid] = expected_pins.get(nid, 0) + 1

        for key, node in self._nodes_by_key.items():
            assert node.key == key
            assert self._nodes_by_id.get(node.node_id) is node
            assert node.pins == expected_pins.get(node.node_id, 0)
            if node.parent is not None:
                p = self._nodes_by_key[node.parent]
                assert key in p.children
            for ck in node.children:
                assert self._nodes_by_key[ck].parent == key
            for k in (*node.prefix_keys, *node.partial_prefix_keys, *node.window_keys):
                expected_owners.setdefault(k, set()).add(node.node_id)

        assert set(self._key_to_nodes) == set(expected_owners)
        for k, owners in self._key_to_nodes.items():
            owner_set = {owners} if isinstance(owners, int) else owners
            assert owner_set == expected_owners[k]
