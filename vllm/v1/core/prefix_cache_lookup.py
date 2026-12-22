# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefix cache lookups over request hashes at the hash block size."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import PrefixLookupGroup

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool


def get_required_context_block_range(
    group: PrefixLookupGroup, hit_length: int, num_request_tokens: int
) -> tuple[int, int]:
    """Return the half-open block range needed to resume at `hit_length`."""
    get_req = getattr(group.manager_cls, "get_num_required_context_tokens", None)
    context_tokens = (
        get_req(group.manager_config.params, hit_length, num_request_tokens)
        if get_req is not None
        else hit_length
    )
    end = cdiv(hit_length, group.block_size)
    start = (
        max(0, hit_length - context_tokens) // group.block_size
        if context_tokens
        else end
    )
    return start, end


def split_lookup_groups(
    groups: list[PrefixLookupGroup],
) -> tuple[list[PrefixLookupGroup], list[PrefixLookupGroup]]:
    """Split lookup groups into full-context and limited-context groups."""
    full_context, limited_context = [], []
    for group in groups:
        if issubclass(group.manager_cls, FullAttentionManager):
            full_context.append(group)
        else:
            limited_context.append(group)
    return full_context, limited_context


def extend_full_context_hit(
    group: PrefixLookupGroup,
    pool: BlockPool,
    block_hashes: Sequence[BlockHash],
    start: int,
    end: int,
    alignment: int,
    blocks_by_group: list[list[KVCacheBlock]] | None = None,
) -> int:
    """Extend a full-context hit from `start` toward `end` using `block_hashes`."""
    _, size, group_ids = group
    hash_size = pool.hash_block_size
    step = size if blocks_by_group is not None else max(size, alignment)
    stride = step // hash_size
    num_hashes = min(end // hash_size, len(block_hashes))
    matched = start // step * stride
    for i in range(matched + stride, num_hashes + 1, stride):
        blocks = pool.get_cached_block(block_hashes[i - 1], group_ids)
        if not blocks:
            break
        if blocks_by_group is not None:
            if len(group_ids) == 1:
                blocks_by_group[group_ids[0]].append(blocks[0])
            else:
                for gid, block in zip(group_ids, blocks):
                    blocks_by_group[gid].append(block)
        matched = i

    if alignment < size:
        assert alignment == hash_size
        last = min(num_hashes, matched + stride - 1)
        for i in range(last, max(start // hash_size, matched), -1):
            blocks = pool.get_cached_block(block_hashes[i - 1], group_ids)
            if blocks:
                if blocks_by_group is not None:
                    for gid, block in zip(group_ids, blocks):
                        blocks_by_group[gid].append(block)
                matched = i
                break

    hit = max(start, round_down(matched * hash_size, alignment))
    if blocks_by_group is not None and (start % size or alignment > size):
        for gid in group_ids:
            blocks = blocks_by_group[gid]
            if start % size and hit > start:
                del blocks[start // size]
            del blocks[cdiv(hit, size) :]
    return hit


def extend_group_hit(
    group: PrefixLookupGroup,
    pool: BlockPool,
    block_hashes: Sequence[BlockHash],
    start: int,
    end: int,
    alignment: int,
    num_request_tokens: int,
    blocks_by_group: list[list[KVCacheBlock]],
) -> int:
    """Extend one group's hit beyond `start` up to `end`."""
    config, size, group_ids = group
    if issubclass(config.manager_cls, FullAttentionManager):
        return extend_full_context_hit(
            group, pool, block_hashes, start, end, alignment, blocks_by_group
        )

    hash_size = pool.hash_block_size
    if not config.manager_cls.supports_fine_grained_hash_lookup:
        alignment = max(alignment, size)
    hit = round_down(end, alignment)

    get_req = getattr(config.manager_cls, "get_num_required_context_tokens", None)
    if get_req is not None:
        while hit > start:
            context = get_req(config.params, hit, num_request_tokens)
            if context != 1:
                break
            blocks = pool.get_cached_block(
                block_hashes[hit // hash_size - 1], group_ids
            )
            if blocks:
                index = (hit - 1) // size
                for gid, block in zip(group_ids, blocks):
                    blocks_by_group[gid] = [pool.null_block] * index
                    blocks_by_group[gid].append(block)
                return hit
            hit -= alignment

    checked_from = cdiv(hit, size)
    while hit > start:
        first, count = get_required_context_block_range(group, hit, num_request_tokens)
        end_block = count if alignment < size else min(count, checked_from)
        checked_from = first
        for i in range(max(first, start // size), end_block):
            block_end = min(hit, (i + 1) * size)
            blocks = pool.get_cached_block(
                block_hashes[block_end // hash_size - 1], group_ids
            )
            if blocks is None:
                hit = (
                    hit - alignment
                    if alignment < size
                    else round_down(i * size, alignment)
                )
                break
            for gid, block in zip(group_ids, blocks):
                group_blocks = blocks_by_group[gid]
                if i >= len(group_blocks):
                    group_blocks.extend([pool.null_block] * (count - len(group_blocks)))
                group_blocks[i] = block
        else:
            break

    hit = max(start, hit)
    count = cdiv(hit, size)
    for gid in group_ids:
        blocks = blocks_by_group[gid]
        del blocks[count:]
        if not blocks:
            blocks_by_group[gid] = [pool.null_block] * count
        elif start and hit > start:
            blocks[:checked_from] = [pool.null_block] * checked_from
    return hit


def replace_unmaterialized_tail(
    pool: BlockPool, gid: int, blocks: list[KVCacheBlock], key: BlockHash
) -> None:
    """Swap an unmaterialized last block for a cached materialized copy."""
    if blocks and pool.is_block_unmaterialized(blocks[-1]):
        cached = pool.get_cached_block(key, [gid])
        if cached and not pool.is_block_unmaterialized(cached[0]):
            blocks[-1] = cached[0]


def resolve_unmaterialized_full_partial_hit(
    group: PrefixLookupGroup,
    pools: Sequence[BlockPool],
    block_hashes: Sequence[BlockHash],
    hit: int,
    blocks_by_group: list[list[KVCacheBlock]],
) -> None:
    """Replace an unmaterialized partial tail with a materialized copy if cached."""
    if hit % group.block_size == 0 or group.manager_cls.retains_longer_hit:
        return
    for gid in group.group_ids:
        pool = pools[gid]
        key = block_hashes[hit // pool.hash_block_size - 1]
        replace_unmaterialized_tail(pool, gid, blocks_by_group[gid], key)


def lookup_cached_blocks(
    full: list[PrefixLookupGroup],
    limited: list[PrefixLookupGroup],
    block_hashes: Sequence[BlockHash],
    max_length: int,
    alignment: int,
    num_request_tokens: int,
    pools: Sequence[BlockPool],
    num_groups: int,
    *,
    local: bool = False,
) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
    """Reconcile longest common prefix across full and limited-context groups."""
    blocks_by_group: list[list[KVCacheBlock]] = [[] for _ in range(num_groups)]
    end = round_down(
        min(max_length, len(block_hashes) * pools[0].hash_block_size),
        alignment,
    )
    if full:
        hit = shared = min(
            extend_full_context_hit(
                group,
                pools[group.group_ids[0]],
                block_hashes,
                0,
                end,
                alignment,
                blocks_by_group,
            )
            for group in full
        )
    else:
        hit, shared = end, 0

    group_idx = 0
    while group_idx < len(limited):
        group = limited[group_idx]
        previous = hit
        hit = extend_group_hit(
            group,
            pools[group.group_ids[0]],
            block_hashes,
            0,
            hit,
            alignment,
            num_request_tokens,
            blocks_by_group,
        )
        shared = max(shared, hit)
        if group_idx > 0 and hit < previous:
            group_idx = 0
        else:
            group_idx += 1

    for group in full:
        if local and group.manager_cls.retains_longer_hit:
            continue
        count = cdiv(hit, group.block_size)
        for gid in group.group_ids:
            del blocks_by_group[gid][count:]
        if local:
            resolve_unmaterialized_full_partial_hit(
                group, pools, block_hashes, hit, blocks_by_group
            )

    extra = shared - hit if limited else 0
    return tuple(blocks_by_group), hit, extra
