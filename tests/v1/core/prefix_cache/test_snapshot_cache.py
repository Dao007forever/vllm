# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Focused unit tests for SnapshotCache ownership and eviction."""

from __future__ import annotations

import weakref
from dataclasses import dataclass

import pytest

from tests.v1.core.test_prefix_caching import make_request
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.snapshot_block_pool import SnapshotBlockPool
from vllm.v1.core.snapshot_cache import SnapshotCache, SnapshotNode
from vllm.v1.kv_cache_interface import PrefixLookupGroup


class _FullGroupManager:
    can_refill_context = False
    requires_full_context = True


class _WindowGroupManager:
    can_refill_context = False
    requires_full_context = False


@dataclass(frozen=True)
class _FakeManagerConfig:
    manager_cls: type


def _make_key(label: str) -> BlockHash:
    return BlockHash(label.encode().ljust(32, b"\x00"))


def _make_dual_pool_cache(
    host_blocks: int = 8,
    gpu_blocks: int = 8,
    block_size: int = 16,
    host_block_size: int | None = None,
) -> tuple[SnapshotCache, SnapshotBlockPool, SnapshotBlockPool]:
    """Build a SnapshotCache with a full-context host pool (gid 0) and a
    latest-block window GPU pool (gid 1)."""
    host_pool = SnapshotBlockPool(
        num_gpu_blocks=host_blocks,
        enable_caching=True,
        hash_block_size=block_size,
    )
    gpu_pool = SnapshotBlockPool(
        num_gpu_blocks=gpu_blocks,
        enable_caching=True,
        hash_block_size=block_size,
    )
    groups = [
        PrefixLookupGroup(
            _FakeManagerConfig(_FullGroupManager), host_block_size or block_size, [0]
        ),  # type: ignore[arg-type]
        PrefixLookupGroup(_FakeManagerConfig(_WindowGroupManager), block_size, [1]),  # type: ignore[arg-type]
    ]
    cache = SnapshotCache(
        hash_block_size=block_size,
        groups=groups,
        block_pools=[weakref.proxy(host_pool), weakref.proxy(gpu_pool)],
    )
    host_pool.snapshot_cache = cache
    gpu_pool.snapshot_cache = cache
    return cache, host_pool, gpu_pool


def _alloc_cached_block(
    pool: SnapshotBlockPool,
    key: BlockHash,
    gid: int,
    num_tokens: int,
    *,
    release_reader: bool = True,
) -> KVCacheBlock:
    (blk,) = pool.get_new_blocks(1)
    pool._insert_block_hash(
        make_block_hash_with_group_id(key, gid), blk, num_tokens=num_tokens
    )
    if release_reader:
        pool.free_blocks([blk])
    return blk


def _insert_blocks(
    cache: SnapshotCache,
    prefix_hash: BlockHash,
    parent: BlockHash | None,
    num_tokens: int,
    first_block: list[int],
    blocks_by_group: list[list[KVCacheBlock]],
    num_prompt_tokens: int,
    *,
    block_hashes: list[BlockHash] | None = None,
) -> None:
    logical = [
        [
            pool.logical_block(b.block_hash, b)
            for b in blocks
            if b.block_hash is not None
        ]
        for pool, blocks in zip(cache.block_pools, blocks_by_group)
    ]
    if block_hashes is None:
        block_hashes = [prefix_hash]
        ancestor = parent
        while ancestor is not None:
            node = cache.nodes[ancestor]
            block_hashes.insert(0, ancestor)
            ancestor = node.parent
        assert len(block_hashes) * cache.hash_block_size == num_tokens
    cache.insert(
        prefix_hash,
        SnapshotNode(parent, num_tokens, first_block, logical),
        num_prompt_tokens,
        block_hashes=block_hashes,
    )


def test_tombstone_keeps_only_complete_prefix_across_new_branches():
    cache, hp, gp = _make_dual_pool_cache(host_block_size=32)
    a, b, c = (_make_key(k) for k in "abc")
    full = _alloc_cached_block(hp, b, 0, 32)
    partial = _alloc_cached_block(hp, c, 0, 48)
    state = _alloc_cached_block(gp, c, 1, 48)
    _insert_blocks(
        cache,
        c,
        None,
        48,
        [0, 2],
        [[full, partial], [state]],
        48,
        block_hashes=[a, b, c],
    )

    for label in ("d", "e", "f"):
        if label == "f":
            cache._evict(c)
            assert not hp.is_key_held(partial.block_hash)
            assert not gp.is_key_held(state.block_hash)
        key = _make_key(label)
        path = [a, b, c, key]
        parent = cache.find_snapshot(path, 48, 16)
        tail = _alloc_cached_block(hp, key, 0, 64)
        window = _alloc_cached_block(gp, key, 1, 64)
        host = [tail] if parent is not None else [full, tail]
        _insert_blocks(
            cache, key, parent, 64, [0, 3], [host, [window]], 64, block_hashes=path
        )

    assert cache.find_snapshot([a, b, c], 48, 16) is None
    assert hp.logical_blocks[full.block_hash].owners == c
    for node in cache.nodes.values():
        out: list[list[KVCacheBlock]] = [[], []]
        cache.get_snapshot_blocks(node, out, hp.null_block)
        assert len(node.blocks[0]) == 1 and out[0][0] is full
    hp.evict_blocks({full.block_id})
    assert not cache.nodes and not cache._forks
    assert not any(hp.hold_counts) and not any(gp.hold_counts)


def test_prefix_owner_pruned_after_last_child():
    """A long prefix stays owned once, including during lazy offload preview."""
    n = 128
    cache, hp, gp = _make_dual_pool_cache(host_blocks=n + 3)
    path = [_make_key(str(i)) for i in range(n + 2)]
    blocks = [_alloc_cached_block(hp, k, 0, 16 * (i + 1)) for i, k in enumerate(path)]
    states = [
        _alloc_cached_block(gp, path[i - 1], 1, 16 * i) for i in (n, n + 1, n + 2)
    ]
    parent = None
    for i, state in zip((n, n + 1, n + 2), states):
        start = i - 1 if parent is not None else 0
        _insert_blocks(
            cache,
            path[i - 1],
            parent,
            i * 16,
            [0, i - 1],
            [blocks[start:i], [state]],
            i * 16,
            block_hashes=path,
        )
        parent = path[i - 1]
    cache._evict(path[n - 1])
    cache._evict(path[n])
    leaf = cache.nodes[path[-1]]
    assert len(leaf.blocks[0]) <= 2
    assert cache.find_snapshot(path, 16 * (n + 1), 16) is None
    out: list[list[KVCacheBlock]] = [[], []]
    cache.get_snapshot_blocks(leaf, out, hp.null_block)
    assert out[0] == blocks
    assert {b.block_id for b in hp.get_offload_candidates(n + 2)} == {
        b.block_id for b in blocks
    }
    assert sum(hp.hold_counts) == n + 2
    cache._evict(path[-1])
    assert not any(hp.hold_counts) and not any(gp.hold_counts)
    assert not cache._forks and not cache._root_edges
    assert not hp.logical_blocks and not gp.logical_blocks


def test_logical_ownership_cow_redirect_and_pool_isolation():
    """Two snapshots share a GPU key held by GPU block 7 while host block 7
    holds an independent dependency. Moving the GPU key to GPU block 12
    redirects both snapshots without rewriting their keys, keeps host block 7
    untouched, keeps old GPU block 7 pinned until its active reader releases,
    and invalidation with no replacement drops affected hits."""
    cache, host_pool, gpu_pool = _make_dual_pool_cache(host_blocks=16, gpu_blocks=16)

    host_pad = host_pool.get_new_blocks(6)
    gpu_pad = gpu_pool.get_new_blocks(6)

    key_s1 = _make_key("s1")
    key_s2 = _make_key("s2")
    shared_gpu_bh = _make_key("shared_gpu")

    h7 = _alloc_cached_block(host_pool, key_s1, 0, 16)
    g7 = _alloc_cached_block(gpu_pool, shared_gpu_bh, 1, 16, release_reader=False)
    assert h7.block_id == 7 and g7.block_id == 7
    assert g7.ref_cnt == 1

    h8 = _alloc_cached_block(host_pool, key_s2, 0, 16)
    gpu_mid = gpu_pool.get_new_blocks(4)
    (g12,) = gpu_pool.get_new_blocks(1)
    assert g12.block_id == 12
    gpu_pool.free_blocks([g12])

    _insert_blocks(cache, key_s1, None, 16, [0, 0], [[h7], [g7]], 16)
    _insert_blocks(cache, key_s2, None, 16, [0, 0], [[h8], [g7]], 16)
    s1_keys_before = [list(ks) for ks in cache.nodes[key_s1].blocks]
    s2_keys_before = [list(ks) for ks in cache.nodes[key_s2].blocks]
    shared = cache.nodes[key_s1].blocks[1][0]
    assert shared is cache.nodes[key_s2].blocks[1][0]
    assert shared.holder is g7
    assert gpu_pool.hold_counts[g7.block_id] == 1
    h7_hash_before = h7.block_hash
    assert host_pool.is_held(h7)

    # Move GPU key from GPU block 7 to GPU block 12 (CoW).
    gpu_pool.move_block_hashes(g7, g12)
    assert shared.holder is g12

    # Both snapshots resolve to GPU block 12 without rewriting their keys.
    assert cache.nodes[key_s1].blocks == s1_keys_before
    assert cache.nodes[key_s2].blocks == s2_keys_before
    out1: list[list[KVCacheBlock]] = [[], []]
    out2: list[list[KVCacheBlock]] = [[], []]
    assert (
        cache.get_snapshot_blocks(cache.nodes[key_s1], out1, gpu_pool.null_block) == 16
    )
    assert (
        cache.get_snapshot_blocks(cache.nodes[key_s2], out2, gpu_pool.null_block) == 16
    )
    assert out1[1] == [g12] and out2[1] == [g12]
    assert out1[0] == [h7]

    # Host block 7 kept its hash, owner, and held state completely untouched.
    assert h7_hash_before is not None
    assert h7.block_hash == h7_hash_before
    assert host_pool.is_held(h7)
    assert host_pool.logical_blocks[h7_hash_before].holder is h7

    # Old GPU block 7 becomes reusable only after its active reader releases.
    assert g7.prev_free_block is None and not gpu_pool.is_held(g7)
    assert gpu_pool.is_held(g12)
    gpu_pool.free_blocks([g7])
    assert g7.prev_free_block is not None and not gpu_pool.is_held(g7)

    # Invalidating GPU block 12 with no replacement drops affected snapshots
    # safely and returns host block 7 to host_pool's free queue.
    gpu_pool.evict_blocks({g12.block_id})
    assert key_s1 not in cache.nodes and key_s2 not in cache.nodes
    assert not host_pool.is_held(h7)
    assert h7.prev_free_block is not None

    host_pool.free_blocks(host_pad)
    gpu_pool.free_blocks(gpu_pad + gpu_mid)
    assert host_pool.reset_prefix_cache()
    assert gpu_pool.reset_prefix_cache()


def test_cow_moves_both_holds_and_only_last_release_returns_block():
    init_none_hash(sha256)
    req = make_request("two-keys", list(range(32)), 16, sha256)
    cache, pool, _ = _make_dual_pool_cache(host_block_size=32)
    src, dst = pool.get_new_blocks(2)
    pool.cache_full_blocks(req, [src], 0, 1, 32, 0)
    partial = pool.cache_partial_block(req, src, 16, 0, 32)
    assert src.block_hash is not None and partial is not None
    full_key = pool.logical_block(src.block_hash)
    partial_key = pool.logical_block(partial)
    a, b = req.block_hashes
    first = SnapshotNode(None, 16, [0, 0], [[partial_key], []])
    second = SnapshotNode(a, 32, [0, 0], [[full_key], []])
    cache.insert(a, first, 32, block_hashes=[a])
    cache.insert(b, second, 32, block_hashes=[a, b])

    pool.move_block_hashes(src, dst)
    assert not pool.is_held(src)
    assert pool.hold_counts[dst.block_id] == 2
    pool.free_blocks([src])
    pool.unpin_blocks([dst], lambda _: None)
    assert list(cache.preview_evictions(1)) == []
    assert list(cache.preview_evictions(2)) == [dst]
    cache._evict(a)
    assert pool.is_held(dst) and dst.prev_free_block is None
    cache._evict(b)
    assert not pool.is_held(dst) and dst.prev_free_block is not None
    assert pool.free_block_queue.num_free_blocks == pool.get_num_free_blocks()


def test_partial_snapshot_survives_eviction_of_longer_holder():
    init_none_hash(sha256)
    req = make_request("partial-copy", list(range(32)), 16, sha256)
    key = req.block_hashes[0]
    cache, host, gpu = _make_dual_pool_cache(host_block_size=32)
    full, short = host.get_new_blocks(2)
    host.cache_full_blocks(req, [full], 0, 1, 32, 0)
    partial = host.cache_partial_block(req, full, 16, 0, 32)
    assert partial is not None
    assert host.cache_partial_block(req, short, 16, 0, 32) == partial
    host.new_step_starts()
    state = _alloc_cached_block(gpu, key, 1, 16)
    assert state.block_hash is not None
    blocks = [
        [host.logical_block(partial, full)],
        [gpu.logical_block(state.block_hash)],
    ]
    cache.insert(key, SnapshotNode(None, 16, [0, 0], blocks), 16, block_hashes=[key])
    host.free_blocks([full, short])
    assert host.is_held(full) and not host.is_held(short)

    host.evict_blocks({full.block_id})
    assert cache.find_snapshot([key], 16, 16) == key
    out: list[list[KVCacheBlock]] = [[], []]
    cache.get_snapshot_blocks(cache.nodes[key], out, host.null_block)
    assert out == [[short], [state]]
    assert host.is_held(short) and not host.is_held(full)


def test_logical_ownership_surviving_owner_uses_replacement_copy():
    """Dropping one snapshot keeps the shared key live across a copy eviction."""
    cache, host, gpu = _make_dual_pool_cache()
    a, b, shared = map(_make_key, ("a", "b", "shared"))
    first = _alloc_cached_block(host, shared, 0, 16)
    preferred = _alloc_cached_block(host, shared, 0, 16)
    ga = _alloc_cached_block(gpu, a, 1, 16)
    gb = _alloc_cached_block(gpu, b, 1, 16)
    _insert_blocks(cache, a, None, 16, [0, 0], [[preferred], [ga]], 16)
    _insert_blocks(cache, b, None, 16, [0, 0], [[first], [gb]], 16)

    gpu.evict_blocks({ga.block_id})
    assert a not in cache.nodes
    out: list[list[KVCacheBlock]] = [[], []]
    cache.get_snapshot_blocks(cache.nodes[b], out, host.null_block)
    assert out == [[preferred], [gb]]

    host.evict_blocks({preferred.block_id})
    cache.get_snapshot_blocks(cache.nodes[b], out, host.null_block)
    assert out == [[first], [gb]]
    host.evict_blocks({first.block_id})
    assert not cache.nodes
    assert gb.prev_free_block is not None


def test_snapshot_bulk_resolution_preserves_unheld_keys_and_order():
    cache, host, gpu = _make_dual_pool_cache()
    a, b = _make_key("a"), _make_key("b")
    held = _alloc_cached_block(host, a, 0, 16)
    unheld = _alloc_cached_block(host, b, 0, 32)
    state = _alloc_cached_block(gpu, a, 1, 16)
    _insert_blocks(cache, a, None, 16, [0, 0], [[held], [state]], 16)
    assert held.block_hash is not None and unheld.block_hash is not None
    keys = [held.block_hash, unheld.block_hash, held.block_hash]
    handles = [host.logical_block(k) for k in keys]
    assert [logical.holder for logical in handles] == [held, unheld, held]
    assert handles[0] is handles[2]
    assert not host.is_key_held(unheld.block_hash)


@pytest.mark.parametrize("existing", [False, True])
def test_partial_promotion_has_one_logical_holder(existing: bool):
    """A partial owner survives promotion and shares any existing full key."""
    init_none_hash(sha256)
    req = make_request("promote", list(range(32)), 16, sha256)
    a, b = req.block_hashes
    cache, host, gpu = _make_dual_pool_cache(host_block_size=32)
    part = _alloc_cached_block(host, a, 0, 16, release_reader=False)
    state = _alloc_cached_block(gpu, a, 1, 16)
    _insert_blocks(cache, a, None, 16, [0, 0], [[part], [state]], 16)
    original = cache.nodes[a].blocks[0][0]
    old_key = original.key
    target = original
    if existing:
        full = _alloc_cached_block(host, b, 0, 32)
        state_b = _alloc_cached_block(gpu, b, 1, 32)
        _insert_blocks(cache, b, a, 32, [0, 1], [[full], [state_b]], 32)
        target = cache.nodes[b].blocks[0][0]
        assert target is not original

    host.cache_full_blocks(req, [part], 0, 1, 32, 0)
    host.free_blocks([part])
    assert old_key not in host.logical_blocks
    assert part.block_hash is not None
    assert host.logical_blocks[part.block_hash] is target
    assert cache.nodes[a].blocks[0][0] is target
    if existing:
        assert original.owners is None
        assert target.owners == {a, b}
        assert target.holder is full
        host.evict_blocks({full.block_id})
        assert cache.nodes[b].blocks[0][0] is target
    assert target.holder is part
    out: list[list[KVCacheBlock]] = [[], []]
    assert cache.get_snapshot_blocks(cache.nodes[a], out, host.null_block) == 16
    assert out == [[part], [state]]
    host.evict_blocks({part.block_id})
    assert not cache.nodes and not host.logical_blocks and not gpu.logical_blocks


def test_rejected_reset_preserves_logical_ownership():
    cache, host, gpu = _make_dual_pool_cache()
    key = _make_key("active")
    block = _alloc_cached_block(host, key, 0, 16, release_reader=False)
    state = _alloc_cached_block(gpu, key, 1, 16)
    _insert_blocks(cache, key, None, 16, [0, 0], [[block], [state]], 16)
    logical = cache.nodes[key].blocks[0][0]

    assert not host.reset_prefix_cache()
    assert host.logical_blocks[logical.key] is logical
    host.free_blocks([block])
    assert block.prev_free_block is None
    assert host.reset_prefix_cache()
    assert not cache.nodes and not host.logical_blocks and not gpu.logical_blocks
    assert logical.owners is None
    assert state.prev_free_block is not None
