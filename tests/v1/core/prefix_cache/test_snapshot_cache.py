# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Focused unit tests for SnapshotCache eviction, ranking, and lookup."""

from __future__ import annotations

import weakref
from concurrent.futures import Future
from dataclasses import dataclass

import pytest

from tests.v1.core.test_prefix_caching import (
    _make_hybrid_kv_cache_config,
    make_hisparse_kv_cache_config,
    make_kv_cache_manager,
    make_request,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.snapshot_block_pool import SnapshotBlockPool
from vllm.v1.core.snapshot_cache import SnapshotCache, SnapshotNode
from vllm.v1.core.tiered_snapshot import SnapshotStorePlanner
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


def _drain_free_queue(pool: SnapshotBlockPool) -> list[KVCacheBlock]:
    n = pool.free_block_queue.num_free_blocks
    return pool.get_new_blocks(n) if n else []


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
            block_hashes[:0] = node.edge_hashes
            ancestor = node.parent
        assert len(block_hashes) * cache.hash_block_size == num_tokens
    cache.insert(
        prefix_hash,
        SnapshotNode(parent, num_tokens, first_block, logical),
        num_prompt_tokens,
        block_hashes=block_hashes,
    )


def test_pool_aware_eviction_identical_block_ids_across_pools():
    """Block IDs are pool-local: host block 1 and GPU block 1 are distinct."""
    cache, host_pool, gpu_pool = _make_dual_pool_cache(host_blocks=4, gpu_blocks=4)
    key_a = _make_key("a")
    key_x = _make_key("x")
    key_b = _make_key("b")

    h1 = _alloc_cached_block(host_pool, key_a, 0, 16)
    g1 = _alloc_cached_block(gpu_pool, key_a, 1, 16)
    # Confirm identical numeric IDs in different pools.
    assert h1.block_id == g1.block_id == 1

    h3 = _alloc_cached_block(host_pool, key_x, 0, 16)
    g3 = _alloc_cached_block(gpu_pool, key_x, 1, 16)
    h2 = _alloc_cached_block(host_pool, key_b, 0, 32)
    g2 = _alloc_cached_block(gpu_pool, key_b, 1, 32)

    _insert_blocks(cache, key_a, None, 16, [0, 0], [[h1], [g1]], 16)
    _insert_blocks(cache, key_x, None, 16, [0, 0], [[h3], [g3]], 16)
    _insert_blocks(cache, key_b, key_a, 32, [0, 1], [[h2], [g2]], 32)

    assert host_pool.free_block_queue.num_free_blocks == 0
    assert gpu_pool.free_block_queue.num_free_blocks == 0

    # Host allocation skips A (B still needs H1) and evicts X (frees H3 and G3).
    (taken_host,) = host_pool.get_new_blocks(1)
    assert taken_host is h3
    assert set(cache.nodes) == {key_a, key_b}
    assert list(cache.lru) == [key_a, key_b]
    assert host_pool.free_block_queue.num_free_blocks == 0
    assert gpu_pool.free_block_queue.num_free_blocks == 1
    assert g3.prev_free_block is not None

    # Full drain of host pool: B is evicted to free H2, then A (now leaf) frees H1.
    taken_more = host_pool.get_new_blocks(2)
    assert set(b.block_id for b in taken_more) == {h1.block_id, h2.block_id}
    assert not cache.nodes
    assert host_pool.get_num_free_blocks() == 0
    assert gpu_pool.free_block_queue.num_free_blocks == 3

    host_pool.free_blocks([taken_host, *taken_more])
    assert host_pool.reset_prefix_cache()
    assert gpu_pool.reset_prefix_cache()


def test_pool_aware_eviction_active_reader_and_delayed_host_write():
    """Active host reader (delayed write) keeps A off host eviction even when
    its GPU block is idle, without disturbing A's LRU position."""
    cache, host_pool, gpu_pool = _make_dual_pool_cache(host_blocks=4, gpu_blocks=4)
    key_a = _make_key("a")
    key_x = _make_key("x")

    # A has an active host write (ref_cnt=1) and an idle GPU block (ref_cnt=0).
    h_a = _alloc_cached_block(host_pool, key_a, 0, 16, release_reader=False)
    g_a = _alloc_cached_block(gpu_pool, key_a, 1, 16, release_reader=True)
    h_x = _alloc_cached_block(host_pool, key_x, 0, 16, release_reader=True)
    g_x = _alloc_cached_block(gpu_pool, key_x, 1, 16, release_reader=True)

    _insert_blocks(cache, key_a, None, 16, [0, 0], [[h_a], [g_a]], 16)
    _insert_blocks(cache, key_x, None, 16, [0, 0], [[h_x], [g_x]], 16)
    drain = _drain_free_queue(host_pool)

    # Host allocation skips A (active host reader) and evicts X.
    (got,) = host_pool.get_new_blocks(1)
    assert got is h_x
    assert list(cache.lru) == [key_a]
    assert h_a.ref_cnt == 1 and h_a.block_hash is not None
    assert host_pool.is_key_held(h_a.block_hash)

    # Once the delayed write finishes, GPU pressure can reclaim A cleanly.
    host_pool.free_blocks([h_a])
    gpu_drain = _drain_free_queue(gpu_pool)
    (got_gpu,) = gpu_pool.get_new_blocks(1)
    assert got_gpu is g_a
    assert not cache.nodes

    host_pool.free_blocks([*drain, got])
    gpu_pool.free_blocks([*gpu_drain, got_gpu])
    assert host_pool.reset_prefix_cache()
    assert gpu_pool.reset_prefix_cache()


def test_pool_aware_eviction_multiple_children_min_first_block():
    """With multiple children, only blocks before the earliest child's
    `first_block` are released on parent eviction."""
    cache, host_pool, gpu_pool = _make_dual_pool_cache(host_blocks=6, gpu_blocks=6)
    key_p = _make_key("p")
    key_c1 = _make_key("c1")
    key_c2 = _make_key("c2")
    key_x = _make_key("x")

    hp0 = _alloc_cached_block(host_pool, _make_key("p0"), 0, 16)
    hp1 = _alloc_cached_block(host_pool, key_p, 0, 32)
    gp = _alloc_cached_block(gpu_pool, key_p, 1, 32)

    # C1 inherits from first_block=1 (needs hp1, not hp0); C2 needs hp0 and hp1.
    hc1 = _alloc_cached_block(host_pool, key_c1, 0, 48)
    gc1 = _alloc_cached_block(gpu_pool, key_c1, 1, 48)
    hc2 = _alloc_cached_block(host_pool, key_c2, 0, 48)
    gc2 = _alloc_cached_block(gpu_pool, key_c2, 1, 48)
    hx = _alloc_cached_block(host_pool, key_x, 0, 16)
    gx = _alloc_cached_block(gpu_pool, key_x, 1, 16)

    _insert_blocks(
        cache,
        key_p,
        None,
        32,
        [0, 1],
        [[hp0, hp1], [gp]],
        32,
        block_hashes=[_make_key("p0"), key_p],
    )
    _insert_blocks(cache, key_x, None, 16, [0, 0], [[hx], [gx]], 16)
    _insert_blocks(cache, key_c1, key_p, 48, [1, 2], [[hc1], [gc1]], 48)
    _insert_blocks(cache, key_c2, key_p, 48, [0, 2], [[hc2], [gc2]], 48)

    assert host_pool.free_block_queue.num_free_blocks == 0
    # P has 2 children and C2 inherits hp0..hp1, so host pressure evicts X.
    (got,) = host_pool.get_new_blocks(1)
    assert got is hx
    assert {key_p, key_c1, key_c2} == set(cache.nodes)

    host_pool.free_blocks([got])
    cache.clear()
    assert host_pool.reset_prefix_cache()
    assert gpu_pool.reset_prefix_cache()


def test_pool_aware_eviction_shared_references_progress_path():
    """When two snapshots share the only idle block in the requesting pool
    through one logical key, eviction falls back to the progress path and frees
    the block on the second eviction."""
    cache, host_pool, gpu_pool = _make_dual_pool_cache(host_blocks=3, gpu_blocks=4)
    key_s1 = _make_key("s1")
    key_s2 = _make_key("s2")

    h_shared = _alloc_cached_block(host_pool, _make_key("shared"), 0, 16)
    g1 = _alloc_cached_block(gpu_pool, key_s1, 1, 16)
    g2 = _alloc_cached_block(gpu_pool, key_s2, 1, 16)

    # Both S1 and S2 own h_shared's logical key (2 snapshot owners).
    _insert_blocks(cache, key_s1, None, 16, [0, 0], [[h_shared], [g1]], 16)
    _insert_blocks(cache, key_s2, None, 16, [0, 0], [[h_shared], [g2]], 16)
    assert h_shared.block_hash is not None
    owners = host_pool.logical_blocks[h_shared.block_hash].owners
    assert isinstance(owners, set) and len(owners) == 2
    assert host_pool.hold_counts[h_shared.block_id] == 1
    drain = _drain_free_queue(host_pool)

    # Both owners must be evicted to release the one hold.
    (got,) = host_pool.get_new_blocks(1)
    assert got is h_shared
    assert not cache.nodes
    assert gpu_pool.free_block_queue.num_free_blocks == 3

    host_pool.free_blocks([*drain, got])
    assert host_pool.reset_prefix_cache()
    assert gpu_pool.reset_prefix_cache()


def test_eviction_skips_partial_and_full_keys_sharing_one_holder():
    init_none_hash(sha256)
    req = make_request("two-holds", list(range(32)), 16, sha256)
    cache, host, _ = _make_dual_pool_cache(host_blocks=3, host_block_size=32)
    (shared,) = host.get_new_blocks(1)
    host.cache_full_blocks(req, [shared], 0, 1, 32, 0)
    partial = host.cache_partial_block(req, shared, 16, 0, 32)
    assert partial is not None
    host.free_blocks([shared])
    a, b = req.block_hashes
    first = SnapshotNode(None, 16, [0, 0], [[host.logical_block(partial)], []])
    cache.insert(a, first, 32, block_hashes=[a])
    _insert_blocks(cache, b, a, 32, [0, 0], [[shared], []], 32)
    x = _make_key("independent")
    other = _alloc_cached_block(host, x, 0, 16)
    _insert_blocks(cache, x, None, 16, [0, 0], [[other], []], 16)

    # Only the independent snapshot can free a block in one eviction.
    assert list(cache.preview_evictions(1, pool=host)) == [other]
    assert list(cache.preview_evictions(3, pool=host)) == [other, shared]
    assert host.get_new_blocks(1) == [other]
    assert set(cache.nodes) == {a, b}


def test_preview_matches_pool_aware_eviction_without_mutating_state():
    """Lazy offload preview follows pool-aware victim order for both pools and
    leaves live nodes, queues, recency, and hold counts untouched."""
    cache, host_pool, gpu_pool = _make_dual_pool_cache(host_blocks=4, gpu_blocks=4)
    key_a = _make_key("a")
    key_x = _make_key("x")
    key_b = _make_key("b")

    h1 = _alloc_cached_block(host_pool, key_a, 0, 16)
    g1 = _alloc_cached_block(gpu_pool, key_a, 1, 16)
    h3 = _alloc_cached_block(host_pool, key_x, 0, 16)
    g3 = _alloc_cached_block(gpu_pool, key_x, 1, 16)
    h2 = _alloc_cached_block(host_pool, key_b, 0, 32)
    g2 = _alloc_cached_block(gpu_pool, key_b, 1, 32)

    _insert_blocks(cache, key_a, None, 16, [0, 0], [[h1], [g1]], 16)
    _insert_blocks(cache, key_x, None, 16, [0, 0], [[h3], [g3]], 16)
    _insert_blocks(cache, key_b, key_a, 32, [0, 1], [[h2], [g2]], 32)

    lru_before = list(cache.lru)
    held_host_before = host_pool.hold_counts.copy()
    held_gpu_before = gpu_pool.hold_counts.copy()

    host_preview = host_pool.get_offload_candidates(3)
    assert [b.block_id for b in host_preview] == [h3.block_id, h2.block_id, h1.block_id]

    gpu_preview = gpu_pool.get_offload_candidates(3)
    assert [b.block_id for b in gpu_preview] == [g1.block_id, g3.block_id, g2.block_id]

    assert list(cache.lru) == lru_before
    assert host_pool.hold_counts == held_host_before
    assert gpu_pool.hold_counts == held_gpu_before
    assert set(cache.nodes[key_a].children) == {key_b}
    assert host_pool.free_block_queue.num_free_blocks == 0
    assert gpu_pool.free_block_queue.num_free_blocks == 0

    (ev1,) = host_pool.get_new_blocks(1)
    assert ev1 is h3
    (ev2,) = host_pool.get_new_blocks(1)
    assert ev2 is h2
    (ev3,) = host_pool.get_new_blocks(1)
    assert ev3 is h1

    host_pool.free_blocks([ev1, ev2, ev3])
    assert host_pool.reset_prefix_cache()
    assert gpu_pool.reset_prefix_cache()


def test_preview_is_bounded_and_handles_multi_child_parent():
    """Preview handles shared parents cleanly and stops within `limit`."""
    cache, host_pool, gpu_pool = _make_dual_pool_cache(host_blocks=6, gpu_blocks=6)
    key_p = _make_key("p")
    key_c1 = _make_key("c1")
    key_c2 = _make_key("c2")

    hp = _alloc_cached_block(host_pool, key_p, 0, 16)
    gp = _alloc_cached_block(gpu_pool, key_p, 1, 16)
    hc1 = _alloc_cached_block(host_pool, key_c1, 0, 32)
    gc1 = _alloc_cached_block(gpu_pool, key_c1, 1, 32)
    hc2 = _alloc_cached_block(host_pool, key_c2, 0, 32)
    gc2 = _alloc_cached_block(gpu_pool, key_c2, 1, 32)

    _insert_blocks(cache, key_p, None, 16, [0, 0], [[hp], [gp]], 16)
    _insert_blocks(cache, key_c1, key_p, 32, [0, 1], [[hc1], [gc1]], 32)
    _insert_blocks(cache, key_c2, key_p, 32, [0, 1], [[hc2], [gc2]], 32)

    assert len(list(cache.preview_evictions(2, pool=host_pool))) <= 2

    host_drain = _drain_free_queue(host_pool)
    candidates = host_pool.get_offload_candidates(3)
    assert [b.block_id for b in candidates] == [hc1.block_id, hc2.block_id, hp.block_id]
    assert cache.nodes[key_p].children == {key_c1, key_c2}
    assert host_pool.is_held(hp)

    host_pool.free_blocks(host_drain)
    cache.clear()
    assert host_pool.reset_prefix_cache()
    assert gpu_pool.reset_prefix_cache()


def test_finish_request_walks_past_intermediate_chunks_and_preserves_branches():
    """Chunked prefill and decode snapshots between turns must not stop
    finish_request from deprioritizing the turn 2 prompts back or non-branch
    intermediates behind the last two completed turns."""
    cache, hp, gp = _make_dual_pool_cache(host_blocks=16, gpu_blocks=16)

    # Turn 1: p1(16) -> decode1(32)
    # Turn 2: chunk2(48) -> p2(64)
    # Turn 3: chunk3(80) -> p3(96)
    k_p1, k_d1, k_c2, k_p2, k_c3, k_p3 = (
        _make_key(n) for n in ("p1", "d1", "c2", "p2", "c3", "p3")
    )
    chain_spec = [
        (k_p1, None, 16, 16),
        (k_d1, k_p1, 32, 16),  # decode snapshot (num_tokens > num_prompt_tokens)
        (k_c2, k_d1, 48, 64),  # intermediate prefill chunk of turn 2
        (k_p2, k_c2, 64, 64),
        (k_c3, k_p2, 80, 96),  # intermediate prefill chunk of turn 3
        (k_p3, k_c3, 96, 96),
    ]
    for idx, (key, parent, tok, prompt_tok) in enumerate(chain_spec):
        h = _alloc_cached_block(hp, key, 0, tok)
        g = _alloc_cached_block(gp, key, 1, tok)
        _insert_blocks(cache, key, parent, tok, [0, idx], [[h], [g]], prompt_tok)

    cache.finish_request(k_p1)
    cache.finish_request(k_p2)
    # Only 2 turns completed so far: p1, c2, p2 remain in LRU.
    assert k_p1 in cache.lru and k_c2 in cache.lru and k_p2 in cache.lru
    assert k_d1 in cache._evict_first

    # Turn 3 completes: walk crosses c3, p2 (1), c2, d1, p1 (2).
    # p1 and non-branch intermediate c2 move to _evict_first; p2, c3, p3 stay in LRU.
    cache.finish_request(k_p3)
    assert k_p1 in cache._evict_first
    assert k_c2 in cache._evict_first
    assert k_p2 in cache.lru and k_c3 in cache.lru and k_p3 in cache.lru

    # Branch protection: if a completed prompt has >2 children, keep it in LRU.
    k_b1, k_b2 = _make_key("b1"), _make_key("b2")
    for bk in (k_b1, k_b2):
        hb = _alloc_cached_block(hp, bk, 0, 80)
        gb = _alloc_cached_block(gp, bk, 1, 80)
        _insert_blocks(cache, bk, k_p2, 80, [0, 4], [[hb], [gb]], 80)
    k_p4 = _make_key("p4")
    h4 = _alloc_cached_block(hp, k_p4, 0, 112)
    g4 = _alloc_cached_block(gp, k_p4, 1, 112)
    _insert_blocks(cache, k_p4, k_p3, 112, [0, 6], [[h4], [g4]], 112)
    cache.finish_request(k_p4)
    # p2 now has 3 children (c3, b1, b2), so it stays protected in LRU.
    assert k_p2 in cache.lru

    cache.clear()
    assert hp.reset_prefix_cache()
    assert gp.reset_prefix_cache()


def test_radix_index_matches_backward_scan():
    """Routing forks count toward shared prefixes but never produce hits."""
    import hashlib
    import random

    rng = random.Random(73790)
    cache, hp, gp = _make_dual_pool_cache(host_blocks=256, gpu_blocks=256)
    block_size = 16

    def make_chain(seed_tokens: list[int]) -> list[BlockHash]:
        hashes: list[BlockHash] = []
        acc = b"\x00" * 32
        for tok in seed_tokens:
            acc = hashlib.sha256(acc + tok.to_bytes(4, "big")).digest()
            hashes.append(BlockHash(acc))
        return hashes

    def ref_backward(hashes: list[BlockHash], max_len: int, align: int):
        if not cache.nodes:
            return None
        cap = min(max_len, cache.max_tokens)
        end = (cap // align) * align // block_size
        step = align // block_size
        for pos in range(end, 0, -step):
            if (k := hashes[pos - 1]) in cache.nodes:
                return k
        return None

    shared_prefix = list(range(1, 21))
    chain_a = make_chain(shared_prefix + list(range(100, 120)))
    chain_b = make_chain(shared_prefix + list(range(200, 220)))

    ha = _alloc_cached_block(hp, chain_a[-1], 0, 640)
    ga = _alloc_cached_block(gp, chain_a[-1], 1, 640)
    _insert_blocks(
        cache, chain_a[-1], None, 640, [0, 39], [[ha], [ga]], 640, block_hashes=chain_a
    )
    hb = _alloc_cached_block(hp, chain_b[-1], 0, 640)
    gb = _alloc_cached_block(gp, chain_b[-1], 1, 640)
    _insert_blocks(
        cache, chain_b[-1], None, 640, [0, 39], [[hb], [gb]], 640, block_hashes=chain_b
    )

    split_key = chain_a[19]
    assert split_key not in cache.nodes
    assert cache.nodes[chain_a[-1]].parent == split_key
    assert cache.nodes[chain_b[-1]].parent == split_key
    assert hp.is_held(ha) and hp.is_held(hb)

    hit, matched = cache.find_snapshot_and_prefix(chain_a, 320, 640, 16)
    assert hit is None and matched == 640
    hit2, matched2 = cache.find_snapshot_and_prefix(
        make_chain(shared_prefix + [999] * 20), 320, 640, 16
    )
    assert hit2 is None and matched2 == 320

    # A short query can end inside a compressed edge without a resumable hit.
    assert cache.find_snapshot_and_prefix(chain_a[:4], 64, 64, 16) == (None, 64)

    cache._evict(chain_b[-1])
    assert cache.nodes[chain_a[-1]].parent is None
    assert cache.find_snapshot(chain_a, 640, 16) == chain_a[-1]

    live_chains: list[list[BlockHash]] = [chain_a]
    for step_i in range(60):
        base = list(range(1, rng.randint(2, 12)))
        tail = [rng.randint(1, 4) for _ in range(rng.randint(1, 30))]
        ch = make_chain(base + tail)
        live_chains.append(ch)
        pos_blocks = rng.randint(1, len(ch))
        key = ch[pos_blocks - 1]
        if key not in cache.nodes:
            parent = cache.find_snapshot(ch, (pos_blocks - 1) * block_size, block_size)
            h_blk = _alloc_cached_block(hp, key, 0, pos_blocks * block_size)
            g_blk = _alloc_cached_block(gp, key, 1, pos_blocks * block_size)
            _insert_blocks(
                cache,
                key,
                parent,
                pos_blocks * block_size,
                [0, pos_blocks - 1],
                [[h_blk], [g_blk]],
                pos_blocks * block_size,
                block_hashes=ch,
            )
        if step_i % 5 == 0 and len(cache.nodes) > 4:
            victim = rng.choice(list(cache.nodes))
            cache._evict(victim)
        for align in (16, 32, 64):
            q = rng.choice(live_chains)
            max_len = rng.randint(0, len(q) * block_size)
            assert cache.find_snapshot(q, max_len, align) == ref_backward(
                q, max_len, align
            )

    cache.clear()
    assert not cache.nodes and not cache._root_edges and not cache._forks
    assert hp.reset_prefix_cache()
    assert gp.reset_prefix_cache()


def test_radix_index_inherits_across_late_prefix_and_fork_eviction():
    """Insert a shorter snapshot inside an edge, then promote and evict a fork."""
    cache, hp, gp = _make_dual_pool_cache()
    a, b, c, d = (_make_key(x) for x in "abcd")
    lengths = [(a, 16), (b, 32), (c, 48), (d, 48)]
    host = {k: _alloc_cached_block(hp, k, 0, n) for k, n in lengths}
    gpu = {k: _alloc_cached_block(gp, k, 1, n) for k, n in lengths}

    def insert(path: list[BlockHash]):
        key = path[-1]
        end = len(path) * 16
        parent = cache.find_snapshot(path, end - 16, 16)
        start = cache.nodes[parent].num_tokens // 16 if parent is not None else 0
        _insert_blocks(
            cache,
            key,
            parent,
            end,
            [0, len(path) - 1],
            [[host[k] for k in path[start:]], [gpu[key]]],
            end,
            block_hashes=path,
        )

    def check_blocks():
        for key in (c, d):
            out: list[list[KVCacheBlock]] = [[], []]
            assert cache.get_snapshot_blocks(cache.nodes[key], out, hp.null_block) == 48
            assert out[0] == [host[a], host[b], host[key]]
            assert out[1] == [hp.null_block, hp.null_block, gpu[key]]

    insert([a, b, c])
    insert([a])
    insert([a, b, d])
    assert cache.nodes[a].children == {c, d}
    assert cache.find_snapshot([a, b], 32, 16) == a
    check_blocks()

    insert([a, b])
    # The shared prefix can extend past the last aligned snapshot.
    assert cache.find_snapshot_and_prefix([a, b, c], 48, 48, 32) == (b, 48)
    assert set(cache.nodes[a].children) == {b}
    assert cache.nodes[b].children == {c, d}
    assert [b.key for b in cache.nodes[c].blocks[0]] == [host[c].block_hash]
    assert [b.key for b in cache.nodes[d].blocks[0]] == [host[d].block_hash]
    assert hp.logical_blocks[host[b].block_hash].owners == b
    check_blocks()

    cache._evict(b)
    assert hp.logical_blocks[host[b].block_hash].owners == b
    assert not gp.is_key_held(gpu[b].block_hash)
    assert [b.key for b in cache.nodes[c].blocks[0]] == [host[c].block_hash]
    assert [b.key for b in cache.nodes[d].blocks[0]] == [host[d].block_hash]
    assert cache.nodes[a].children == {c, d}
    assert cache.find_snapshot([a, b], 32, 16) == a
    check_blocks()
    insert([a, b])
    assert cache.find_snapshot([a, b], 32, 16) == b
    check_blocks()
    cache._evict(b)
    cache._evict(a)
    check_blocks()
    hp.evict_blocks({host[b].block_id})
    assert not cache.nodes
    assert hp.reset_prefix_cache()
    assert gp.reset_prefix_cache()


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


def test_radix_index_walks_deep_forks_iteratively():
    """A long chain of divergences can be traversed without recursion."""
    cache, hp, gp = _make_dual_pool_cache()
    depth = 1500
    hashes = [_make_key(str(i)) for i in range(depth)]

    def insert(path: list[BlockHash]):
        end = len(path) * 16
        parent = hashes[0] if len(path) > 1 else None
        _insert_blocks(
            cache, path[-1], parent, end, [0, 0], [[], []], end, block_hashes=path
        )

    insert(hashes[:1])
    insert(hashes)
    for i in range(depth - 1, 1, -1):
        insert(hashes[:i] + [_make_key(f"branch-{i}")])
    assert len(cache.nodes[hashes[0]].children) == depth - 1
    assert cache.snapshot_parent(cache.nodes[hashes[-1]]) is cache.nodes[hashes[0]]
    cache._evict(hashes[0])
    assert cache.snapshot_parent(cache.nodes[hashes[-1]]) is None
    cache.clear()
    assert hp.reset_prefix_cache()
    assert gp.reset_prefix_cache()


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


class _Store:
    """A remote service that can lose keys between probe and read."""

    def __init__(self, *keys: BlockHashWithGroupId, fail: bool = False):
        self.keys = set(keys)
        self.fail = fail
        self.queries = []
        self.loads = {}

    def lookup(self, keys):
        self.queries.append(set(keys))
        result = Future()
        result.set_result(self.keys.intersection(keys))
        return result

    def get(self, destinations):
        assert self.keys.issuperset(destinations)
        self.loads.update(destinations)
        result = Future()
        result.set_result(not self.fail)
        return result

    def put(self, sources):
        raise AssertionError("Lookup must never write back to a store")


def _tiered_request(groups=("full", "mamba"), *, size=16, count=32):
    init_none_hash(sha256)
    manager = make_kv_cache_manager(
        _make_hybrid_kv_cache_config(size, count, list(groups)),
        max_model_len=512,
        hash_block_size=16,
        enable_snapshot_cache=True,
    )
    req = make_request("lookup", list(range(129)), 16, sha256)

    def key(gid, end):
        return make_block_hash_with_group_id(req.block_hashes[end // 16 - 1], gid)

    return manager, req, key


def _seed_local(manager, req, full_end, checkpoint):
    pool = manager.block_pool
    full = pool.get_new_blocks(full_end // 16)
    pool.cache_full_blocks(req, full, 0, len(full), 16, 0, materialized=True)
    state = pool.get_new_blocks(1)
    i = checkpoint // 16 - 1
    pool.cache_full_blocks(
        req, [pool.null_block] * i + state, i, i + 1, 16, 1, materialized=True
    )
    manager.cache_snapshots(req, checkpoint - 16, checkpoint)
    pool.free_blocks(full + state)
    return full


@pytest.mark.parametrize("parallel", [False, True])
def test_tiered_store_hole_inside_local_hit(parallel):
    manager, req, key = _tiered_request()
    full = _seed_local(manager, req, 64, 64)
    assert manager.get_computed_blocks(req)[1] == 64
    suffix = {key(0, p) for p in range(80, 129, 16)}
    cpu = _Store(key(0, 16), *suffix)
    remote = _Store(*suffix, key(1, 128))
    manager.snapshot_store_planner = SnapshotStorePlanner(
        manager.coordinator, [cpu, remote], parallel=parallel
    )
    blocks, hit, _ = manager.get_computed_blocks(req)
    assert hit == 128
    assert (key(0, 16) in cpu.queries[0]) == parallel
    assert (key(0, 80) in remote.queries[0]) == parallel
    assert cpu.loads.keys() == suffix
    assert remote.loads == {key(1, 128): blocks.blocks[1][-1].block_id}
    assert blocks.blocks[0][:4] == full
    for i in range(4, 8):
        assert cpu.loads[key(0, 16 * (i + 1))] == blocks.blocks[0][i].block_id
    assert all(b.is_null for b in blocks.blocks[1][:-1])
    manager.snapshot_store_planner = None
    assert manager.get_computed_blocks(req)[1] == hit
    assert manager.allocate_slots(req, 1, hit, blocks) is not None
    manager.free(req)


def test_tiered_only_load_missing_checkpoint():
    manager, req, key = _tiered_request()
    full = _seed_local(manager, req, 128, 64)
    assert manager.get_computed_blocks(req)[1] == 64
    store = _Store(key(1, 128))
    manager.snapshot_store_planner = SnapshotStorePlanner(manager.coordinator, [store])
    blocks, hit, _ = manager.get_computed_blocks(req)
    assert hit == 128
    assert store.queries == [{key(1, p) for p in range(80, 129, 16)}]
    assert blocks.blocks[0] == full
    assert store.loads == {key(1, 128): blocks.blocks[1][-1].block_id}
    manager.block_pool.evict_blocks(set(store.loads.values()))
    store.keys.clear()
    assert manager.get_computed_blocks(req)[1] == 64


def test_tiered_window_and_sparse_state_intersect_at_same_boundary():
    manager, req, key = _tiered_request(("full", "sliding_window", "mamba"))
    full = {key(0, p) for p in range(16, 129, 16)}
    window = {key(1, 80), key(1, 96), key(1, 128)}
    store = _Store(*full, *window, key(2, 96), key(2, 128))
    manager.snapshot_store_planner = SnapshotStorePlanner(manager.coordinator, [store])
    blocks, hit, _ = manager.get_computed_blocks(req)
    assert hit == 96
    assert store.loads.keys() == {key(0, p) for p in range(16, 97, 16)} | {
        key(1, 80),
        key(1, 96),
        key(2, 96),
    }
    assert [b.is_null for b in blocks.blocks[1]] == [True] * 4 + [False] * 2


def test_tiered_full_attention_gap_blocks_later_checkpoints():
    manager, req, key = _tiered_request()
    store = _Store(
        *(key(0, p) for p in range(16, 129, 16) if p != 80), key(1, 32), key(1, 128)
    )
    manager.snapshot_store_planner = SnapshotStorePlanner(manager.coordinator, [store])
    _, hit, _ = manager.get_computed_blocks(req)
    assert hit == 32
    assert store.loads.keys() == {key(0, 16), key(0, 32), key(1, 32)}


@pytest.mark.parametrize("count", [8, 32])
def test_tiered_failed_get_restarts_only_the_affected_request(count):
    manager, req, key = _tiered_request(count=count)
    _seed_local(manager, req, 64, 64)
    pool = manager.block_pool
    before = pool.get_num_free_blocks()
    kv = _Store(*(key(0, p) for p in range(80, 129, 16)))
    stale = _Store(key(1, 128), fail=True)
    manager.snapshot_store_planner = SnapshotStorePlanner(
        manager.coordinator, [kv, stale]
    )
    # No space to start the import preserves the local hit. A failed get
    # invalidates the entire attempt, including the otherwise valid prefix.
    expected = 0 if count == 32 else 64
    assert manager.get_computed_blocks(req)[1] == expected
    assert bool(stale.loads) == (count == 32)
    assert pool.get_num_free_blocks() == before
    for k in kv.keys | stale.keys:
        assert pool.cached_block_hash_to_block.get_one_block(k) is None
    assert manager.get_computed_blocks(req)[1] == expected
    manager.snapshot_store_planner = None
    probe = make_request("probe", list(range(129)), 16, sha256)
    assert manager.get_computed_blocks(probe)[1] == 64


def test_tiered_partial_state():
    manager, req, key = _tiered_request(size=32)
    store = _Store(key(0, 32), key(0, 64), key(0, 80), key(1, 80))
    manager.snapshot_store_planner = SnapshotStorePlanner(manager.coordinator, [store])
    blocks, hit, _ = manager.get_computed_blocks(req)
    assert hit == 80
    assert store.loads.keys() == store.keys
    assert not manager.coordinator.has_unmaterialized_hit(blocks.blocks, hit)


def test_tiered_skip_external_reads():
    manager, _, key = _tiered_request()
    req = make_request("skip", list(range(129)), 16, sha256, prompt_logprobs=1)
    store = _Store(key(0, 16), key(1, 16))
    manager.snapshot_store_planner = SnapshotStorePlanner(manager.coordinator, [store])
    assert manager.get_computed_blocks(req)[1] == 0
    assert not store.queries


@pytest.mark.parametrize("local", [True, False])
def test_tiered_full_block_covers_partial_attention_hit(local):
    manager, req, key = _tiered_request(size=32)
    pool = manager.block_pool
    if local:
        pages = pool.get_new_blocks(3)
        pool.cache_full_blocks(req, pages, 0, 3, 32, 0, materialized=True)
        pool.free_blocks(pages)
    store = _Store(key(0, 32), key(0, 64), key(0, 96), key(1, 80))
    manager.snapshot_store_planner = SnapshotStorePlanner(manager.coordinator, [store])
    blocks, hit, _ = manager.get_computed_blocks(req)
    assert hit == 80
    if local:
        assert blocks.blocks[0] == pages
        assert store.loads.keys() == {key(1, 80)}
        assert key(0, 80) not in store.queries[0]
    else:
        assert store.loads.keys() == store.keys


def test_tiered_same_block_id_in_host_and_device_pools():
    init_none_hash(sha256)
    config = make_hisparse_kv_cache_config(32, 16)
    mamba = _make_hybrid_kv_cache_config(16, 32, ["mamba"])
    config.kv_cache_groups.insert(0, mamba.kv_cache_groups[0])
    manager = make_kv_cache_manager(config, max_model_len=128, hash_block_size=16)
    req = make_request("pools", list(range(33)), 16, sha256)
    cache = manager.coordinator.snapshot_cache
    assert cache is not None
    keys = [
        make_block_hash_with_group_id(h, gid)
        for gid in cache.block_sizes
        for h in req.block_hashes
    ]
    store = _Store(*keys)
    manager.snapshot_store_planner = SnapshotStorePlanner(manager.coordinator, [store])
    blocks, hit, _ = manager.get_computed_blocks(req)
    assert hit == 32
    state = blocks.blocks[0][-1]
    host = blocks.blocks[1][0]
    assert state.pool is not host.pool and state.block_id == host.block_id
    assert all(
        b.pool is cache.block_pools[gid]._weak_self
        for gid in cache.block_sizes
        for b in blocks.blocks[gid]
        if not b.is_null
    )
    assert manager.reset_prefix_cache()


def test_tiered_draft_window_can_be_refilled_by_remaining_prompt():
    manager, req, key = _tiered_request(("full", "dflash", "mamba"))
    store = _Store(*(key(0, p) for p in range(16, 129, 16)), key(2, 64), key(2, 128))
    manager.snapshot_store_planner = SnapshotStorePlanner(manager.coordinator, [store])
    assert manager.get_computed_blocks(req)[1] == 64
    store.keys.update(key(1, p) for p in (96, 112, 128))
    assert manager.get_computed_blocks(req)[1] == 128


def test_tiered_final_block_still_leaves_last_token_for_sampling():
    manager, _, _ = _tiered_request(size=32)
    req = make_request("sample", list(range(96)), 16, sha256)
    store = _Store(
        *(make_block_hash_with_group_id(req.block_hashes[i], 0) for i in (1, 3, 5)),
        make_block_hash_with_group_id(req.block_hashes[4], 1),
    )
    manager.snapshot_store_planner = SnapshotStorePlanner(manager.coordinator, [store])
    blocks, hit, _ = manager.get_computed_blocks(req)
    assert hit == 80
    assert blocks.blocks[0][-1].block_hash_num_tokens == 96
    assert blocks.blocks[1][-1].block_hash_num_tokens == 80


def test_tiered_reuses_surviving_local_blocks_without_transfers():
    manager, req, _ = _tiered_request()
    _seed_local(manager, req, 64, 64)
    cache = manager.coordinator.snapshot_cache
    assert cache is not None
    cache._evict(req.block_hashes[3])
    assert manager.get_computed_blocks(req)[1] == 0
    store = _Store()
    manager.snapshot_store_planner = SnapshotStorePlanner(manager.coordinator, [store])
    assert manager.get_computed_blocks(req)[1] == 64
    assert not store.loads
