# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for RadixKVCacheManager, RadixCheckpointIndex, and opt-out fallback."""

from dataclasses import replace
from math import lcm

import pytest
import torch

from tests.v1.core.test_prefix_caching import (
    _dflash_layer,
    _make_hybrid_kv_cache_config,
    _swa_layer,
    make_kv_cache_manager,
    make_request,
)
from tests.v1.core.utils import new_kv_cache_group
from vllm.config.cache import CacheConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_utils import (
    FreeKVCacheBlockQueue,
    KVCacheBlock,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.radix_checkpoint_index import (
    RadixCheckpointIndex,
    TailFirstLRUPolicy,
)
from vllm.v1.core.radix_kv_cache_coordinator import (
    RadixHybridKVCacheCoordinator,
    get_radix_kv_cache_coordinator,
)
from vllm.v1.core.radix_kv_cache_manager import RadixKVCacheManager
from vllm.v1.core.radix_single_type_kv_cache_manager import (
    RadixChunkedLocalAttentionManager,
    RadixCrossAttentionManager,
    RadixDFlashSlidingWindowManager,
    RadixFullAttentionManager,
    RadixMambaManager,
    RadixSlidingWindowManager,
    RadixSparseSlidingWindowManager,
    resolve_radix_manager_cls,
    supports_radix_managers,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    CrossAttentionManager,
    DFlashSlidingWindowManager,
    FullAttentionManager,
    HiSparseHostManager,
    MambaManager,
    RSWAManager,
    SinkFullAttentionManager,
    SlidingWindowManager,
    SparseSlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def _init_hash():
    init_none_hash(sha256)


def make_radix_kv_cache_manager(
    kv_cache_config: KVCacheConfig, **kwargs
) -> RadixKVCacheManager:
    """Build a RadixKVCacheManager mirroring `make_kv_cache_manager` defaults."""
    kwargs.setdefault(
        "scheduler_block_size",
        lcm(*(g.block_size for g in kv_cache_config.kv_cache_groups)),
    )
    if "retention_interval" in kwargs:
        kv_cache_config = replace(
            kv_cache_config,
            prefix_cache_retention_interval=kwargs.pop("retention_interval"),
        )
    return RadixKVCacheManager(kv_cache_config, **kwargs)


def _index(mgr) -> RadixCheckpointIndex:
    coord = mgr.coordinator
    assert isinstance(coord, RadixHybridKVCacheCoordinator)
    idx = coord._checkpoint_index
    assert idx is not None
    return idx


def _assert_queue_zones(queue: FreeKVCacheBlockQueue) -> None:
    blocks = queue.get_all_free_blocks()
    assert len(blocks) == queue.num_free_blocks
    if queue._cached_head is None:
        assert queue.num_before_cached == len(blocks)
        assert all(not b._in_cached_zone for b in blocks)
    else:
        split = blocks.index(queue._cached_head)
        assert queue.num_before_cached == split
        assert all(not b._in_cached_zone for b in blocks[:split])
        assert all(b._in_cached_zone for b in blocks[split:])


def _run_finished(
    manager,
    request,
    chunk_ends: list[int] | None = None,
    decode_steps: int = 0,
) -> int:
    blocks, hit, junction = manager.get_computed_blocks(request)
    request.shared_prefix_boundary = junction
    if chunk_ends is None:
        chunk_ends = [request.num_prompt_tokens]
    first = True
    for end in chunk_ends:
        if end <= hit:
            continue
        new_toks = end - max(request.num_computed_tokens, hit if first else 0)
        if first:
            out = manager.allocate_slots(request, new_toks, hit, blocks)
            first = False
        else:
            out = manager.allocate_slots(request, end - request.num_computed_tokens)
        assert out is not None
        request.num_computed_tokens = end
        _, cow = manager.take_kv_cache_block_copies()
        if cow:
            manager.block_pool.free_blocks(cow)
        manager.new_step_starts()
    for s in range(decode_steps):
        request.append_output_token_ids(5000 + s)
        out = manager.allocate_slots(request, 1)
        assert out is not None
        request.num_computed_tokens += 1
        manager.new_step_starts()
    request.status = RequestStatus.FINISHED_STOPPED
    manager.free(request)
    return hit


def test_radix_manager_apis_and_exact_class_opt_out():
    assert resolve_radix_manager_cls(FullAttentionManager) is RadixFullAttentionManager
    assert resolve_radix_manager_cls(SlidingWindowManager) is RadixSlidingWindowManager
    assert (
        resolve_radix_manager_cls(SparseSlidingWindowManager)
        is RadixSparseSlidingWindowManager
    )
    assert (
        resolve_radix_manager_cls(DFlashSlidingWindowManager)
        is RadixDFlashSlidingWindowManager
    )
    assert (
        resolve_radix_manager_cls(ChunkedLocalAttentionManager)
        is RadixChunkedLocalAttentionManager
    )
    assert resolve_radix_manager_cls(MambaManager) is RadixMambaManager
    assert (
        resolve_radix_manager_cls(CrossAttentionManager) is RadixCrossAttentionManager
    )

    assert resolve_radix_manager_cls(RSWAManager) is None
    assert resolve_radix_manager_cls(SinkFullAttentionManager) is None
    assert resolve_radix_manager_cls(HiSparseHostManager) is None

    class CustomFA(FullAttentionManager):
        pass

    assert resolve_radix_manager_cls(CustomFA) is None

    fa_params = FullAttentionManager.config().params
    swa_params = SlidingWindowManager.config(sliding_window=64).params
    sparse_params = SparseSlidingWindowManager.config(sliding_window=64).params
    dflash_params = DFlashSlidingWindowManager.config(
        sliding_window=32, num_speculative_tokens=4
    ).params
    chunk_params = ChunkedLocalAttentionManager.config(attention_chunk_size=128).params
    mamba_params = MambaManager.config(enable_prefix_caching=True).params

    assert (
        RadixFullAttentionManager.get_num_required_context_tokens(fa_params, 128, 200)
        == 128
    )
    assert (
        RadixSlidingWindowManager.get_num_required_context_tokens(swa_params, 128, 200)
        == 63
    )
    assert (
        RadixSparseSlidingWindowManager.get_num_required_context_tokens(
            sparse_params, 128, 200
        )
        == 63
    )
    assert (
        RadixChunkedLocalAttentionManager.get_num_required_context_tokens(
            chunk_params, 160, 200
        )
        == 32
    )
    assert (
        RadixMambaManager.get_num_required_context_tokens(mamba_params, 128, 200) == 1
    )
    assert RadixDFlashSlidingWindowManager.depends_on_request_len
    assert RadixDFlashSlidingWindowManager.get_num_required_context_tokens(
        dflash_params, 80, 90
    ) > RadixDFlashSlidingWindowManager.get_num_required_context_tokens(
        dflash_params, 80, 120
    )
    assert RadixSlidingWindowManager.supports_sparse_retention
    assert RadixMambaManager.supports_sparse_retention
    assert not RadixFullAttentionManager.supports_sparse_retention
    assert not RadixChunkedLocalAttentionManager.supports_sparse_retention

    # Dense wide-SWA skips checkpoint index; sparse SWA enables it.
    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, 100, ["full", "sliding_window_large"])
    dense_mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=None,
    )
    assert isinstance(dense_mgr.coordinator, RadixHybridKVCacheCoordinator)
    assert dense_mgr.coordinator._checkpoint_index is None

    sparse_mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    _index(sparse_mgr)

    # Unmapped manager subclasses fall back to the legacy coordinator.
    custom_cfg = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=bs, num_kv_heads=1, head_size=1, dtype=torch.float16
                ),
            ),
            new_kv_cache_group(
                ["rswa"],
                AttentionSpec(
                    block_size=bs, num_kv_heads=1, head_size=1, dtype=torch.float16
                ),
                manager_config=RSWAManager.config(rswa_window=32),
            ),
        ],
    )
    assert not supports_radix_managers(custom_cfg)
    fallback_coord = get_radix_kv_cache_coordinator(
        kv_cache_config=custom_cfg,
        max_model_len=1024,
        max_in_flight_tokens=1024,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        scheduler_block_size=bs,
        hash_block_size=bs,
    )
    assert type(fallback_coord) is HybridKVCacheCoordinator


def test_free_queue_num_before_cached_invariants():
    blocks = [KVCacheBlock(i) for i in range(10)]
    q = FreeKVCacheBlockQueue(blocks)
    _assert_queue_zones(q)

    a = q.popleft()
    b, c = q.popleft_n(2)
    d = q.popleft_n(1)[0]
    _assert_queue_zones(q)

    q.append(a)
    q.append_n([b, c])
    _assert_queue_zones(q)

    q.insert_before_cached([d])
    _assert_queue_zones(q)

    q.remove(b)
    _assert_queue_zones(q)
    q.prepend_n([b])
    _assert_queue_zones(q)

    popped = q.popleft_n(q.num_before_cached + 1)
    assert len(popped) > 0
    _assert_queue_zones(q)
    assert q.num_before_cached == 0

    q.insert_before_cached([popped[0]])
    _assert_queue_zones(q)
    q.reset_cached_head()
    _assert_queue_zones(q)


def test_soft_pinning_protects_running_request_and_degrades_under_overload():
    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, 26, ["full", "mamba"])
    mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    idx = _index(mgr)

    r_old = make_request("old", list(range(100, 140)), bs, sha256)
    assert _run_finished(mgr, r_old, [32, 40]) == 0

    r_run = make_request("run", list(range(200, 265)), bs, sha256)
    blocks, hit, junc = mgr.get_computed_blocks(r_run)
    assert hit == 0
    r_run.shared_prefix_boundary = junc
    assert mgr.allocate_slots(r_run, 64, 0, blocks) is not None
    r_run.num_computed_tokens = 64
    mgr.new_step_starts()
    assert mgr.allocate_slots(r_run, 1) is not None
    r_run.num_computed_tokens = 65
    mgr.new_step_starts()
    idx.check_invariants()

    step = 0
    while mgr.get_num_free_blocks() > 3:
        r_run.append_output_token_ids(3000 + step)
        assert mgr.allocate_slots(r_run, 1) is not None
        r_run.num_computed_tokens += 1
        mgr.new_step_starts()
        step += 1

    r_old_probe = make_request("old2", list(range(100, 140)), bs, sha256)
    _, old_hit, _ = mgr.get_computed_blocks(r_old_probe)
    assert old_hit == 0

    r_run_probe = make_request("run2", list(range(200, 265)), bs, sha256)
    _, run_hit, _ = mgr.get_computed_blocks(r_run_probe)
    assert run_hit == 64

    pool = mgr.block_pool
    free_cnt = pool.get_num_free_blocks()
    drained = pool.get_new_blocks(free_cnt)
    idx.check_invariants()
    assert pool.get_num_free_blocks() == 0
    pool.free_blocks(drained)

    r_run.status = RequestStatus.FINISHED_STOPPED
    mgr.free(r_run)
    idx.check_invariants()
    _assert_queue_zones(pool.free_block_queue)


def test_aborted_request_dead_fa_tail_routed_to_zone1():
    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, 32, ["full", "mamba"])
    mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    pool = mgr.block_pool
    idx = _index(mgr)

    r_live = make_request("live", list(range(10, 44)), bs, sha256)
    assert _run_finished(mgr, r_live, [32, 34]) == 0

    r_abort = make_request("abort", list(range(500, 560)), bs, sha256)
    blocks, _, _ = mgr.get_computed_blocks(r_abort)
    assert mgr.allocate_slots(r_abort, 32, 0, blocks) is not None
    r_abort.num_computed_tokens = 32
    mgr.new_step_starts()
    r_abort.status = RequestStatus.FINISHED_ABORTED
    mgr.free(r_abort)
    idx.check_invariants()
    _assert_queue_zones(pool.free_block_queue)

    assert pool.get_cached_block(r_abort.block_hashes[0], [0]) is not None
    assert pool.free_block_queue.num_before_cached >= 2
    num_before = pool.free_block_queue.num_before_cached
    taken = pool.get_new_blocks(num_before)
    assert pool.get_cached_block(r_abort.block_hashes[0], [0]) is None
    assert pool.get_cached_block(r_live.block_hashes[1], [0, 1]) is not None
    pool.free_blocks(taken)
    idx.check_invariants()


def test_inner_checkpoint_eviction_preserves_overlapping_swa_blocks():
    bs = 16
    cfg = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=bs, num_kv_heads=1, head_size=1, dtype=torch.float16
                ),
            ),
            new_kv_cache_group(
                ["swa"],
                _swa_layer(
                    block_size=bs,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float16,
                    sliding_window=33,
                ),
            ),
        ],
    )
    mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    idx = _index(mgr)
    pool = mgr.block_pool

    toks_a = list(range(1, 66))
    r_a = make_request("a", toks_a, bs, sha256)
    assert _run_finished(mgr, r_a) == 0

    toks_b = toks_a[:64] + list(range(1000, 1018))
    r_b = make_request("b", toks_b, bs, sha256)
    assert _run_finished(mgr, r_b) == 64

    toks_c = toks_b[:80] + list(range(2000, 2034))
    r_c = make_request("c", toks_c, bs, sha256)
    assert _run_finished(mgr, r_c) == 80
    idx.check_invariants()

    node_a = idx._nodes_by_key[r_a.block_hashes[3]]
    assert node_a._tier == 1
    num_before = pool.free_block_queue.num_before_cached
    taken = pool.get_new_blocks(num_before + 1)
    assert not node_a.resumable
    assert pool.get_cached_block(r_a.block_hashes[2], [1]) is None
    assert pool.get_cached_block(r_a.block_hashes[3], [1]) is not None
    assert pool.get_cached_block(r_b.block_hashes[4], [1]) is not None
    idx.check_invariants()
    _assert_queue_zones(pool.free_block_queue)
    pool.free_blocks(taken)


def test_marconi_junction_splits_radix_edge_and_protects_branch_point():
    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, 64, ["full", "mamba"])
    mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    idx = _index(mgr)

    base = list(range(1, 130))
    r1 = make_request("r1", base, bs, sha256)
    assert _run_finished(mgr, r1, [128, 129]) == 0

    r2 = make_request("r2", base[:64] + list(range(1000, 1034)), bs, sha256)
    blocks2, hit2, junc2 = mgr.get_computed_blocks(r2)
    assert hit2 == 0 and junc2 == 64
    r2.shared_prefix_boundary = 64
    assert mgr.allocate_slots(r2, 64, 0, blocks2) is not None
    r2.num_computed_tokens = 64
    mgr.new_step_starts()
    assert mgr.allocate_slots(r2, 32) is not None
    r2.num_computed_tokens = 96
    mgr.new_step_starts()
    assert mgr.allocate_slots(r2, 2) is not None
    r2.num_computed_tokens = 98
    mgr.new_step_starts()
    r2.status = RequestStatus.FINISHED_STOPPED
    mgr.free(r2)

    junc_key = r1.block_hashes[3]
    junc_node = idx._nodes_by_key[junc_key]
    assert junc_node.parent is None
    assert r1.block_hashes[7] in junc_node.children
    assert r2.block_hashes[5] in junc_node.children
    assert junc_node.is_branch_point
    assert junc_node._tier == 2
    idx.check_invariants()

    r4 = make_request("r4", base[:64] + list(range(3000, 3034)), bs, sha256)
    assert _run_finished(mgr, r4, [96, 98]) == 64
    idx.check_invariants()


def test_partial_hash_hit_promotion_and_cow_move_block_hashes():
    hash_bs = 16
    full_bs = 64
    cfg = _make_hybrid_kv_cache_config(full_bs, 64, ["full", "mamba"])
    mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=hash_bs,
        retention_interval=0,
        num_hash_lookahead_tokens=1,
    )
    idx = _index(mgr)
    assert mgr.enable_partial_hash_hits

    p50 = list(range(1, 51))
    r1 = make_request("r1", p50, hash_bs, sha256, num_hash_lookahead_tokens=1)
    assert _run_finished(mgr, r1, [48, 50]) == 0
    partial_node = idx._nodes_by_key[r1.block_hashes[2]]
    assert partial_node.num_tokens == 48
    assert partial_node.partial_prefix_keys

    p82 = p50 + list(range(900, 932))
    r2 = make_request("r2", p82, hash_bs, sha256, num_hash_lookahead_tokens=1)
    hit_blocks, hit, _ = mgr.get_computed_blocks(r2)
    assert hit == 48
    assert mgr.allocate_slots(r2, 80 - hit, hit, hit_blocks) is not None
    r2.num_computed_tokens = 80
    _, cow = mgr.take_kv_cache_block_copies()
    if cow:
        mgr.block_pool.free_blocks(cow)
    mgr.new_step_starts()
    assert mgr.allocate_slots(r2, 2) is not None
    r2.num_computed_tokens = 82
    mgr.new_step_starts()
    r2.status = RequestStatus.FINISHED_STOPPED
    mgr.free(r2)

    idx.check_invariants()
    r3 = make_request("r3", p82 + [999], hash_bs, sha256, num_hash_lookahead_tokens=1)
    _, hit3, _ = mgr.get_computed_blocks(r3)
    assert hit3 == 80


def test_external_evict_blocks_invalidates_checkpoint_and_subtree():
    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, 64, ["full", "mamba"])
    mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    idx = _index(mgr)
    pool = mgr.block_pool

    t1 = list(range(1, 34))
    r1 = make_request("r1", t1, bs, sha256)
    assert _run_finished(mgr, r1, [32, 33]) == 0

    t2 = t1[:32] + list(range(500, 534))
    r2 = make_request("r2", t2, bs, sha256)
    assert _run_finished(mgr, r2, [64, 66]) == 32

    r1_mamba = pool.get_cached_block(r1.block_hashes[1], [1])
    assert r1_mamba is not None
    pool.evict_blocks({r1_mamba[0].block_id})
    idx.check_invariants()
    assert not idx._nodes_by_key[r1.block_hashes[1]].resumable
    assert r2.block_hashes[3] in idx._nodes_by_key
    _, hit2, _ = mgr.get_computed_blocks(make_request("p2", t2, bs, sha256))
    assert hit2 in (48, 64)

    r1_fa = pool.get_cached_block(r1.block_hashes[0], [0])
    assert r1_fa is not None
    pool.evict_blocks({r1_fa[0].block_id})
    idx.check_invariants()
    assert r1.block_hashes[1] not in idx._nodes_by_key
    assert r2.block_hashes[3] not in idx._nodes_by_key


def test_heterogeneous_block_sizes_inkling_layout():
    hash_bs = 4
    cfg = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["swa1024"],
                _swa_layer(
                    block_size=64,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float16,
                    sliding_window=1024,
                ),
            ),
            new_kv_cache_group(
                ["swa4"],
                SlidingWindowManager.layer_config(
                    AttentionSpec(
                        block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float16
                    ),
                    sliding_window=4,
                    same_step_hits=False,
                ),
            ),
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=64, num_kv_heads=1, head_size=1, dtype=torch.float16
                ),
            ),
        ],
    )
    mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=hash_bs,
        scheduler_block_size=64,
        retention_interval=0,
    )
    idx = _index(mgr)

    prompt = list(range(1, 130))
    r1 = make_request("i1", prompt, hash_bs, sha256)
    assert _run_finished(mgr, r1) == 0
    idx.check_invariants()

    r2 = make_request("i2", prompt, hash_bs, sha256)
    blocks, hit, _ = mgr.get_computed_blocks(r2)
    assert hit == 128
    assert len(blocks.blocks[1]) == 128 // 4
    assert sum(not b.is_null for b in blocks.blocks[1]) == 1


def test_dflash_len_dependent_checkpoint_range():
    bs = 16
    # Pure FA + DFlash has no target windows so uses lookup_cached_blocks directly.
    cfg_no_target = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=bs, num_kv_heads=1, head_size=1, dtype=torch.float16
                ),
            ),
            new_kv_cache_group(
                ["dflash"],
                _dflash_layer(
                    sliding_window=32,
                    num_speculative_tokens=4,
                    block_size=bs,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float16,
                ),
            ),
        ],
    )
    mgr_no_target = make_radix_kv_cache_manager(
        cfg_no_target,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    assert isinstance(mgr_no_target.coordinator, RadixHybridKVCacheCoordinator)
    assert mgr_no_target.coordinator._checkpoint_index is None

    toks = list(range(1, 82))
    r1 = make_request("d1", toks, bs, sha256)
    assert _run_finished(mgr_no_target, r1) == 0
    r2 = make_request("d2", toks[:80] + list(range(500, 520)), bs, sha256)
    _, hit, _ = mgr_no_target.get_computed_blocks(r2)
    assert hit == 80

    # FA + SWA + DFlash enables RadixCheckpointIndex alongside draft narrowing.
    cfg_with_swa = KVCacheConfig(
        num_blocks=96,
        kv_cache_tensors=[],
        kv_cache_groups=[
            *cfg_no_target.kv_cache_groups,
            new_kv_cache_group(
                ["swa"],
                _swa_layer(
                    block_size=bs,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float16,
                    sliding_window=32,
                ),
            ),
        ],
    )
    mgr_swa = make_radix_kv_cache_manager(
        cfg_with_swa,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    idx = _index(mgr_swa)
    r3 = make_request("d3", toks, bs, sha256)
    assert _run_finished(mgr_swa, r3) == 0
    idx.check_invariants()
    r4 = make_request("d4", toks[:80] + list(range(600, 620)), bs, sha256)
    _, hit4, _ = mgr_swa.get_computed_blocks(r4)
    assert hit4 == 80


def test_pluggable_eviction_policy_swap_and_swa_sparse_decode_end():
    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, 64, ["full", "mamba"])
    kv_cfg = replace(cfg, prefix_cache_retention_interval=0)
    coord = RadixHybridKVCacheCoordinator(
        kv_cache_config=kv_cfg,
        max_model_len=1024,
        max_in_flight_tokens=1024,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        scheduler_block_size=bs,
        hash_block_size=bs,
        eviction_policy=TailFirstLRUPolicy(),
    )
    assert coord._checkpoint_index is not None
    assert isinstance(coord._checkpoint_index._policy, TailFirstLRUPolicy)

    swa_cfg = _make_hybrid_kv_cache_config(bs, 64, ["full", "sliding_window"])
    swa_mgr = make_radix_kv_cache_manager(
        swa_cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    turn1 = make_request("t1", list(range(1, 34)), bs, sha256)
    assert _run_finished(swa_mgr, turn1, decode_steps=32) == 0

    turn2_toks = list(turn1.all_token_ids[:64]) + [999, 998]
    turn2 = make_request("t2", turn2_toks, bs, sha256)
    _, hit2, _ = swa_mgr.get_computed_blocks(turn2)
    assert hit2 == 64


def test_shared_prefix_boundary_marked_branch_point_even_without_sibling():
    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, 96, ["full", "mamba"])
    mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    idx = _index(mgr)
    pool = mgr.block_pool

    base = list(range(1, 98))
    r1 = make_request("r1", base, bs, sha256)
    assert _run_finished(mgr, r1, [96, 97]) == 0
    r1_mamba = pool.get_cached_block(r1.block_hashes[5], [1])
    assert r1_mamba is not None
    pool.evict_blocks({r1_mamba[0].block_id})

    p2 = base[:64] + list(range(1000, 1033))
    r2 = make_request("r2", p2, bs, sha256)
    assert _run_finished(mgr, r2, [64, 96, 97]) == 0
    p3 = p2[:96] + list(range(2000, 2033))
    r3 = make_request("r3", p3, bs, sha256)
    assert _run_finished(mgr, r3, [96, 128, 129]) == 96

    junc = idx._nodes_by_key[r2.block_hashes[3]]
    assert len(junc.children) == 1
    assert junc.tips_below >= 2
    assert junc.is_branch_point
    assert junc._tier == 2
    idx.check_invariants()


def test_duplicate_physical_blocks_demoted_to_zone1_on_free():
    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, 96, ["full", "sliding_window"])
    mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    idx = _index(mgr)
    pool = mgr.block_pool

    base = list(range(1, 130))
    r1 = make_request("r1", base, bs, sha256)
    assert _run_finished(mgr, r1) == 0

    p2 = base[:64] + list(range(1000, 1033))
    r2 = make_request("r2", p2, bs, sha256)
    assert _run_finished(mgr, r2, [64, 96, 97]) == 0
    idx.check_invariants()
    _assert_queue_zones(pool.free_block_queue)

    for i in range(4):
        key = make_block_hash_with_group_id(r2.block_hashes[i], 0)
        copies = pool.cached_block_hash_to_block.get_all_blocks(key)
        assert len(copies) == 2
        assert sum(b._in_cached_zone for b in copies) == 1
        assert sum(not b._in_cached_zone for b in copies) == 1


def test_radix_lookup_connector_hits_and_sparse_sibling_boundary():
    bs = 16
    # SWA window 97 caches all 6 blocks [0..5] for r1@96, letting sibling r2
    # hit at unmaterialized boundary 64 via resolve_boundary_blocks.
    cfg = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=bs, num_kv_heads=1, head_size=1, dtype=torch.float16
                ),
            ),
            new_kv_cache_group(
                ["swa"],
                _swa_layer(
                    block_size=bs,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float16,
                    sliding_window=97,
                ),
            ),
        ],
    )
    mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    idx = _index(mgr)

    base = list(range(1, 98))
    r1 = make_request("r1", base, bs, sha256)
    assert _run_finished(mgr, r1) == 0
    assert (
        idx.find_checkpoint(r1.block_hashes, 96, bs)
        is idx._nodes_by_key[r1.block_hashes[5]]
    )

    sib = make_request("sib", base[:64] + list(range(1000, 1020)), bs, sha256)
    _, hit, junc = mgr.get_computed_blocks(sib)
    assert hit == 64 and junc == 0

    # When FA extends further than SWA after eviction, per-group hits diverge.
    cached_swa = mgr.block_pool.get_cached_block(r1.block_hashes[3], [1])
    assert cached_swa is not None
    mgr.block_pool.evict_blocks({cached_swa[0].block_id})
    per_group = mgr.get_num_cached_tokens_per_group(sib)
    assert per_group == (64, 48)


def test_enable_radix_prefix_cache_opt_out_flag():
    assert CacheConfig().enable_radix_prefix_cache is True
    assert (
        CacheConfig(enable_radix_prefix_cache=False).enable_radix_prefix_cache is False
    )

    parser = FlexibleArgumentParser()
    EngineArgs.add_cli_args(parser)
    default_args = EngineArgs.from_cli_args(parser.parse_args([]))
    assert default_args.enable_radix_prefix_cache is True
    opt_out_args = EngineArgs.from_cli_args(
        parser.parse_args(["--no-enable-radix-prefix-cache"])
    )
    assert opt_out_args.enable_radix_prefix_cache is False

    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, 32, ["full", "mamba"])
    legacy_mgr = make_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    assert legacy_mgr.block_pool.on_need_eviction is None

    radix_mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    assert radix_mgr.block_pool.on_need_eviction is not None
