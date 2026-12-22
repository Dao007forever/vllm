# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for RadixKVCacheManager, RadixBlockPool, and opt-out fallback."""

import random
from dataclasses import replace
from math import lcm

import pytest
import torch

from tests.v1.core.test_prefix_caching import (
    _dflash_layer,
    _make_hybrid_kv_cache_config,
    _mamba_layer,
    _swa_layer,
    make_kv_cache_manager,
    make_request,
)
from tests.v1.core.utils import (
    create_requests,
    create_scheduler,
    new_kv_cache_group,
)
from tests.v1.kv_connector.unit.utils import MockKVConfig, MockKVConnector
from vllm.config.cache import CacheConfig
from vllm.distributed.kv_events import BlockRemoved
from vllm.engine.arg_utils import EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.utils.hashing import sha256
from vllm.utils.math_utils import round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    init_none_hash,
    make_block_hash_with_group_id,
    maybe_convert_block_hash,
)
from vllm.v1.core.prefix_cache_lookup import extend_full_context_hit
from vllm.v1.core.radix_block_pool import RadixBlockPool
from vllm.v1.core.radix_checkpoint_index import (
    PreferRecentPromptsPolicy,
    RadixCheckpointIndex,
)
from vllm.v1.core.radix_kv_cache_coordinator import (
    RadixHybridKVCacheCoordinator,
    get_radix_kv_cache_coordinator,
)
from vllm.v1.core.radix_kv_cache_manager import RadixKVCacheManager
from vllm.v1.core.radix_single_type_kv_cache_manager import (
    supports_radix_managers,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    RSWAManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.outputs import ModelRunnerOutput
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


def _pool(mgr) -> RadixBlockPool:
    pool = mgr.block_pool
    assert isinstance(pool, RadixBlockPool)
    return pool


def _index(mgr) -> RadixCheckpointIndex:
    tree = _pool(mgr)._tree
    assert tree is not None
    return tree


def _tier(idx: RadixCheckpointIndex, node) -> int:
    policy = idx._policy
    assert isinstance(policy, PreferRecentPromptsPolicy)
    return policy.tier_of(node)


def _run_prompt(manager, request, chunk_ends: list[int] | None = None) -> int:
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
    return hit


def _run_finished(
    manager,
    request,
    chunk_ends: list[int] | None = None,
    decode_steps: int = 0,
) -> int:
    hit = _run_prompt(manager, request, chunk_ends)
    for s in range(decode_steps):
        request.append_output_token_ids(5000 + s)
        out = manager.allocate_slots(request, 1)
        assert out is not None
        request.num_computed_tokens += 1
        manager.new_step_starts()
    request.status = RequestStatus.FINISHED_STOPPED
    manager.free(request)
    return hit


def test_radix_coordinator_by_layout(caplog_vllm):
    """Dense wide sliding windows need no checkpoints, sparse retention gets
    them, and a manager with no radix variant falls back, with a log, to the
    legacy coordinator."""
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
    assert not _pool(dense_mgr).checkpoints_enabled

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
    assert "no radix variant of RSWAManager" in caplog_vllm.text


def test_idle_checkpoint_blocks_are_held_and_count_as_free():
    """Idle blocks a checkpoint needs stay off the free queue, count as free,
    and are reused only after the checkpoint is evicted."""
    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, 16, ["full", "mamba"])
    mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    pool = _pool(mgr)
    idx = _index(mgr)
    r1 = make_request("r1", list(range(100, 140)), bs, sha256)
    assert _run_finished(mgr, r1, [32, 40]) == 0
    pool.check_invariants()
    assert pool._held
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1
    assert pool.free_block_queue.num_free_blocks < pool.get_num_free_blocks()
    key = r1.block_hashes[1]
    assert idx.has_checkpoint(key)

    taken = pool.get_new_blocks(pool.free_block_queue.num_free_blocks)
    assert idx.has_checkpoint(key) and pool._held
    taken += pool.get_new_blocks(1)
    assert not idx.find_checkpoint(r1.block_hashes, 32, bs)
    pool.check_invariants()
    pool.free_blocks(taken)
    pool.check_invariants()


def test_freeing_to_the_front_still_holds_checkpoint_blocks():
    """`evict_first` puts freed cached blocks at the front of the free queue,
    but a block a checkpoint needs is held off it."""
    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, 16, ["full", "mamba"])
    mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    pool = _pool(mgr)
    r1 = make_request("r1", list(range(100, 140)), bs, sha256)
    assert _run_finished(mgr, r1, [32, 40]) == 0
    held = list(pool._held.values())
    assert held
    pool.touch(held)
    pool.free_blocks(held, evict_first=True)
    assert all(b.block_id in pool._held for b in held)
    pool.check_invariants()


def test_eviction_releases_a_held_block_the_tree_no_longer_needs():
    """If the pool holds a block for a key the tree has forgotten, evicting
    still releases it, so allocation makes progress instead of spinning."""
    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, 16, ["full", "mamba"])
    mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    pool = _pool(mgr)
    idx = _index(mgr)
    r1 = make_request("r1", list(range(100, 140)), bs, sha256)
    assert _run_finished(mgr, r1, [32, 40]) == 0
    del idx._key_to_nodes[next(iter(idx._key_to_nodes))]

    while pool._held:
        num_held = len(pool._held)
        pool._evict_next()
        assert len(pool._held) < num_held
    assert pool.free_block_queue.num_free_blocks == pool.get_num_free_blocks()


def test_unresolvable_checkpoint_falls_back_to_a_shorter_one():
    """A checkpoint whose blocks cannot be found is dropped, and the lookup
    hits the next shorter checkpoint instead of nothing."""
    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, 32, ["full", "mamba"])
    mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=None,
    )
    pool = _pool(mgr)
    idx = _index(mgr)
    tokens = list(range(100, 150))
    r1 = make_request("r1", tokens, bs, sha256)
    assert _run_finished(mgr, r1, [16, 32, 48, 50]) == 0
    key = make_block_hash_with_group_id(r1.block_hashes[2], 1)
    block = pool.cached_block_hash_to_block.get_one_block(key)
    assert block is not None
    pool.cached_block_hash_to_block.pop(key, block.block_id)

    _, hit, _ = mgr.get_computed_blocks(make_request("r2", tokens, bs, sha256))
    assert hit == 32
    assert idx.find_checkpoint(r1.block_hashes, 48, bs).num_tokens == 32
    pool.check_invariants()


def _checkpoint_blocks(pool: RadixBlockPool, node) -> list:
    keys = (*node.prefix_keys, *node.partial_prefix_keys, *node.window_keys)
    get_one_block = pool.cached_block_hash_to_block.get_one_block
    return [b for k in keys if (b := get_one_block(k)) is not None]


def test_eviction_skips_victims_whose_blocks_are_in_use():
    """Evicting a checkpoint whose blocks are all in use frees nothing, so the
    tree passes over it to the policy's next choice."""
    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, 64, ["full", "mamba"])
    mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    pool = _pool(mgr)
    idx = _index(mgr)
    r1 = make_request("r1", list(range(100, 140)), bs, sha256)
    r2 = make_request("r2", list(range(500, 540)), bs, sha256)
    assert _run_finished(mgr, r1, [32, 40]) == 0
    assert _run_finished(mgr, r2, [32, 40]) == 0
    older = idx._nodes_by_key[r1.block_hashes[1]]
    newer = idx._nodes_by_key[r2.block_hashes[1]]
    assert next(iter(idx._policy.victims(idx))) is older

    in_use = _checkpoint_blocks(pool, older)
    pool.touch(in_use)
    assert idx.freeable_blocks(older) == 0
    assert idx.freeable_blocks(newer) > 0
    pool._evict_next()
    assert idx.has_checkpoint(older.key)
    assert not idx.has_checkpoint(newer.key)
    pool.check_invariants()

    # With no candidate able to free a block, the policy's first choice goes.
    changed = idx.evict_one()
    assert changed is not None
    pool._apply_key_changes(changed)
    assert not idx.has_checkpoint(older.key)
    pool.free_blocks(in_use)
    pool.check_invariants()


class _RecordingPolicy(PreferRecentPromptsPolicy):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[tuple[str, int]] = []

    def on_hit(self, tree, node) -> None:
        self.events.append(("hit", node.num_tokens))

    def on_update(self, tree, node) -> None:
        self.events.append(("update", node.num_tokens))
        super().on_update(tree, node)


def test_policy_is_told_of_hits_and_turn_tips():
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
    policy = idx._policy = _RecordingPolicy()
    base = list(range(100, 140))
    r1 = make_request("r1", base, bs, sha256)
    assert _run_finished(mgr, r1, [32, 40]) == 0
    tip = idx._nodes_by_key[r1.block_hashes[1]]
    assert tip.is_turn_tip and ("update", 32) in policy.events
    assert tip.hits == 0

    policy.events.clear()
    r2 = make_request("r2", base + list(range(900, 920)), bs, sha256)
    assert _run_finished(mgr, r2) == 32
    assert tip.hits == 1 and ("hit", 32) in policy.events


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

    pool = _pool(mgr)
    free_cnt = pool.get_num_free_blocks()
    drained = pool.get_new_blocks(free_cnt)
    idx.check_invariants()
    assert pool.get_num_free_blocks() == 0
    pool.free_blocks(drained)

    r_run.status = RequestStatus.FINISHED_STOPPED
    mgr.free(r_run)
    idx.check_invariants()
    pool.check_invariants()


def test_scheduler_preemption_refreshes_request_checkpoints():
    """The scheduler frees a preempted request before marking it PREEMPTED.
    Its checkpoints must still be refreshed as recently used, so they outlive
    older ones until the request resumes."""
    bs = 16
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        block_size=bs,
        num_blocks=12,
        max_model_len=1024,
        mamba_layer_config=_mamba_layer(
            block_size=bs,
            shapes=((1, 1),),
            dtypes=(torch.float32,),
            enable_prefix_caching=True,
        ),
        prefix_cache_retention_interval=0,
        enable_radix_prefix_cache=True,
    )
    idx = _index(scheduler.kv_cache_manager)
    a, b = create_requests(2, num_tokens=40, max_tokens=200, req_ids=["a", "b"])
    scheduler.add_request(a)
    scheduler.add_request(b)
    last_accessed = 0
    for _ in range(20):
        if (node := idx._nodes_by_key.get(b.block_hashes[1])) is not None:
            last_accessed = node.last_accessed
        output = scheduler.schedule()
        if b.num_preemptions:
            break
        ids = list(output.num_scheduled_tokens)
        scheduler.update_from_output(
            output, ModelRunnerOutput(req_ids=ids, sampled_token_ids=[[7]] * len(ids))
        )
    assert b.status == RequestStatus.PREEMPTED and last_accessed > 0
    node = idx._nodes_by_key[b.block_hashes[1]]
    assert node.pins == 0 and node.last_accessed > last_accessed


def test_finishing_a_request_does_not_refresh_the_checkpoints_it_hit():
    """A checkpoint a request hit ages from the hit, not from when the request
    finished, so older turns go before a tip that went idle meanwhile."""
    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, 64, ["full", "mamba"])
    mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    pool = _pool(mgr)
    x, y, z = (list(range(s, s + 40)) for s in (100, 300, 500))

    def hit(tokens: list[int]) -> int:
        return mgr.get_computed_blocks(make_request("probe", tokens, bs, sha256))[1]

    def finish(request) -> None:
        request.status = RequestStatus.FINISHED_STOPPED
        mgr.free(request)

    for rid, tokens in (("x0", x), ("y0", y)):
        assert _run_finished(mgr, make_request(rid, tokens, bs, sha256), [32, 40]) == 0
    x1 = make_request("x1", x + list(range(1000, 1040)), bs, sha256)
    y1 = make_request("y1", y + list(range(2000, 2040)), bs, sha256)
    assert _run_prompt(mgr, x1, [64, 80]) == 32
    assert _run_prompt(mgr, y1, [64, 80]) == 32
    finish(y1)
    assert _run_finished(mgr, make_request("z0", z, bs, sha256), [32, 40]) == 0
    finish(x1)

    taken = []
    while hit(x) or hit(y):
        assert hit(z) == 32
        taken += pool.get_new_blocks(1)
    assert hit(z) == 32
    pool.free_blocks(taken)
    pool.check_invariants()


def test_aborted_request_dead_fa_tail_is_not_held():
    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, 32, ["full", "mamba"])
    mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    pool = _pool(mgr)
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
    pool.check_invariants()

    assert pool.get_cached_block(r_abort.block_hashes[0], [0]) is not None
    taken = pool.get_new_blocks(pool.free_block_queue.num_free_blocks)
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
    pool = _pool(mgr)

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
    assert _tier(idx, node_a) == 1
    taken = pool.get_new_blocks(pool.free_block_queue.num_free_blocks + 1)
    assert not node_a.resumable
    assert pool.get_cached_block(r_a.block_hashes[2], [1]) is None
    assert pool.get_cached_block(r_a.block_hashes[3], [1]) is not None
    assert pool.get_cached_block(r_b.block_hashes[4], [1]) is not None
    idx.check_invariants()
    pool.check_invariants()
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
    assert _tier(idx, junc_node) == 2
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


def test_legacy_full_attention_promotion_still_drops_partial_key():
    """Only radix full attention keeps a promoted partial key; the legacy
    manager still removes it and emits `BlockRemoved`."""
    hash_bs = 16
    mgr = make_kv_cache_manager(
        _make_hybrid_kv_cache_config(64, 64, ["full", "mamba"]),
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=hash_bs,
        num_hash_lookahead_tokens=1,
        enable_kv_cache_events=True,
    )
    r1 = make_request(
        "r1", list(range(1, 51)), hash_bs, sha256, num_hash_lookahead_tokens=1
    )
    _run_finished(mgr, r1, [48, 50], decode_steps=20)
    partial = maybe_convert_block_hash(r1.block_hashes[2])
    removed = [e for e in mgr.take_events() if isinstance(e, BlockRemoved)]
    assert any(partial in e.block_hashes and e.group_idx == 0 for e in removed)


def test_partial_tail_checkpoint_survives_promotion_for_a_fork():
    """Decoding past a partial checkpoint's FA block gives that block the
    decoding request's full hash. The partial key stays (no removal event, the
    node keeps tracking it), so a fork that diverges inside the block still
    resumes at the checkpoint."""
    hash_bs = 16
    mgr = make_radix_kv_cache_manager(
        _make_hybrid_kv_cache_config(64, 64, ["full", "mamba"]),
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=hash_bs,
        retention_interval=0,
        num_hash_lookahead_tokens=1,
        enable_kv_cache_events=True,
    )
    idx = _index(mgr)

    def req(rid: str, tokens: list[int]):
        return make_request(rid, tokens, hash_bs, sha256, num_hash_lookahead_tokens=1)

    p50 = list(range(1, 51))
    r1 = req("r1", p50)
    _run_finished(mgr, r1, [48, 50], decode_steps=20)
    partial_node = idx._nodes_by_key[r1.block_hashes[2]]
    assert partial_node.num_tokens == 48
    assert idx._nodes_by_key[r1.block_hashes[3]].is_decode
    partial_key = make_block_hash_with_group_id(r1.block_hashes[2], 0)
    assert partial_node.partial_prefix_keys == (partial_key,)
    assert not any(isinstance(e, BlockRemoved) for e in mgr.take_events())
    idx.check_invariants()

    # Lookahead 1: the hash at 48 also covers token 49.
    fork = req("fork", p50[:49] + list(range(700, 720)))
    _, hit, _ = mgr.get_computed_blocks(fork)
    assert hit == 48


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
    pool = _pool(mgr)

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


def _inkling_manager() -> RadixKVCacheManager:
    """Full attention and a 1024-token window in 64-token blocks, plus a
    4-token window in 4-token blocks, hashed every 4 tokens."""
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
    return make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=4,
        scheduler_block_size=64,
        retention_interval=0,
    )


def test_heterogeneous_block_sizes_inkling_layout():
    hash_bs = 4
    mgr = _inkling_manager()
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


def test_decode_checkpoint_keeps_a_window_shorter_than_the_scheduler_block():
    """The 4-token window's block at a decode boundary leaves the window a few
    tokens later; the next turn must still resume at that boundary."""
    hash_bs = 4
    mgr = _inkling_manager()
    turn1 = make_request("t1", list(range(1, 130)), hash_bs, sha256)
    assert _run_finished(mgr, turn1, decode_steps=70) == 0
    assert turn1.num_computed_tokens == 199

    turn2 = make_request("t2", [*turn1.all_token_ids, 999, 998], hash_bs, sha256)
    _, hit, _ = mgr.get_computed_blocks(turn2)
    assert hit == 192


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
    assert not _pool(mgr_no_target).checkpoints_enabled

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


def test_swa_sparse_decode_end_checkpoint_is_hit():
    bs = 16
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
    pool = _pool(mgr)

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
    assert _tier(idx, junc) == 2
    idx.check_invariants()


def test_only_one_copy_of_duplicate_blocks_is_held():
    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, 96, ["full", "sliding_window"])
    mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    pool = _pool(mgr)

    base = list(range(1, 130))
    r1 = make_request("r1", base, bs, sha256)
    assert _run_finished(mgr, r1) == 0

    p2 = base[:64] + list(range(1000, 1033))
    r2 = make_request("r2", p2, bs, sha256)
    assert _run_finished(mgr, r2, [64, 96, 97]) == 0
    pool.check_invariants()

    for i in range(4):
        key = make_block_hash_with_group_id(r2.block_hashes[i], 0)
        copies = pool.cached_block_hash_to_block.get_all_blocks(key)
        assert len(copies) == 2
        assert sum(b.block_id in pool._held for b in copies) == 1


def _checkpoint_with_two_copies(mgr, tokens: list[int]):
    """Cache `tokens[:32]` twice, the second time under a checkpoint.

    Returns the checkpointing request, the first block's key, and its older
    copy and the checkpoint's own copy.
    """
    bs = 16
    pool = _pool(mgr)
    r1 = make_request("r1", tokens, bs, sha256)
    blocks, _, _ = mgr.get_computed_blocks(r1)
    assert mgr.allocate_slots(r1, 32, 0, blocks) is not None
    r1.num_computed_tokens = 32
    mgr.new_step_starts()
    r1.status = RequestStatus.FINISHED_ABORTED
    mgr.free(r1)
    key = make_block_hash_with_group_id(r1.block_hashes[0], 0)
    (older,) = pool.cached_block_hash_to_block.get_all_blocks(key)

    r2 = make_request("r2", tokens, bs, sha256)
    assert _run_finished(mgr, r2, [32, 60]) == 0
    copies = pool.cached_block_hash_to_block.get_all_blocks(key)
    (own,) = [b for b in copies if b is not older]
    return r2, key, older, own


def test_checkpoint_holds_its_own_copy_and_falls_back_to_another():
    """With two copies of a block, a checkpoint holds the one in its request's
    block table, not the older copy. If the held copy loses its key, the
    checkpoint moves to the other copy instead of dying."""
    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, 32, ["full", "mamba"])
    mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    pool = _pool(mgr)
    idx = _index(mgr)
    r2, key, older, own = _checkpoint_with_two_copies(mgr, list(range(500, 560)))
    assert pool._holder[key] is own
    assert own.block_id in pool._held and older.block_id not in pool._held
    pool.check_invariants()

    pool.evict_blocks({own.block_id})
    assert pool._holder[key] is older and older.block_id in pool._held
    assert idx.has_checkpoint(r2.block_hashes[1])
    pool.check_invariants()


def test_hit_on_another_copy_moves_the_hold_to_it():
    """A hit adopts the first-cached copy of a block, which need not be the
    held one. The hold moves to the copy in use, so draining every free
    block reuses the idle duplicate and keeps the checkpoint."""
    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, 16, ["full", "mamba"])
    mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    pool = _pool(mgr)
    tokens = list(range(500, 560))
    r2, key, older, own = _checkpoint_with_two_copies(mgr, tokens)
    assert pool._holder[key] is own

    r3 = make_request("r3", tokens[:32] + [7] * 30, bs, sha256)
    blocks, hit, _ = mgr.get_computed_blocks(r3)
    assert hit == 32 and blocks.blocks[0][0] is older
    assert mgr.allocate_slots(r3, 16, hit, blocks) is not None
    assert pool._holder[key] is older and own.block_id not in pool._held
    pool.check_invariants()

    pool.get_new_blocks(pool.get_num_free_blocks())
    assert _index(mgr).has_checkpoint(r2.block_hashes[1])


def test_partial_checkpoint_splits_existing_edge_and_top_down_lookup():
    """A partial checkpoint inserted after a deeper descendant splits that
    edge at the partial boundary so top-down lookup finds it."""
    hash_bs, full_bs = 16, 64
    mgr = make_radix_kv_cache_manager(
        _make_hybrid_kv_cache_config(full_bs, 64, ["full", "mamba"]),
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=hash_bs,
        retention_interval=0,
        num_hash_lookahead_tokens=1,
    )
    pool = _pool(mgr)
    idx = _index(mgr)
    assert mgr.enable_partial_hash_hits

    def req(rid: str, toks: list[int]):
        return make_request(rid, toks, hash_bs, sha256, num_hash_lookahead_tokens=1)

    base = list(range(1, 260))
    r_deep = req("deep", base)
    assert _run_finished(mgr, r_deep, [256, len(base)]) == 0
    deep_node = idx._nodes_by_key[r_deep.block_hashes[256 // hash_bs - 1]]
    assert deep_node.parent is None and len(deep_node.prefix_keys) == 4

    # Insert partial checkpoint at 80 (inside FA block 1) after deep@256 exists.
    r_part = req("part", base[:82])
    assert _run_finished(mgr, r_part, [80, 82]) == 0
    part_key = r_part.block_hashes[80 // hash_bs - 1]
    part_node = idx._nodes_by_key[part_key]
    assert part_node.parent is None
    assert deep_node.parent == part_key
    assert deep_node.key in part_node.children
    assert len(part_node.prefix_keys) == 1
    assert len(deep_node.prefix_keys) == 3
    pool.check_invariants()

    # Fork sharing 144 tokens (+1 lookahead) resumes at partial@80 and still
    # reports the FA shared-prefix boundary at 128.
    fork = req("fork", base[:145] + list(range(5000, 5060)))
    _, hit, junc = mgr.get_computed_blocks(fork)
    assert hit == 80 and junc == 128


def test_mid_edge_divergence_creates_branch_split_node_revives_and_cascades():
    """Two siblings diverging mid-edge create a non-resumable branch split
    node that can later be revived in-place and cascades away when empty."""
    hash_bs, full_bs = 16, 64
    mgr = make_radix_kv_cache_manager(
        _make_hybrid_kv_cache_config(full_bs, 64, ["full", "mamba"]),
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=hash_bs,
        retention_interval=0,
        num_hash_lookahead_tokens=1,
    )
    pool = _pool(mgr)
    idx = _index(mgr)

    def req(rid: str, toks: list[int]):
        return make_request(rid, toks, hash_bs, sha256, num_hash_lookahead_tokens=1)

    base = list(range(1, 260))
    r1 = req("r1", base)
    assert _run_finished(mgr, r1, [256, len(base)]) == 0
    k1 = r1.block_hashes[256 // hash_bs - 1]

    # Sibling shares 144 tokens (+1 lookahead), diverges mid-FA-block, and
    # finishes without checkpointing at 144 (suppress Marconi junction).
    r2 = req("r2", base[:145] + list(range(2000, 2050)))
    blocks2, hit2, junc2 = mgr.get_computed_blocks(r2)
    assert hit2 == 0 and junc2 == 128
    assert mgr.allocate_slots(r2, 192, 0, blocks2) is not None
    r2.num_computed_tokens = 192
    mgr.new_step_starts()
    assert mgr.allocate_slots(r2, len(r2.all_token_ids) - 192) is not None
    r2.num_computed_tokens = len(r2.all_token_ids)
    mgr.new_step_starts()
    r2.status = RequestStatus.FINISHED_STOPPED
    mgr.free(r2)
    k2 = r2.block_hashes[192 // hash_bs - 1]

    split_key = r1.block_hashes[144 // hash_bs - 1]
    split_node = idx._nodes_by_key[split_key]
    assert not split_node.resumable and split_node.is_branch_point
    assert split_node.num_tokens == 144
    assert split_node.children == {k1, k2}
    assert len(split_node.prefix_keys) == 2
    assert idx._nodes_by_key[k1].parent == split_key
    assert idx._nodes_by_key[k2].parent == split_key
    assert _tier(idx, split_node) == 0
    pool.check_invariants()

    # Lookup resolves both leaves and skips the non-resumable split node.
    assert mgr.get_computed_blocks(req("p1", base + [9]))[1] == 256
    assert mgr.get_computed_blocks(req("p2", list(r2.all_token_ids) + [9]))[1] == 192
    _, hit3, junc3 = mgr.get_computed_blocks(
        req("p3", base[:145] + list(range(4000, 4050)))
    )
    assert hit3 == 0 and junc3 == 128

    # Revive the split node in-place by checkpointing at 144.
    r_rev = req("rev", base[:146])
    assert _run_finished(mgr, r_rev, [144, 146]) == 0
    assert idx._nodes_by_key[split_key] is split_node and split_node.resumable
    assert not split_node.is_split_node
    assert (
        mgr.get_computed_blocks(req("p4", base[:145] + list(range(6000, 6050))))[1]
        == 144
    )
    pool.check_invariants()

    # Drain all blocks: leaves and the split node cascade away cleanly.
    taken = pool.get_new_blocks(pool.get_num_free_blocks())
    assert not idx._nodes_by_key and not idx._root_edges
    pool.free_blocks(taken)
    pool.check_invariants()


def test_repeated_fork_eviction_collapses_split_nodes_and_deep_cascade_is_iterative():
    """Evicting forks off a retained path collapses redundant unary split
    nodes, and cascading upward through >500 dead ancestors does not recurse."""
    hash_bs, full_bs = 16, 64
    mgr = make_radix_kv_cache_manager(
        _make_hybrid_kv_cache_config(full_bs, 96, ["full", "mamba"]),
        max_model_len=2048,
        enable_caching=True,
        hash_block_size=hash_bs,
        retention_interval=0,
        num_hash_lookahead_tokens=1,
    )
    pool = _pool(mgr)
    idx = _index(mgr)

    def req(rid: str, toks: list[int]):
        return make_request(rid, toks, hash_bs, sha256, num_hash_lookahead_tokens=1)

    base = list(range(1, 325))
    main_req = req("main", base)
    main_req.status = RequestStatus.RUNNING
    blocks_m, _, _ = mgr.get_computed_blocks(main_req)
    assert mgr.allocate_slots(main_req, 320, 0, blocks_m) is not None
    main_req.num_computed_tokens = 320
    mgr.new_step_starts()
    assert len(idx._nodes_by_key) == 1

    # Fork at successively deeper 16-token boundaries and evict each fork.
    for i in range(1, 16):
        cut = i * hash_bs + 1
        end = (cut // full_bs + 1) * full_bs
        fork = req(
            f"f{i}", base[:cut] + [100000 + i * 100 + j for j in range(end - cut + 2)]
        )
        b_f, hit_f, _ = mgr.get_computed_blocks(fork)
        assert hit_f == 0
        assert mgr.allocate_slots(fork, end, 0, b_f) is not None
        fork.num_computed_tokens = end
        mgr.new_step_starts()
        fork.status = RequestStatus.FINISHED_STOPPED
        mgr.free(fork)
        assert len(idx._nodes_by_key) == 3  # main, fork, and split node
        pool._evict_next()
        assert len(idx._nodes_by_key) == 1  # split node collapsed back into main
        pool.check_invariants()

    assert mgr.get_computed_blocks(req("probe", base + [9]))[1] == 320
    main_req.status = RequestStatus.FINISHED_STOPPED
    mgr.free(main_req)
    taken = pool.get_new_blocks(pool.get_num_free_blocks())
    assert not idx._nodes_by_key and not idx._root_edges and not idx._key_to_nodes
    pool.free_blocks(taken)
    pool.check_invariants()

    # Part 2: genuinely deep non-resumable ancestor chain (>500 levels) cascades
    # iteratively without hitting Python's recursion limit.
    bs = 16
    depth = 600
    deep_mgr = make_radix_kv_cache_manager(
        _make_hybrid_kv_cache_config(bs, depth * 2 + 16, ["full", "mamba"]),
        max_model_len=depth * bs + 64,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=None,
    )
    deep_pool = _pool(deep_mgr)
    deep_idx = _index(deep_mgr)
    deep_toks = list(range(1, depth * bs + 2))
    r_deep = make_request("deep", deep_toks, bs, sha256)
    chunks = [i * bs for i in range(1, depth + 1)] + [len(deep_toks)]
    assert _run_finished(deep_mgr, r_deep, chunks) == 0
    assert len(deep_idx._nodes_by_key) == depth

    interior_mamba_ids = set()
    for h_key in r_deep.block_hashes[: depth - 1]:
        blks = deep_pool.get_cached_block(h_key, [1])
        assert blks is not None
        interior_mamba_ids.add(blks[0].block_id)
    deep_pool.evict_blocks(interior_mamba_ids)
    assert len(deep_idx._nodes_by_key) == depth
    assert sum(n.resumable for n in deep_idx._nodes_by_key.values()) == 1
    assert (
        deep_mgr.get_computed_blocks(
            make_request("deep_probe", deep_toks + [9], bs, sha256)
        )[1]
        == depth * bs
    )
    deep_pool.check_invariants()

    leaf_mamba = deep_pool.get_cached_block(r_deep.block_hashes[depth - 1], [1])
    assert leaf_mamba is not None
    deep_pool.evict_blocks({leaf_mamba[0].block_id})
    assert (
        not deep_idx._nodes_by_key
        and not deep_idx._root_edges
        and not deep_idx._key_to_nodes
    )
    deep_pool.check_invariants()


def test_finished_decode_checkpoint_does_not_leak_request_metadata():
    """Saving a final decode checkpoint on free must keep the checkpoint
    reusable without leaving request IDs in `_req_last_checkpoint`,
    `_req_max_checkpoint`, or `_req_pins`."""
    bs = 16
    mgr = make_radix_kv_cache_manager(
        _make_hybrid_kv_cache_config(bs, 64, ["full", "mamba"]),
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    pool = _pool(mgr)
    idx = _index(mgr)

    prompt = list(range(1, 20))
    # Request 1 creates a fresh decode checkpoint at 32.
    r1 = make_request("dec1", prompt, bs, sha256)
    assert _run_finished(mgr, r1, [16, len(prompt)], decode_steps=20) == 0
    assert not idx._req_last_checkpoint
    assert not idx._req_max_checkpoint
    assert not idx._req_pins
    pool.check_invariants()

    # Request 2 hits the same prompt + identical decode tokens, exercising the
    # existing-node path for a reused decode tip.
    r2 = make_request("dec2", prompt, bs, sha256)
    assert _run_finished(mgr, r2, [16, len(prompt)], decode_steps=20) == 16
    assert not idx._req_last_checkpoint
    assert not idx._req_max_checkpoint
    assert not idx._req_pins
    pool.check_invariants()

    turn2 = make_request("t2", list(r1.all_token_ids[:32]) + [999, 998], bs, sha256)
    assert mgr.get_computed_blocks(turn2)[1] == 32


def test_short_window_decode_boundary_under_allocation_pressure():
    """Early-hashed short-SWA blocks are unheld until free; if memory pressure
    recycles them before free, freeing falls back to the prompt checkpoint
    cleanly without breaking invariants."""
    hash_bs = 4
    mgr = _inkling_manager()
    pool = _pool(mgr)
    turn1 = make_request("t1", list(range(1, 130)), hash_bs, sha256)
    assert _run_prompt(mgr, turn1) == 0
    for s in range(70):
        turn1.append_output_token_ids(5000 + s)
        assert mgr.allocate_slots(turn1, 1) is not None
        turn1.num_computed_tokens += 1
        mgr.new_step_starts()
    # Drain the free queue while turn1 is still decoding, recycling the
    # unheld 4-token SWA block hashed at boundary 192.
    taken = pool.get_new_blocks(pool.free_block_queue.num_free_blocks)
    turn1.status = RequestStatus.FINISHED_STOPPED
    mgr.free(turn1)
    pool.free_blocks(taken)
    pool.check_invariants()

    turn2 = make_request("t2", [*turn1.all_token_ids, 999, 998], hash_bs, sha256)
    assert mgr.get_computed_blocks(turn2)[1] == 128


def test_top_down_lookup_with_draft_limit_below_shared_prefix():
    """When a draft group (DFlash) caps `limit` below the FA shared prefix,
    top-down lookup respects `limit` for `hit` while returning the full FA
    `shared_prefix_boundary`."""
    bs = 16
    cfg = KVCacheConfig(
        num_blocks=96,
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
    mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    pool = _pool(mgr)
    coord = mgr.coordinator
    assert isinstance(coord, RadixHybridKVCacheCoordinator)

    toks = list(range(1, 132))
    r1 = make_request("d1", toks[:66], bs, sha256)
    assert _run_finished(mgr, r1, [64, 66]) == 0
    r2 = make_request("d2", toks, bs, sha256)
    assert _run_finished(mgr, r2, [128, len(toks)]) == 64

    dflash_blk = pool.get_cached_block(r2.block_hashes[7], [1])
    assert dflash_blk is not None
    pool.evict_blocks({dflash_blk[0].block_id})

    probe = make_request("probe", toks[:128] + [9999, 9998], bs, sha256)
    blocks, hit, junc = mgr.get_computed_blocks(probe)
    assert hit == 64 and junc == 128
    assert len(blocks.blocks[1]) == hit // bs
    ref_shared = extend_full_context_hit(
        coord.full_context_groups[0],
        pool,
        probe.block_hashes,
        hit,
        round_down(probe.get_max_cache_hit_length(), bs),
        bs,
    )
    assert junc == ref_shared


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize(
    "outcome",
    [
        "preempted_scheduler_order",
        "aborted",
        "completed",
        "waiting_remote_kv",
    ],
)
def test_preemption_victim_order_with_scheduler_release_order(deferred, outcome):
    """Scheduler._preempt_request frees blocks (immediate or deferred) while
    status is still RUNNING, setting PREEMPTED afterwards. Preemption must
    touch the branch-point ancestor so the sibling ranks first for eviction,
    whereas aborted, completed, and failed remote KV loads leave the shared
    parent first."""
    bs = 16
    mgr = make_radix_kv_cache_manager(
        _make_hybrid_kv_cache_config(bs, 96, ["full", "mamba"]),
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    pool = _pool(mgr)
    idx = _index(mgr)

    base = list(range(1, 132))
    r1 = make_request("r1", base, bs, sha256)
    r1.status = RequestStatus.RUNNING
    b1, hit1, _ = mgr.get_computed_blocks(r1)
    assert hit1 == 0
    assert mgr.allocate_slots(r1, 128, 0, b1) is not None
    r1.num_computed_tokens = 128
    mgr.new_step_starts()

    # r2 splits root -> child1 at shared parent@64, creates sibling@128, and
    # finishes so Tier-2 LRU has parent@64 ahead of sibling@128.
    r2 = make_request("r2", base[:64] + list(range(2000, 2068)), bs, sha256)
    assert _run_finished(mgr, r2, [64, 128, len(r2.all_token_ids)]) == 0

    parent = idx._nodes_by_key[r1.block_hashes[3]]
    child1 = idx._nodes_by_key[r1.block_hashes[7]]
    sibling = idx._nodes_by_key[r2.block_hashes[7]]
    assert parent.is_branch_point and parent.children == {child1.key, sibling.key}
    assert parent.pins == 0 and child1.pins == 1 and sibling.pins == 0

    if outcome == "aborted":
        r1.status = RequestStatus.FINISHED_ABORTED
    elif outcome == "completed":
        r1.status = RequestStatus.FINISHED_STOPPED
    elif outcome == "waiting_remote_kv":
        r1.status = RequestStatus.WAITING_FOR_REMOTE_KVS

    if deferred:
        popped = mgr.pop_blocks_for_free(r1)
        pool.free_blocks(popped)
    else:
        mgr.free(r1)

    if outcome == "preempted_scheduler_order":
        r1.status = RequestStatus.PREEMPTED

    first_victim = next(iter(idx._policy.victims(idx)))
    if outcome == "preempted_scheduler_order":
        assert first_victim is sibling
        assert not child1.is_turn_tip
    else:
        assert first_victim is parent
        assert child1.is_turn_tip is (outcome == "completed")
    pool.check_invariants()


@pytest.mark.parametrize("seed", range(4))
def test_top_down_lookup_matches_linear_scan_with_partial_hash_hits(seed):
    """Under fine-grained partial hash hits (`step == 1`), top-down radix
    lookup matches a brute-force backward scan over `_nodes_by_key` AND the
    legacy forward FA shared-prefix scan at every step, preserving all tree
    and pool invariants."""
    rng = random.Random(seed)
    hash_bs, full_bs = 16, 64
    mgr = make_radix_kv_cache_manager(
        _make_hybrid_kv_cache_config(full_bs, rng.choice([24, 48]), ["full", "mamba"]),
        max_model_len=2048,
        enable_caching=True,
        hash_block_size=hash_bs,
        retention_interval=0,
        num_hash_lookahead_tokens=1,
    )
    pool = _pool(mgr)
    idx = _index(mgr)
    coord = mgr.coordinator
    assert isinstance(coord, RadixHybridKVCacheCoordinator)
    assert mgr.enable_partial_hash_hits

    def linear_reference(block_hashes, max_len):
        capped = min(max_len, len(block_hashes) * hash_bs)
        for pos in range(capped // hash_bs, 0, -1):
            node = idx._nodes_by_key.get(block_hashes[pos - 1])
            if node is not None and node.resumable:
                return node
        return None

    sessions = [
        list(range(s * 10000, s * 10000 + rng.randint(40, 220))) for s in range(5)
    ]
    running: dict[str, tuple] = {}
    for step in range(250):
        pool.check_invariants()
        if len(running) < 3 and rng.random() < 0.65:
            s = rng.randrange(len(sessions))
            toks = sessions[s]
            if rng.random() < 0.5:
                toks = toks[: rng.randint(17, len(toks))]
            toks = toks + [rng.randint(1, 50000) for _ in range(rng.randint(1, 140))]
            req = make_request(
                f"r{step}", toks, hash_bs, sha256, num_hash_lookahead_tokens=1
            )
            max_hit = req.get_max_cache_hit_length()
            ref_node = linear_reference(req.block_hashes, max_hit)
            assert idx.find_checkpoint(req.block_hashes, max_hit, hash_bs) is ref_node
            ref_hit = 0 if ref_node is None else ref_node.num_tokens
            end = round_down(min(max_hit, len(req.block_hashes) * hash_bs), hash_bs)
            ref_shared = extend_full_context_hit(
                coord.full_context_groups[0],
                pool,
                req.block_hashes,
                ref_hit,
                end,
                hash_bs,
            )
            if ref_shared > ref_hit and coord._resolve_blocks_at(
                ref_shared,
                req.block_hashes,
                req.num_tokens,
                [[] for _ in coord.single_type_managers],
            ):
                ref_hit = ref_shared
            ref_junc = ref_shared if ref_shared > ref_hit else 0

            blocks, hit, junc = mgr.get_computed_blocks(req)
            assert hit == ref_hit and junc == ref_junc
            req.shared_prefix_boundary = junc
            chunk = min(req.num_tokens - hit, rng.choice([16, 32, 64, 128]))
            if mgr.allocate_slots(req, chunk, hit, blocks) is not None:
                req.status = RequestStatus.RUNNING
                req.num_computed_tokens = hit + chunk
                running[req.request_id] = (req, s)
        for rid, (req, s) in list(running.items()):
            if req.num_computed_tokens < req.num_tokens:
                k = min(req.num_tokens - req.num_computed_tokens, rng.choice([16, 64]))
            else:
                req.append_output_token_ids(rng.randint(1, 50000))
                k = 1
            if mgr.allocate_slots(req, k) is None:
                mgr.free(req)
                req.status = RequestStatus.PREEMPTED
                del running[rid]
                continue
            req.num_computed_tokens += k
            if req.num_output_tokens >= rng.randint(1, 20) or rng.random() < 0.03:
                aborted = rng.random() < 0.1
                req.status = (
                    RequestStatus.FINISHED_ABORTED
                    if aborted
                    else RequestStatus.FINISHED_STOPPED
                )
                mgr.free(req)
                del running[rid]
                if not aborted:
                    sessions[s] = list(req.all_token_ids)
        _, cow = mgr.take_kv_cache_block_copies()
        if cow:
            pool.free_blocks(cow)
        mgr.new_step_starts()
        if not running and rng.random() < 0.01:
            assert mgr.reset_prefix_cache()


def test_radix_lookup_connector_hits_and_sparse_sibling_boundary():
    bs = 16
    # SWA window 97 caches all 6 blocks [0..5] for r1@96, letting sibling r2
    # hit at the shared boundary 64, which has no checkpoint.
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
    assert type(legacy_mgr.block_pool) is BlockPool

    radix_mgr = make_radix_kv_cache_manager(
        cfg,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=bs,
        retention_interval=0,
    )
    assert _pool(radix_mgr).checkpoints_enabled


@pytest.mark.parametrize("scans_free_queue", [False, True])
def test_connector_scanning_free_queue_gets_legacy_manager(
    monkeypatch, scans_free_queue
):
    """Idle checkpoint blocks are held off the free queue, so a connector that
    offloads blocks in free-queue order gets the legacy cache manager."""
    monkeypatch.setattr(
        MockKVConnector, "scans_gpu_free_queue", lambda self: scans_free_queue
    )
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        use_kv_connector=MockKVConfig(matched_tokens=0, is_async=False),
        enable_radix_prefix_cache=True,
    )
    expected = KVCacheManager if scans_free_queue else RadixKVCacheManager
    assert type(scheduler.kv_cache_manager) is expected


def _block_ids(result):
    if isinstance(result, KVCacheBlocks):
        return result.get_block_ids()
    if isinstance(result, tuple):
        return tuple(_block_ids(x) for x in result)
    return result


@pytest.mark.parametrize(
    "spec_types",
    [
        ["full"],
        ["sliding_window"],
        ["mamba"],
        ["sliding_window", "mamba"],
        ["mamba", "sliding_window_large"],
    ],
)
@pytest.mark.parametrize("num_blocks", [24, 120])
@pytest.mark.parametrize("seed", [0, 1])
def test_radix_manager_matches_legacy_without_checkpoint_index(
    spec_types, num_blocks, seed
):
    """Without a checkpoint index (one group, or no full-attention group) the
    radix manager must act like the legacy one, and must not report a
    shared-prefix junction for a request that shares nothing."""
    rng = random.Random(seed)
    bs = 16
    managers = [
        make(
            _make_hybrid_kv_cache_config(bs, num_blocks, spec_types),
            max_model_len=4096,
            enable_caching=True,
            hash_block_size=bs,
        )
        for make in (make_kv_cache_manager, make_radix_kv_cache_manager)
    ]
    assert not getattr(managers[1].block_pool, "checkpoints_enabled", False)

    def same(results):
        legacy, radix = (_block_ids(r) for r in results)
        assert legacy == radix
        return results[0]

    def tokens(n):
        return [rng.randrange(1, 50000) for _ in range(n)]

    prefixes = [tokens(rng.randrange(0, 200)) for _ in range(4)]
    active: list[list] = []
    for step in range(200):
        if not active or (len(active) < 3 and rng.random() < 0.35):
            prompt = rng.choice(prefixes) + tokens(rng.randrange(1, 120))
            reqs = [make_request(f"r{step}", prompt, bs, sha256) for _ in managers]
            hits = [m.get_computed_blocks(r) for m, r in zip(managers, reqs)]
            _, hit, junction = same(hits)
            end = min(len(prompt), (hit // bs + rng.randrange(1, 5)) * bs)
            for r in reqs:
                r.shared_prefix_boundary = junction
            out = [
                m.allocate_slots(r, end - hit, hit, blocks)
                for m, r, (blocks, _, _) in zip(managers, reqs, hits)
            ]
            if same(out) is not None:
                for r in reqs:
                    r.num_computed_tokens = end
                active.append([reqs, rng.randrange(0, 30)])
            continue

        item = rng.choice(active)
        reqs, decode_left = item
        if reqs[0].num_computed_tokens < reqs[0].num_prompt_tokens:
            pos = reqs[0].num_computed_tokens
            end = min(reqs[0].num_prompt_tokens, (pos // bs + rng.randrange(1, 5)) * bs)
            num_new = end - pos
        elif decode_left and rng.random() > 0.05:
            item[1] -= 1
            token = rng.randrange(1, 50000)
            for r in reqs:
                r.append_output_token_ids(token)
            num_new = 1
        else:
            for m, r in zip(managers, reqs):
                r.status = RequestStatus.FINISHED_STOPPED
                m.free(r)
            active.remove(item)
            continue
        out = [m.allocate_slots(r, num_new) for m, r in zip(managers, reqs)]
        if same(out) is not None:
            for m, r in zip(managers, reqs):
                r.num_computed_tokens += num_new
                m.new_step_starts()
        else:
            for m, r in zip(managers, reqs):
                m.free(r)
            active.remove(item)
        same([m.block_pool.get_num_free_blocks() for m in managers])


@pytest.mark.parametrize(
    "block_size, lookahead", [(16, 0), (32, 1), (64, 1)], ids=["bs16", "bs32", "bs64"]
)
@pytest.mark.parametrize("seed", range(6))
def test_random_multi_turn_workload_keeps_pool_invariants(seed, block_size, lookahead):
    """Random multi-turn sessions with branches, aborts, preemption and
    resets under memory pressure. After every step the held set, the free
    queue and the tree agree, and every block is either free or referenced.
    Cache blocks larger than hash blocks add partial keys, their promotion,
    copy-on-write and `move_block_hashes`."""
    rng = random.Random(seed)
    hash_bs = 16
    layouts = (
        ["full", "mamba"],
        ["full", "sliding_window"],
        ["full", "mamba", "sliding_window"],
    )
    num_blocks = rng.choice([24, 40, 80] if block_size == hash_bs else [12, 24, 48])
    mgr = make_radix_kv_cache_manager(
        _make_hybrid_kv_cache_config(block_size, num_blocks, layouts[seed % 3]),
        max_model_len=4096,
        enable_caching=True,
        hash_block_size=hash_bs,
        num_hash_lookahead_tokens=lookahead,
        retention_interval=rng.choice([0, None]),
    )
    pool = _pool(mgr)

    def take_copies() -> None:
        _, cow = mgr.take_kv_cache_block_copies()
        if cow:
            pool.free_blocks(cow)

    sessions = [
        list(range(s * 10000, s * 10000 + rng.randint(20, 120))) for s in range(6)
    ]
    running: dict[str, tuple] = {}
    for step in range(300):
        if pool.checkpoints_enabled:
            pool.check_invariants()
        in_use = sum(b.ref_cnt > 0 for b in pool.blocks if not b.is_null)
        assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1 - in_use
        if len(running) < 3 and rng.random() < 0.6:
            s = rng.randrange(len(sessions))
            toks = sessions[s]
            if rng.random() < 0.3:
                toks = toks[: rng.randint(1, len(toks))]
            toks = toks + [rng.randint(1, 50000) for _ in range(rng.randint(1, 60))]
            req = make_request(
                f"r{step}", toks, hash_bs, sha256, num_hash_lookahead_tokens=lookahead
            )
            blocks, hit, junction = mgr.get_computed_blocks(req)
            req.shared_prefix_boundary = junction
            chunk = min(req.num_tokens - hit, rng.choice([16, 32, 64, 128]))
            if mgr.allocate_slots(req, chunk, hit, blocks) is not None:
                take_copies()
                req.status = RequestStatus.RUNNING
                req.num_computed_tokens = hit + chunk
                running[req.request_id] = (req, s)
        for rid, (req, s) in list(running.items()):
            if req.num_computed_tokens < req.num_tokens:
                remaining = req.num_tokens - req.num_computed_tokens
                k = min(remaining, rng.choice([7, 16, 48]))
            else:
                req.append_output_token_ids(rng.randint(1, 50000))
                k = 1
            if mgr.allocate_slots(req, k) is None:
                # Like `Scheduler._preempt_request`: free, then mark.
                mgr.free(req)
                req.status = RequestStatus.PREEMPTED
                del running[rid]
                continue
            take_copies()
            req.num_computed_tokens += k
            if req.num_output_tokens >= rng.randint(1, 30) or rng.random() < 0.02:
                aborted = rng.random() < 0.1
                req.status = (
                    RequestStatus.FINISHED_ABORTED
                    if aborted
                    else RequestStatus.FINISHED_STOPPED
                )
                mgr.free(req)
                del running[rid]
                if not aborted:
                    sessions[s] = list(req.all_token_ids)
        mgr.new_step_starts()
        if not running and rng.random() < 0.01:
            assert mgr.reset_prefix_cache()
