# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Async snapshot transfers through the scheduler and simulated store."""

import pytest

from tests.v1.core.prefix_cache.replay_tiered import (
    build_scheduler,
    execute_step,
    seed_store,
)
from tests.v1.core.prefix_cache.test_snapshot_cache import _seed_local
from tests.v1.core.test_prefix_caching import init_none_hash, make_request, sha256
from vllm import SamplingParams
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.request import RequestStatus


def _request(rid, tokens=80):
    return make_request(
        rid,
        list(range(tokens)),
        16,
        sha256,
        sampling_params=SamplingParams(
            max_tokens=1, temperature=0, ignore_eos=True, detokenize=False
        ),
    )


@pytest.fixture
def replay():
    init_none_hash(sha256)
    return build_scheduler("mixed", 160)


def test_pending_reads_share_io_but_reserve_distinct_blocks(replay):
    scheduler, _, store = replay
    manager = scheduler.kv_cache_manager
    free = manager.get_num_free_blocks()
    a, b = _request("a"), _request("b")
    seed_store(store, a, "mixed", 64)
    scheduler.add_request(a)
    scheduler.add_request(b)
    execute_step(*replay)
    assert store.stats["pending_polls"] == 2
    assert manager.get_num_free_blocks() == free
    execute_step(*replay)
    assert a.status == b.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert store.stats["reads"] == store.stats["shared_reads"] == 7
    left, right = (job.remote for _, job in store.pending.values())
    assert left.keys() == right.keys() == store.keys
    assert all(left[k] != right[k] for k in left)
    assert manager.get_computed_blocks(_request("probe"))[1] == 0
    execute_step(*replay)
    assert not store.copies
    execute_step(*replay)
    assert len(store.copies) == 14
    so = execute_step(*replay)
    assert {r.req_id: r.num_computed_tokens for r in so.scheduled_new_reqs} == {
        "a": 64,
        "b": 64,
    }
    assert a.is_finished() and b.is_finished()
    assert manager.get_computed_blocks(_request("probe", 97))[1] >= 64
    assert manager.get_num_free_blocks() == free


def test_cold_request_runs_while_transfer_pending(replay):
    scheduler, _, store = replay
    a = _request("a")
    seed_store(store, a, "mixed", 64)
    scheduler.add_request(a)
    execute_step(*replay)
    cold = _request("cold", 32)
    scheduler.add_request(cold)
    execute_step(*replay)
    so = execute_step(*replay)
    assert so.num_scheduled_tokens["cold"] > 0
    assert a.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    execute_step(*replay)
    execute_step(*replay)
    assert a.is_finished() and cold.is_finished()


def test_store_eviction_after_probe_recomputes(replay):
    scheduler, _, store = replay
    a = _request("a")
    seed_store(store, a, "mixed", 64)
    scheduler.add_request(a)
    execute_step(*replay)
    execute_step(*replay)
    assert a.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    store.keys.clear()
    execute_step(*replay)
    execute_step(*replay)
    assert store.stats["failed"] == 1
    assert store.stats["store_key_lost"] == 1
    assert not store.copies
    assert scheduler.kv_cache_manager.get_computed_blocks(_request("probe"))[1] == 0
    so = execute_step(*replay)
    assert so.scheduled_new_reqs[0].num_computed_tokens == 0
    recomputed = so.num_scheduled_tokens["a"]
    while not a.is_finished():
        assert recomputed < a.num_prompt_tokens
        recomputed += execute_step(*replay).num_scheduled_tokens["a"]
    assert recomputed == a.num_prompt_tokens
    assert list(a.output_token_ids) == [42]


def test_abort_holds_destinations_until_completion(replay):
    scheduler, _, store = replay
    manager = scheduler.kv_cache_manager
    free = manager.get_num_free_blocks()
    a = _request("a")
    seed_store(store, a, "mixed", 64)
    scheduler.add_request(a)
    execute_step(*replay)
    execute_step(*replay)
    scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    execute_step(*replay)
    assert manager.get_num_free_blocks() < free
    execute_step(*replay)
    assert not store.pending and not store.reads
    assert manager.get_num_free_blocks() == free
    assert manager.get_computed_blocks(_request("probe"))[1] == 0


def test_only_remote_checkpoint_needed_for_local_suffix():
    init_none_hash(sha256)
    replay = build_scheduler("mamba", 160)
    scheduler, _, store = replay
    a = _request("a")
    manager = scheduler.kv_cache_manager
    _seed_local(manager, a, 64, 32)
    assert manager.get_computed_blocks(a)[1] == 32
    store.keys.add(make_block_hash_with_group_id(a.block_hashes[3], 1))
    scheduler.add_request(a)
    for _ in range(5):
        so = execute_step(*replay)
    assert so.scheduled_new_reqs[0].num_computed_tokens == 64
    assert store.stats["reads"] == 1
    assert store.stats["local_copies"] == 2


@pytest.mark.parametrize("parallel", [True, False])
@pytest.mark.parametrize("failure", ["lookup", "get", None])
def test_lookup_order_and_failure_with_local_prefix(parallel, failure):
    init_none_hash(sha256)
    replay = build_scheduler("mamba", 160, parallel=parallel)
    scheduler, _, store = replay
    a = _request("a")
    _seed_local(scheduler.kv_cache_manager, a, 64, 32)
    store.keys.add(make_block_hash_with_group_id(a.block_hashes[3], 1))
    store.fail_lookup = failure == "lookup"
    scheduler.add_request(a)
    # Parallel starts before the radix walk. Serial only needs the two
    # unverified Mamba checkpoints because all four attention blocks are local.
    assert store.stats["queries"] == (8 if parallel else 0)
    execute_step(*replay)
    assert store.stats["queries"] == (8 if parallel else 2)
    if failure == "get":
        store.keys.clear()
    for _ in range(8):
        so = execute_step(*replay)
        if so.scheduled_new_reqs:
            break
    expected = {"get": 0, "lookup": 32, None: 64}
    assert so.scheduled_new_reqs[0].num_computed_tokens == expected[failure]
    assert store.stats["failed"] == int(failure == "get")
    assert store.stats["loads"] == int(failure != "lookup")


@pytest.mark.parametrize("fail", [False, True])
def test_write_back_holds_source_until_put_finishes(fail):
    init_none_hash(sha256)
    replay = build_scheduler("mamba", 160, write_back=True)
    scheduler, _, store = replay
    manager = scheduler.kv_cache_manager
    free = manager.get_num_free_blocks()
    store.fail_put = fail
    a = _request("first")
    scheduler.add_request(a)
    for _ in range(8):
        execute_step(*replay)
        if a.is_finished():
            break
    assert a.is_finished() and "first" in store.saves
    checkpoint = make_block_hash_with_group_id(a.block_hashes[3], 1)
    holder = manager.block_pool.logical_blocks[checkpoint].holder
    assert holder.ref_cnt > 0
    assert manager.get_num_free_blocks() < free
    execute_step(*replay)
    assert not store.keys
    execute_step(*replay)
    assert not store.saves and manager.get_num_free_blocks() == free
    assert holder.ref_cnt == 0
    assert store.stats["put_failures"] == int(fail)
    assert bool(store.keys) != fail
    # Flush HBM so the only possible source for the second request is put().
    assert manager.reset_prefix_cache()
    b = _request("next")
    scheduler.add_request(b)
    for _ in range(8):
        so = execute_step(*replay)
        if so.scheduled_new_reqs:
            break
    assert so.scheduled_new_reqs[0].num_computed_tokens == (0 if fail else 64)
    for _ in range(8):
        if b.is_finished() and not store.saves:
            break
        execute_step(*replay)
    assert manager.get_num_free_blocks() == free
