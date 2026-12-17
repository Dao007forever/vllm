# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Freeing prefix-cache entries that can no longer hit (DeadEntryTracker)."""

import random
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.utils import (
    chunked_local_layer,
    full_layer,
    mamba_layer,
    new_kv_cache_group,
    sliding_window_layer,
)
from vllm.distributed.kv_events import BlockRemoved
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.dead_entry_tracker import DeadEntryTracker
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    PrefixHitReads,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
)
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 4
ATTN, STATE = 0, 1


@pytest.fixture(autouse=True)
def _auto_init_hash_fn():
    init_none_hash(sha256)


def make_pool(num_blocks: int = 64, state_groups=(STATE,)):
    pool = BlockPool(
        num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=BLOCK_SIZE
    )
    tracker = DeadEntryTracker(pool, ATTN, tuple(state_groups))
    pool.dead_tracker = tracker
    return pool, tracker


def make_request(
    request_id: str, tokens: list[int], block_size: int = BLOCK_SIZE
) -> Request:
    sampling_params = SamplingParams(max_tokens=1)
    sampling_params.update_from_generation_config({}, 100)
    return Request(
        request_id=request_id,
        prompt_token_ids=tokens,
        mm_features=None,
        sampling_params=sampling_params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(block_size, sha256),
    )


def cache_state(pool, request, idx, group=STATE):
    state = pool.get_new_blocks(1)[0]
    table = [pool.null_block] * idx + [state]
    pool.cache_full_blocks(request, table, idx, idx + 1, BLOCK_SIZE, group)
    return state


def run(pool, tracker, request, num_blocks, state_at, hit=None):
    """Cache `num_blocks` attention blocks of `request` (reusing the
    blocks of `hit` for its first blocks) and states at `state_at`; then
    free everything as a finished request would."""
    hit = hit or []
    pool.touch(hit)
    attn = list(hit) + pool.get_new_blocks(num_blocks - len(hit))
    pool.cache_full_blocks(request, attn, len(hit), num_blocks, BLOCK_SIZE, ATTN)
    states = [cache_state(pool, request, idx) for idx in state_at]
    pool.free_blocks(reversed(attn))
    pool.free_blocks(states)
    tracker.drain()
    return attn, states


def cached(pool, request, idx, group):
    key = make_block_hash_with_group_id(request.block_hashes[idx], group)
    return bool(pool.cached_blocks_for(key))


def free_queue_head(pool, n):
    return [b.block_id for b in pool.free_block_queue.get_all_free_blocks()[:n]]


def test_move_block_hashes_is_not_an_eviction():
    pool, tracker = make_pool()
    request = make_request("a", list(range(4 * BLOCK_SIZE)))
    _, (state,) = run(pool, tracker, request, 4, state_at=[3])
    pool.touch([state])
    copy = pool.get_new_blocks(1)[0]
    pool.move_block_hashes(state, copy)
    pool.free_blocks([state, copy])
    tracker.drain()
    assert all(cached(pool, request, i, ATTN) for i in range(4))
    assert cached(pool, request, 3, STATE)


# ---- KVCacheManager / coordinator level -----------------------------------

MANAGER_BLOCK_SIZE = 16
NUM_STATE_GROUPS = 3


def hybrid_config(
    num_blocks: int,
    block_size: int = MANAGER_BLOCK_SIZE,
    sliding_window: int | None = None,
    num_attn_groups: int = 1,
    chunked_local: bool = False,
    attn_block_size: int | None = None,
    swa_block_size: int | None = None,
    distinct_attn: bool = False,
    num_state_groups: int = NUM_STATE_GROUPS,
    retention: int | None = None,
):
    """`num_state_groups` Mamba groups (three by default) and one
    full-attention group, the layout vLLM gives Qwen3-Next; optionally more
    full-attention groups, a sliding-window group of `sliding_window` tokens,
    or a chunked-local group (a layout the tracker does not support). Full-attention and
    sliding-window groups use `block_size` unless given their own. With
    `distinct_attn` the extra full-attention groups have half the block
    size, so they are looked up separately from the first one. `retention`
    is the prefix-cache retention interval (None: dense)."""
    attn = AttentionSpec(
        block_size=attn_block_size or block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    swa = AttentionSpec(
        block_size=swa_block_size or block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    mamba = MambaSpec(block_size=block_size, shapes=((1, 1),), dtypes=(torch.float32,))
    groups = [
        new_kv_cache_group(
            [f"mamba{i}"],
            mamba_layer(mamba, enable_prefix_caching=True, num_speculative_blocks=0),
        )
        for i in range(num_state_groups)
    ]
    groups.append(new_kv_cache_group(["attn"], full_layer(attn)))
    other_attn = (
        replace(attn, block_size=attn.block_size // 2) if distinct_attn else attn
    )
    for i in range(1, num_attn_groups):
        groups.append(new_kv_cache_group([f"attn{i}"], full_layer(other_attn)))
    if sliding_window is not None:
        groups.append(
            new_kv_cache_group(["swa"], sliding_window_layer(swa, sliding_window))
        )
    if chunked_local:
        groups.append(
            new_kv_cache_group(["local"], chunked_local_layer(attn, 4 * block_size))
        )
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=retention,
    )


ATTN_GROUP = NUM_STATE_GROUPS


def make_manager(
    num_blocks: int,
    free_dead: bool,
    sliding_window: int | None = None,
    num_attn_groups: int = 1,
    chunked_local: bool = False,
    block_size: int = MANAGER_BLOCK_SIZE,
    attn_block_size: int | None = None,
    distinct_attn: bool = False,
    num_state_groups: int = NUM_STATE_GROUPS,
    retention: int | None = None,
    **kwargs,
) -> KVCacheManager:
    """Hashes at `MANAGER_BLOCK_SIZE`: a larger Mamba `block_size` turns on
    fine-grained (partial) hash hits; the sliding-window group then uses the
    hash block size (the only one at which partial hits stay on)."""
    return KVCacheManager(
        hybrid_config(
            num_blocks,
            block_size=block_size,
            sliding_window=sliding_window,
            num_attn_groups=num_attn_groups,
            chunked_local=chunked_local,
            attn_block_size=attn_block_size,
            swa_block_size=MANAGER_BLOCK_SIZE,
            distinct_attn=distinct_attn,
            num_state_groups=num_state_groups,
            retention=retention,
        ),
        max_model_len=8192,
        scheduler_block_size=block_size,
        hash_block_size=MANAGER_BLOCK_SIZE,
        enable_caching=True,
        free_dead_prefix_entries=free_dead,
        **kwargs,
    )


def serve(manager: KVCacheManager, request: Request) -> int:
    """Prefill `request` in one step and finish it; returns its hit."""
    blocks, num_hit, _ = manager.get_computed_blocks(request)
    assert (
        manager.allocate_slots(request, request.num_tokens - num_hit, num_hit, blocks)
        is not None
    )
    request.num_computed_tokens = request.num_tokens
    manager.free(request)
    return num_hit


def tokens(seed: int, num_blocks: int) -> list[int]:
    return [seed * 1000 + i for i in range(num_blocks * MANAGER_BLOCK_SIZE)]


def attn_cached(manager: KVCacheManager, request: Request, idx: int) -> bool:
    return (
        manager.block_pool.get_cached_block(request.block_hashes[idx], [ATTN_GROUP])
        is not None
    )


def state_cached(manager: KVCacheManager, request: Request, idx: int, group: int):
    return (
        manager.block_pool.get_cached_block(request.block_hashes[idx], [group])
        is not None
    )


def test_flag_attaches_tracker_only_for_supported_layouts():
    on = make_manager(64, free_dead=True)
    assert on.dead_tracker is not None
    assert on.block_pool.dead_tracker is on.dead_tracker
    assert on.dead_tracker.attn == (ATTN_GROUP,)
    assert on.dead_tracker.states == tuple(range(NUM_STATE_GROUPS))

    off = make_manager(64, free_dead=False)
    assert off.dead_tracker is None and off.block_pool.dead_tracker is None
    assert off.coordinator.dead_tracker is None

    # Pure attention: the flag is ignored.
    attn = AttentionSpec(
        block_size=MANAGER_BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[new_kv_cache_group(["attn"], full_layer(attn))],
    )
    manager = KVCacheManager(
        config,
        max_model_len=8192,
        scheduler_block_size=MANAGER_BLOCK_SIZE,
        hash_block_size=MANAGER_BLOCK_SIZE,
        free_dead_prefix_entries=True,
    )
    assert manager.dead_tracker is None and manager.block_pool.dead_tracker is None

    # Several full-attention groups and a sliding-window group (e.g. a draft
    # model's layers): supported.
    manager = make_manager(
        64, free_dead=True, sliding_window=2 * MANAGER_BLOCK_SIZE, num_attn_groups=2
    )
    tracker = manager.dead_tracker
    assert tracker is not None
    assert tracker.attn == (ATTN_GROUP, ATTN_GROUP + 1)
    # cdiv(2 * 16 - 1, 16) blocks before a hit.
    assert tracker.swa_window_blocks == {ATTN_GROUP + 2: 2}

    # A chunked-local group: unsupported, runs without the tracker.
    manager = make_manager(64, free_dead=True, chunked_local=True)
    assert manager.dead_tracker is None and manager.block_pool.dead_tracker is None

    # Fine-grained (partial) hash hits: positions inside a block are not
    # modelled yet, so the tracker declines.
    manager = make_manager(
        64, free_dead=True, block_size=4 * MANAGER_BLOCK_SIZE, sliding_window=40
    )
    assert manager.coordinator.enable_partial_hash_hits
    assert manager.dead_tracker is None and manager.block_pool.dead_tracker is None
    # A sliding-window block larger than the hash block turns partial hits
    # off, and blocks are then not hashed at their size: unsupported.
    manager = KVCacheManager(
        hybrid_config(64, block_size=4 * MANAGER_BLOCK_SIZE, sliding_window=40),
        max_model_len=8192,
        scheduler_block_size=4 * MANAGER_BLOCK_SIZE,
        hash_block_size=MANAGER_BLOCK_SIZE,
        enable_caching=True,
        free_dead_prefix_entries=True,
    )
    assert not manager.coordinator.enable_partial_hash_hits
    assert manager.dead_tracker is None and manager.block_pool.dead_tracker is None
    # Fine-grained with full attention looked up twice (two block sizes): a later
    # lookup is capped inside a block by the first one's match, which the
    # tracker does not model.
    manager = make_manager(
        64,
        free_dead=True,
        block_size=4 * MANAGER_BLOCK_SIZE,
        num_attn_groups=2,
        distinct_attn=True,
    )
    assert manager.coordinator.enable_partial_hash_hits
    assert manager.dead_tracker is None and manager.block_pool.dead_tracker is None


def _trace(manager: KVCacheManager, seed: int) -> list:
    """A random multi-turn workload; returns everything observable."""
    rng = random.Random(seed)
    out: list = []
    histories: dict[int, list[int]] = {}
    for step in range(60):
        session = rng.randrange(6)
        history = histories.get(session, [session * 100_000])
        history = history + [rng.randrange(50_000) for _ in range(rng.randrange(8, 70))]
        histories[session] = history
        request = make_request(str(step), history, MANAGER_BLOCK_SIZE)
        blocks, num_hit, boundary = manager.get_computed_blocks(request)
        new_blocks = manager.allocate_slots(
            request, request.num_tokens - num_hit, num_hit, blocks
        )
        out.append((num_hit, boundary, new_blocks is not None))
        if new_blocks is None:
            continue
        out.append(manager.get_block_ids(request.request_id))
        request.num_computed_tokens = request.num_tokens
        manager.free(request)
        out.append(
            [
                b.block_id
                for b in manager.block_pool.free_block_queue.get_all_free_blocks()
            ]
        )
        out.append(manager.take_events())
    return out


def test_flag_on_changes_supported_runs_only():
    """The tracker changes a run only where it is attached: with the flag on
    for a layout it does not support, the run is identical to flag off."""
    off = make_manager(48, free_dead=False, enable_kv_cache_events=True)
    assert off.block_pool.dead_tracker is None
    on = make_manager(48, free_dead=True, enable_kv_cache_events=True)
    # Sanity: this workload creates dead entries for the tracker to free.
    assert _trace(on, seed=0) != _trace(off, seed=0)
    assert on.dead_tracker is not None and sum(on.dead_tracker.num_freed) > 0

    off = make_manager(
        64, free_dead=False, chunked_local=True, enable_kv_cache_events=True
    )
    on = make_manager(
        64, free_dead=True, chunked_local=True, enable_kv_cache_events=True
    )
    assert on.dead_tracker is None and on.block_pool.dead_tracker is None
    assert _trace(on, seed=0) == _trace(off, seed=0)


@pytest.mark.parametrize("free_dead", [False, True])
def test_dead_attention_chain_is_evicted_first_after_its_state_is_lost(free_dead):
    """A lost state makes its attention prefix (and the other groups' states)
    dead: they stay cached but move ahead of every other cached block, so an
    allocation takes them before `live`."""
    collector = KVCacheMetricsCollector(sample_rate=1.0)
    manager = make_manager(
        64,
        free_dead=free_dead,
        enable_kv_cache_events=True,
        metrics_collector=collector,
    )
    pool = manager.block_pool
    # ``live`` is cached first, so LRU evicts it before ``dead``.
    live = make_request("live", tokens(1, 2), MANAGER_BLOCK_SIZE)
    dead = make_request("dead", tokens(2, 4), MANAGER_BLOCK_SIZE)
    assert serve(manager, live) == 0
    assert serve(manager, dead) == 0
    assert all(attn_cached(manager, dead, i) for i in range(4))
    assert all(state_cached(manager, dead, 3, g) for g in range(NUM_STATE_GROUPS))
    manager.take_events()
    collector.drain_events()
    free_list = pool.free_block_queue.get_all_free_blocks()
    # Never-cached blocks come first in the free queue, then ``live``.
    num_uncached = next(i for i, b in enumerate(free_list) if b.block_hash)

    # A state of ``dead`` is evicted (e.g. a KV connector reported it).
    cached_state = pool.get_cached_block(dead.block_hashes[3], [0])
    assert cached_state is not None
    state = cached_state[0]
    manager.evict_blocks({state.block_id})
    events = manager.take_events()

    # Without that state nothing of ``dead`` can hit.
    probe = make_request("probe", tokens(2, 4) + [7] * 5, MANAGER_BLOCK_SIZE)
    assert manager.get_computed_blocks(probe)[1] == 0

    # Nothing is uncached early: only the lost state's entry went.
    assert all(attn_cached(manager, dead, i) for i in range(4))
    assert all(state_cached(manager, dead, 3, g) for g in (1, 2))
    assert len(events) == 1
    if free_dead:
        assert manager.dead_tracker.num_freed == [4, 2, 0]
        # The six dead blocks sit right after the never-cached ones.
        free_list = pool.free_block_queue.get_all_free_blocks()
        dead_ids = {
            b.block_id
            for b in free_list[num_uncached : num_uncached + 6]
            if b.block_hash is not None
        }
        assert len(dead_ids) == 6
        assert all(
            manager.dead_tracker.is_queued(b)
            for b in free_list
            if b.block_id in dead_ids
        )

    # Taking as many blocks as were freed: with the flag the freed blocks
    # are reused and ``live`` keeps its hit; without it LRU evicts ``live``.
    held = pool.get_new_blocks(num_uncached + 6)
    resend = make_request("resend", tokens(1, 2) + [9] * 3, MANAGER_BLOCK_SIZE)
    hit = manager.get_computed_blocks(resend)[1]
    assert hit == (2 * MANAGER_BLOCK_SIZE if free_dead else 0)
    pool.free_blocks(held)


def test_lru_eviction_through_allocate_slots_queues_the_chain():
    """The drain after allocate_slots queues what that allocation's LRU
    evictions killed: what is left of `dead` is evicted next."""
    manager = make_manager(40, free_dead=True)
    pool = manager.block_pool
    dead = make_request("dead", tokens(2, 4), MANAGER_BLOCK_SIZE)
    serve(manager, dead)
    assert all(attn_cached(manager, dead, i) for i in range(4))
    # Hold every never-cached block, so the next allocation must evict.
    num_uncached = sum(
        b.block_hash is None for b in pool.free_block_queue.get_all_free_blocks()
    )
    held = pool.get_new_blocks(num_uncached)
    request = make_request("new", tokens(3, 1), MANAGER_BLOCK_SIZE)
    blocks, num_hit, _ = manager.get_computed_blocks(request)
    assert manager.allocate_slots(request, request.num_tokens, 0, blocks) is not None
    # Some of ``dead`` was evicted; the drain queued what is left of it.
    tracker = manager.dead_tracker
    assert tracker is not None
    left = [
        b
        for i in range(4)
        for g in (*range(NUM_STATE_GROUPS), ATTN_GROUP)
        for b in pool.cached_blocks_for(
            make_block_hash_with_group_id(dead.block_hashes[i], g)
        )
    ]
    assert len(left) < 4 + NUM_STATE_GROUPS
    assert all(tracker.is_queued(b) for b in left)
    tracker.check()
    manager.free(request)
    pool.free_blocks(held)


# ---- several attention groups, sliding-window groups ----------------------

SWA = 2


def make_swa_pool(window_blocks: int, attn_groups=(ATTN,), num_blocks: int = 96):
    pool = BlockPool(
        num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=BLOCK_SIZE
    )
    tracker = DeadEntryTracker(pool, attn_groups, (STATE,), {SWA: window_blocks})
    pool.dead_tracker = tracker
    return pool, tracker


def cache_chain(pool, request, num_blocks, group):
    blocks = pool.get_new_blocks(num_blocks)
    pool.cache_full_blocks(request, blocks, 0, num_blocks, BLOCK_SIZE, group)
    return blocks


def _chunked_trace(
    manager: KVCacheManager,
    seed: int,
    chunk_blocks: int = 3,
    connector_lookup: bool = False,
    max_decode_tokens: int = 0,
) -> list:
    """A random multi-turn workload with branches and chunked prefill (so
    sliding-window blocks are released while requests run); returns the hit
    and shared-prefix junction of every request. With `connector_lookup`,
    also the full-attention-only hit a KV connector with divergent local
    hybrid hits would be offered (the request then runs from the reconciled
    hit, as with no external tokens). With `max_decode_tokens`, requests
    also decode, and the next turn of the session continues the output."""
    rng = random.Random(seed)
    out: list = []
    histories: dict[int, list[int]] = {}
    for step in range(80):
        session = rng.randrange(5)
        history = histories.get(session, [session * 100_000])
        if rng.random() < 0.25 and len(history) > 2 * MANAGER_BLOCK_SIZE:
            history = history[: rng.randrange(MANAGER_BLOCK_SIZE, len(history))]
        history = history + [
            rng.randrange(50_000) for _ in range(rng.randrange(8, 120))
        ]
        histories[session] = history
        request = make_request(str(step), history, MANAGER_BLOCK_SIZE)
        if connector_lookup:
            out.append(manager.get_computed_blocks_for_connector(request)[1:])
        blocks, num_hit, boundary = manager.get_computed_blocks(request)
        out.append((num_hit, boundary))
        computed = num_hit
        first = True
        while computed < request.num_tokens:
            n = min(chunk_blocks * MANAGER_BLOCK_SIZE, request.num_tokens - computed)
            if first:
                new = manager.allocate_slots(request, n, num_hit, blocks)
                first = False
            else:
                new = manager.allocate_slots(request, n)
            assert new is not None
            computed += n
            request.num_computed_tokens = computed
            manager.new_step_starts()
        if max_decode_tokens:
            for _ in range(rng.randrange(1, max_decode_tokens)):
                request.append_output_token_ids(rng.randrange(50_000))
                assert manager.allocate_slots(request, 1) is not None
                request.num_computed_tokens += 1
                manager.new_step_starts()
            histories[session] = list(request.all_token_ids)
        manager.free(request)
    return out


# Block-aligned layouts the tracker supports: (sliding_window,
# num_attn_groups, distinct_attn).
SUPPORTED_LAYOUTS = [
    (None, 1, False),
    (None, 2, False),
    (2 * MANAGER_BLOCK_SIZE, 1, False),
    (3 * MANAGER_BLOCK_SIZE + 5, 2, False),
]


def assert_never_frees_an_entry_that_could_hit(
    seed: int,
    chunk_blocks: int,
    max_decode_tokens: int = 0,
    **layout,
) -> list[int]:
    """Without memory pressure LRU never evicts, so every entry the tracker
    frees is one LRU would have kept: if any of them could serve a hit, a
    later request would hit less (or find another junction) than with the
    flag off. `layout` goes to `make_manager`. Returns the tracker's
    freed counts."""
    off = make_manager(20_000, free_dead=False, enable_kv_cache_events=True, **layout)
    on = make_manager(20_000, free_dead=True, enable_kv_cache_events=True, **layout)
    trace_off = _chunked_trace(
        off, seed, chunk_blocks, max_decode_tokens=max_decode_tokens
    )
    assert not any(isinstance(e, BlockRemoved) for e in off.take_events())
    trace_on = _chunked_trace(
        on, seed, chunk_blocks, max_decode_tokens=max_decode_tokens
    )
    assert trace_on == trace_off
    # Sanity: the workload hits and branches.
    assert sum(hit for hit, _ in trace_off) > 0
    assert any(boundary for _, boundary in trace_off)
    assert on.dead_tracker is not None
    return on.dead_tracker.num_freed


@pytest.mark.parametrize(
    "sliding_window,num_attn_groups,distinct_attn", SUPPORTED_LAYOUTS
)
def test_never_frees_an_entry_that_could_hit(
    sliding_window, num_attn_groups, distinct_attn
):
    freed = assert_never_frees_an_entry_that_could_hit(
        1,
        3,
        sliding_window=sliding_window,
        num_attn_groups=num_attn_groups,
        distinct_attn=distinct_attn,
    )
    # The tracker had dead entries to free (attention past the last state;
    # window blocks).
    assert freed[0] > 0
    assert (freed[2] > 0) == (sliding_window is not None)


# ---- review fixes ----------------------------------------------------------


def test_lazy_freeing_keeps_hits_a_connector_could_complete():
    """Dead entries stay cached until LRU needs their blocks, so without
    memory pressure the full-attention-only hit a KV connector is offered
    (it could load the missing state) is the same as with the flag off."""
    off = make_manager(20_000, free_dead=False)
    on = make_manager(20_000, free_dead=True)
    assert _chunked_trace(on, 1, connector_lookup=True) == _chunked_trace(
        off, 1, connector_lookup=True
    )


def test_not_attached_when_a_connector_completes_hybrid_hits():
    manager = make_manager(64, free_dead=True, kv_connector_completes_hybrid_hits=True)
    assert manager.dead_tracker is None and manager.block_pool.dead_tracker is None
    off = make_manager(20_000, free_dead=False)
    on = make_manager(20_000, free_dead=True, kv_connector_completes_hybrid_hits=True)
    assert _chunked_trace(on, 1, connector_lookup=True) == _chunked_trace(
        off, 1, connector_lookup=True
    )


@pytest.mark.parametrize(
    "divergent,role,completes",
    [
        (True, "kv_consumer", True),
        (True, "kv_both", True),
        # A producer gets no external tokens: it falls back to the
        # reconciled hybrid hit.
        (True, "kv_producer", False),
        (False, "kv_consumer", False),
    ],
)
def test_connector_completes_hybrid_hits(divergent, role, completes):
    from vllm.config import KVTransferConfig
    from vllm.v1.core.sched.scheduler import connector_completes_hybrid_hits

    connector = SimpleNamespace(supports_divergent_local_hybrid_hits=divergent)
    config = KVTransferConfig(kv_connector="NixlConnector", kv_role=role)
    assert connector_completes_hybrid_hits(connector, config) == completes
    assert not connector_completes_hybrid_hits(None, None)


def _hold_chain_and_lose_block(pool, tracker, request, lost: int):
    """A running request holds six attention blocks and a state at 4; a KV
    connector reports attention block `lost` invalid."""
    attn = pool.get_new_blocks(6)
    pool.cache_full_blocks(request, attn, 0, 6, BLOCK_SIZE, ATTN)
    state = cache_state(pool, request, 4)
    tracker.drain()
    pool.evict_blocks({attn[lost].block_id})
    tracker.drain()
    return attn, state


def test_freed_counts_are_logged(monkeypatch):
    import vllm.v1.core.dead_entry_tracker as module

    lines = []
    monkeypatch.setattr(module, "_LOG_INTERVAL_S", 0.0)
    monkeypatch.setattr(
        module.logger, "info", lambda msg, *args: lines.append(msg % args)
    )
    pool, tracker = make_pool()
    request = make_request("a", list(range(6 * BLOCK_SIZE)))
    run(pool, tracker, request, 6, state_at=[3])
    assert lines == [
        (
            "Queued dead prefix-cache entries for eviction so far: 2 attention "
            "blocks, 0 Mamba states, 0 sliding-window blocks; freed 0 duplicate "
            "copies."
        )
    ]
    # Nothing new freed: no new line.
    tracker.drain()
    assert len(lines) == 1


def test_every_entry_point_is_a_safe_point(monkeypatch):
    """Lookups free what was recorded before them; mutations free what they
    recorded."""
    manager = make_manager(64, free_dead=True)
    calls = []
    monkeypatch.setattr(manager.dead_tracker, "drain", lambda: calls.append(1))
    request = make_request("a", tokens(1, 3), MANAGER_BLOCK_SIZE)
    blocks, num_hit, _ = manager.get_computed_blocks(request)
    manager.get_computed_blocks_for_connector(request)
    assert manager.allocate_slots(request, request.num_tokens, 0, blocks) is not None
    request.num_computed_tokens = request.num_tokens
    manager.evict_blocks(set())
    manager.free(request)
    assert len(calls) == 5


def test_declines_attention_only_models_with_a_dspark_drafter(monkeypatch):
    """MiniMax-M3.1 with its DSpark draft: full attention plus the drafter's
    sliding-window cache, and no Mamba or plain sliding-window group. Every
    cached attention prefix can serve a hit, and the drafter's cache is not
    modelled, so the tracker stays off and says why."""
    import vllm.v1.core.kv_cache_coordinator as coordinator_module
    from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager

    lines: list[str] = []
    monkeypatch.setattr(
        coordinator_module.logger,
        "warning",
        lambda msg, *args: lines.append(msg % args),
    )
    attn = AttentionSpec(
        block_size=MANAGER_BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["attn"], full_layer(attn)),
            new_kv_cache_group(
                ["draft"],
                DFlashSlidingWindowManager.layer_config(
                    attn,
                    sliding_window=4 * MANAGER_BLOCK_SIZE,
                    num_speculative_tokens=3,
                ),
            ),
        ],
    )
    manager = KVCacheManager(
        config,
        max_model_len=8192,
        scheduler_block_size=MANAGER_BLOCK_SIZE,
        hash_block_size=MANAGER_BLOCK_SIZE,
        enable_caching=True,
        free_dead_prefix_entries=True,
    )
    assert manager.dead_tracker is None and manager.block_pool.dead_tracker is None
    [line] = [line for line in lines if "free_dead_prefix_entries" in line]
    assert "no Mamba or sliding-window groups" in line
    assert "DFlashSlidingWindowManager" in line


# ---- what the managers declare a hit reads --------------------------------


class _AttentionWithSinks(FullAttentionManager):
    """A new full-attention variant that has not said how it hits."""


class _StateWithLookback(MambaManager):
    """A Mamba variant whose hit could read more than the state at it."""


def _with_manager(config: KVCacheConfig, group_id: int, manager_config):
    groups = list(config.kv_cache_groups)
    groups[group_id] = replace(groups[group_id], manager_config=manager_config)
    return replace(config, kv_cache_groups=groups)


def _gated_manager(config: KVCacheConfig) -> KVCacheManager:
    return KVCacheManager(
        config,
        max_model_len=8192,
        scheduler_block_size=MANAGER_BLOCK_SIZE,
        hash_block_size=MANAGER_BLOCK_SIZE,
        enable_caching=True,
        free_dead_prefix_entries=True,
    )


@pytest.mark.parametrize(
    "group_id,manager_config",
    [
        (ATTN_GROUP, _AttentionWithSinks.config()),
        (0, _StateWithLookback.config(enable_prefix_caching=True)),
    ],
)
def test_undeclared_manager_subclass_is_declined(monkeypatch, group_id, manager_config):
    """A subclass does not inherit its parent's hit shape: it may hit
    differently, so the tracker stays off and names it."""
    import vllm.v1.core.kv_cache_coordinator as coordinator_module

    lines: list[str] = []
    monkeypatch.setattr(
        coordinator_module.logger,
        "warning",
        lambda msg, *args: lines.append(msg % args),
    )
    config = _with_manager(hybrid_config(64), group_id, manager_config)
    assert manager_config.manager_cls.prefix_hit_reads(manager_config) is None
    manager = _gated_manager(config)
    assert manager.dead_tracker is None and manager.block_pool.dead_tracker is None
    [line] = [line for line in lines if "free_dead_prefix_entries" in line]
    assert manager_config.manager_cls.__name__ in line


def test_subclass_that_declares_its_hit_shape_is_tracked():
    class Declared(_AttentionWithSinks):
        @classmethod
        def prefix_hit_reads(cls, config):
            return PrefixHitReads("prefix")

    config = _with_manager(hybrid_config(64), ATTN_GROUP, Declared.config())
    manager = _gated_manager(config)
    assert manager.dead_tracker is not None
    assert manager.dead_tracker.attn == (ATTN_GROUP,)


@pytest.mark.parametrize("extra_retained_tokens", [0, 20])
def test_window_comes_from_the_declared_reach(extra_retained_tokens):
    """The hit window is the group's `sliding_window_reach` without the
    tokens retained only for re-prefill, in blocks: what
    `find_longest_cache_hit` checks."""
    sliding_window = 2 * MANAGER_BLOCK_SIZE + 5
    swa_group = ATTN_GROUP + 1
    config = _with_manager(
        hybrid_config(64, sliding_window=sliding_window),
        swa_group,
        SlidingWindowManager.config(
            sliding_window=sliding_window, extra_retained_tokens=extra_retained_tokens
        ),
    )
    group = config.kv_cache_groups[swa_group]
    assert group.sliding_window_reach == sliding_window - 1 + extra_retained_tokens
    manager = _gated_manager(config)
    assert manager.dead_tracker is not None
    window = group.sliding_window_reach - extra_retained_tokens
    assert manager.dead_tracker.swa_window_blocks == {
        swa_group: cdiv(window, MANAGER_BLOCK_SIZE)
    }


# ---- full attention and sliding window, no Mamba ---------------------------
# The windows are the state: a position is usable once every window ending at
# it is complete.


def make_swa_only_pool(window_blocks: int, num_blocks: int = 96):
    pool = BlockPool(
        num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=BLOCK_SIZE
    )
    tracker = DeadEntryTracker(pool, ATTN, (), {SWA: window_blocks})
    pool.dead_tracker = tracker
    return pool, tracker


def _swa_only_run(window_blocks: int, num_blocks: int, swa_at: list[int]):
    """Cache `num_blocks` attention blocks and the window blocks at
    `swa_at` (what sparse retention keeps), then release them."""
    pool, tracker = make_swa_only_pool(window_blocks)
    request = make_request("a", list(range(num_blocks * BLOCK_SIZE)))
    attn = cache_chain(pool, request, num_blocks, ATTN)
    swa = {i: cache_state(pool, request, i, SWA) for i in swa_at}
    pool.free_blocks(reversed(attn))
    pool.free_blocks(swa.values())
    tracker.drain()
    return pool, tracker, request, swa


def _swa_only_manager(num_blocks: int, free_dead: bool, **kwargs) -> KVCacheManager:
    return make_manager(
        num_blocks,
        free_dead=free_dead,
        num_state_groups=0,
        sliding_window=kwargs.pop("sliding_window", 2 * MANAGER_BLOCK_SIZE),
        **kwargs,
    )


def test_swa_only_layout_attaches_the_tracker():
    manager = _swa_only_manager(64, free_dead=True, retention=0)
    tracker = manager.dead_tracker
    assert tracker is not None and manager.block_pool.dead_tracker is tracker
    assert tracker.attn == (0,) and tracker.states == ()
    assert tracker.swa_window_blocks == {1: 2}
    # The connector check is about loading a missing Mamba state.
    manager = _swa_only_manager(
        64, free_dead=True, retention=0, kv_connector_completes_hybrid_hits=True
    )
    assert manager.dead_tracker is not None
    # Dense retention keeps every window: not tracked.
    manager = _swa_only_manager(64, free_dead=True, retention=None)
    assert manager.dead_tracker is None and manager.block_pool.dead_tracker is None


# (sliding_window, retention, num_attn_groups): sparse retention (main's
# default) and periodic windows.
SWA_ONLY_LAYOUTS = [
    (2 * MANAGER_BLOCK_SIZE, 0, 1),
    (3 * MANAGER_BLOCK_SIZE + 5, 0, 2),
    (2 * MANAGER_BLOCK_SIZE, 4 * MANAGER_BLOCK_SIZE, 1),
]


@pytest.mark.parametrize("sliding_window,retention,num_attn_groups", SWA_ONLY_LAYOUTS)
def test_swa_only_never_frees_an_entry_that_could_hit(
    sliding_window, retention, num_attn_groups
):
    freed = assert_never_frees_an_entry_that_could_hit(
        1,
        3,
        max_decode_tokens=3 * MANAGER_BLOCK_SIZE,
        num_state_groups=0,
        sliding_window=sliding_window,
        retention=retention,
        num_attn_groups=num_attn_groups,
    )
    # Decode attention past the last kept window.
    assert freed[0] > 0 and freed[1] == 0


def test_swa_only_flag_changes_runs_under_pressure():
    """Under memory pressure the tracker frees dead entries, so runs differ."""
    off = _swa_only_manager(48, free_dead=False, retention=0)
    on = _swa_only_manager(48, free_dead=True, retention=0)
    assert _trace(on, seed=0) != _trace(off, seed=0)
    assert on.dead_tracker is not None and sum(on.dead_tracker.num_freed) > 0


# ---- duplicate copies ------------------------------------------------------
# Two requests that compute the same blocks (neither hit the other) cache two
# copies of each entry; a hit takes any copy, so one is redundant.


def _copies(pool, request, group=ATTN):
    return [
        len(pool.cached_blocks_for(make_block_hash_with_group_id(h, group)))
        for h in request.block_hashes[:4]
    ]


def test_duplicate_released_while_another_copy_is_held_is_freed():
    pool, tracker = make_pool()
    a = make_request("a", list(range(4 * BLOCK_SIZE)))
    b = make_request("b", list(range(4 * BLOCK_SIZE)))
    attn_a = cache_chain(pool, a, 4, ATTN)
    attn_b = cache_chain(pool, b, 4, ATTN)
    state = cache_state(pool, b, 3)
    assert _copies(pool, a) == [2] * 4
    pool.new_step_starts()  # both copies hold contents now
    pool.free_blocks(reversed(attn_a))
    tracker.drain()
    # b still holds its copies: a's go to the front of the free queue.
    assert _copies(pool, a) == [1] * 4
    assert tracker.num_duplicates_freed == 4
    assert set(free_queue_head(pool, 4)) == {blk.block_id for blk in attn_a}
    pool.free_blocks(reversed(attn_b))
    pool.free_blocks([state])
    tracker.drain()
    assert _copies(pool, b) == [1] * 4
    assert tracker.num_duplicates_freed == 4


def test_newest_idle_copy_is_kept():
    """Both copies idle: the one released last stays, the older one goes,
    unless its contents are not written yet (cached in this step)."""
    pool, tracker = make_pool()
    a = make_request("a", list(range(4 * BLOCK_SIZE)))
    b = make_request("b", list(range(4 * BLOCK_SIZE)))
    attn_a = cache_chain(pool, a, 4, ATTN)
    state_a = cache_state(pool, a, 3)
    pool.free_blocks(reversed(attn_a))
    pool.free_blocks([state_a])
    tracker.drain()
    attn_b = cache_chain(pool, b, 4, ATTN)
    pool.new_step_starts()  # b's forward ran: its copies hold contents
    pool.free_blocks(reversed(attn_b))
    tracker.drain()
    kept = {
        pool.cached_blocks_for(make_block_hash_with_group_id(h, ATTN))[0].block_id
        for h in b.block_hashes[:4]
    }
    assert kept == {blk.block_id for blk in attn_b}
    assert tracker.num_duplicates_freed == 4
    assert cached(pool, a, 3, STATE)


@pytest.mark.parametrize("layout", ["mamba", "swa"])
def test_duplicate_copies_are_freed_without_changing_hits(layout):
    """With no memory pressure, freeing duplicate copies changes no hit or
    junction, and the workload does create duplicates."""
    if layout == "mamba":
        kwargs = {}
    else:
        kwargs = dict(
            num_state_groups=0, sliding_window=2 * MANAGER_BLOCK_SIZE, retention=0
        )
    assert_never_frees_an_entry_that_could_hit(
        1, 3, max_decode_tokens=3 * MANAGER_BLOCK_SIZE, **kwargs
    )
    on = make_manager(20_000, free_dead=True, **kwargs)
    _chunked_trace(on, 1, 3, max_decode_tokens=3 * MANAGER_BLOCK_SIZE)
    assert on.dead_tracker is not None and on.dead_tracker.num_duplicates_freed > 0


def test_unwritten_copy_is_the_one_freed():
    """A copy cached in this step and released before its forward ran holds
    no contents yet, so the older copy stays."""
    pool, tracker = make_pool()
    a = make_request("a", list(range(4 * BLOCK_SIZE)))
    b = make_request("b", list(range(4 * BLOCK_SIZE)))
    attn_a = cache_chain(pool, a, 4, ATTN)
    state_a = cache_state(pool, a, 3)
    pool.free_blocks(reversed(attn_a))
    pool.free_blocks([state_a])
    pool.new_step_starts()
    attn_b = cache_chain(pool, b, 4, ATTN)
    pool.free_blocks(reversed(attn_b))
    tracker.drain()
    kept = {
        pool.cached_blocks_for(make_block_hash_with_group_id(h, ATTN))[0].block_id
        for h in a.block_hashes[:4]
    }
    assert kept == {blk.block_id for blk in attn_a}
    assert tracker.num_duplicates_freed == 4


def test_held_copy_without_contents_is_not_trusted():
    """The copy a request holds was cached for a step that has not run (it can
    still be uncached, e.g. by a preemption): the released written copy stays."""
    pool, tracker = make_pool()
    a = make_request("a", list(range(4 * BLOCK_SIZE)))
    b = make_request("b", list(range(4 * BLOCK_SIZE)))
    attn_a = cache_chain(pool, a, 4, ATTN)
    state_a = cache_state(pool, a, 3)
    pool.new_step_starts()
    cache_chain(pool, b, 4, ATTN)  # held, not written yet
    pool.free_blocks(reversed(attn_a))
    pool.free_blocks([state_a])
    tracker.drain()
    assert _copies(pool, a) == [2] * 4
    assert tracker.num_duplicates_freed == 0


# ---- per-position nodes, lazy freeing ----------------------------------------
# One node per usable position; dead entries stay cached but are evicted first.


def queued(pool, tracker, request, idx, group):
    key = make_block_hash_with_group_id(request.block_hashes[idx], group)
    blocks = pool.cached_blocks_for(key)
    assert blocks, "entry is not cached"
    return all(tracker.is_queued(b) for b in blocks)


def test_attention_past_the_last_state_is_queued_at_release():
    """Blocks 4 and 5 have no state at or below them: they stay cached but
    move right behind the never-cached blocks, ahead of every other cached
    block."""
    pool, tracker = make_pool()
    request = make_request("a", list(range(6 * BLOCK_SIZE)))
    attn, _ = run(pool, tracker, request, 6, state_at=[3])
    assert all(cached(pool, request, i, ATTN) for i in range(6))
    assert [queued(pool, tracker, request, i, ATTN) for i in range(6)] == [
        False
    ] * 4 + [True] * 2
    free_list = pool.free_block_queue.get_all_free_blocks()
    first = next(i for i, b in enumerate(free_list) if b.block_hash is not None)
    assert {b.block_id for b in free_list[first : first + 2]} == {
        attn[4].block_id,
        attn[5].block_id,
    }
    assert tracker.num_freed == [2, 0, 0]
    tracker.check()


def test_one_node_per_usable_position():
    pool, tracker = make_pool()
    request = make_request("a", list(range(4 * BLOCK_SIZE)))
    run(pool, tracker, request, 4, state_at=[1, 3])
    hashes = request.block_hashes
    assert set(tracker.nodes) == {hashes[1], hashes[3]}
    first, second = tracker.nodes[hashes[1]], tracker.nodes[hashes[3]]
    assert first.parent is None and second.parent is first
    assert len(first.delta) == 2 and len(second.delta) == 2
    tracker.check()


def test_losing_the_deeper_state_queues_only_its_delta():
    pool, tracker = make_pool()
    request = make_request("a", list(range(4 * BLOCK_SIZE)))
    _, states = run(pool, tracker, request, 4, state_at=[1, 3])
    pool.evict_blocks({states[1].block_id})
    tracker.drain()
    assert [queued(pool, tracker, request, i, ATTN) for i in range(4)] == [
        False,
        False,
        True,
        True,
    ]
    assert set(tracker.nodes) == {request.block_hashes[1]}
    pool.evict_blocks({states[0].block_id})
    tracker.drain()
    assert all(queued(pool, tracker, request, i, ATTN) for i in range(4))
    assert not tracker.nodes
    tracker.check()


def test_unusable_node_with_a_child_keeps_its_prefix():
    """The state at 1 goes, but the position at 3 still needs blocks 0-1."""
    pool, tracker = make_pool()
    request = make_request("a", list(range(4 * BLOCK_SIZE)))
    _, states = run(pool, tracker, request, 4, state_at=[1, 3])
    pool.evict_blocks({states[0].block_id})
    tracker.drain()
    assert not any(queued(pool, tracker, request, i, ATTN) for i in range(4))
    assert not tracker.nodes[request.block_hashes[1]].usable
    pool.evict_blocks({states[1].block_id})
    tracker.drain()
    assert all(queued(pool, tracker, request, i, ATTN) for i in range(4))
    assert not tracker.nodes
    tracker.check()


def test_losing_an_attention_block_kills_the_nodes_below():
    pool, tracker = make_pool()
    request = make_request("a", list(range(4 * BLOCK_SIZE)))
    attn, states = run(pool, tracker, request, 4, state_at=[1, 3])
    pool.evict_blocks({attn[1].block_id})
    tracker.drain()
    assert not tracker.nodes
    assert all(queued(pool, tracker, request, i, ATTN) for i in (0, 2, 3))
    assert all(tracker.is_queued(s) for s in states)
    tracker.check()


def test_entry_needed_again_returns_to_lru_order():
    """A chain queued as dead becomes needed when a state is cached at its
    end: its blocks go back to the end of the free queue."""
    pool, tracker = make_pool()
    request = make_request("a", list(range(4 * BLOCK_SIZE)))
    attn, _ = run(pool, tracker, request, 4, state_at=[])
    assert all(queued(pool, tracker, request, i, ATTN) for i in range(4))
    cache_state(pool, request, 3)
    tracker.drain()
    assert not any(queued(pool, tracker, request, i, ATTN) for i in range(4))
    assert tracker.num_requeued == 4
    free_list = pool.free_block_queue.get_all_free_blocks()
    assert {b.block_id for b in free_list[-4:]} == {b.block_id for b in attn}
    tracker.check()


def test_blocks_in_use_are_queued_only_when_released():
    pool, tracker = make_pool()
    request = make_request("a", list(range(4 * BLOCK_SIZE)))
    attn = cache_chain(pool, request, 4, ATTN)
    tracker.drain()
    assert not any(tracker.is_queued(b) for b in attn)
    pool.free_blocks(reversed(attn))
    tracker.drain()
    assert all(tracker.is_queued(b) for b in attn)


def test_window_blocks_outside_every_window_are_queued():
    """Mamba plus a two-block window: the position at 3 needs window blocks
    2-3; the others are dead. Losing window block 2 kills the position."""
    pool, tracker = make_swa_pool(2)
    request = make_request("a", list(range(6 * BLOCK_SIZE)))
    attn = cache_chain(pool, request, 6, ATTN)
    swa = cache_chain(pool, request, 6, SWA)
    state = cache_state(pool, request, 3)
    pool.free_blocks(reversed(attn))
    pool.free_blocks(reversed(swa))
    pool.free_blocks([state])
    tracker.drain()
    assert [tracker.is_queued(b) for b in swa] == [True, True, False, False, True, True]
    assert [tracker.is_queued(b) for b in attn] == [False] * 4 + [True] * 2
    pool.evict_blocks({swa[2].block_id})
    tracker.drain()
    rest = [*attn, state, *(swa[i] for i in (0, 1, 3, 4, 5))]
    assert all(tracker.is_queued(b) for b in rest)
    assert not tracker.nodes
    tracker.check()


def test_several_attention_groups():
    """Attention layers can span several groups: losing one group's block
    kills the positions below it."""
    other = 3
    pool = BlockPool(num_gpu_blocks=64, enable_caching=True, hash_block_size=BLOCK_SIZE)
    tracker = DeadEntryTracker(pool, (ATTN, other), (STATE,))
    pool.dead_tracker = tracker
    request = make_request("a", list(range(4 * BLOCK_SIZE)))
    attn = {g: cache_chain(pool, request, 4, g) for g in (ATTN, other)}
    state = cache_state(pool, request, 3)
    for blocks in attn.values():
        pool.free_blocks(reversed(blocks))
    pool.free_blocks([state])
    tracker.drain()
    assert not any(tracker.is_queued(b) for bs in attn.values() for b in bs)
    pool.evict_blocks({attn[other][2].block_id})
    tracker.drain()
    assert all(tracker.is_queued(b) for b in attn[ATTN])
    assert tracker.is_queued(state)
    assert not tracker.nodes
    tracker.check()


def test_reset_prefix_cache_resets_the_tracker():
    pool, tracker = make_pool()
    request = make_request("a", list(range(4 * BLOCK_SIZE)))
    run(pool, tracker, request, 4, state_at=[3])
    assert tracker.nodes
    assert pool.reset_prefix_cache()
    assert pool.dead_tracker is not None
    assert not pool.dead_tracker.nodes and not pool.dead_tracker.users


def test_swa_only_attention_past_the_last_window_is_queued():
    """Without Mamba the window is the state: a window of two blocks kept at
    blocks 2-3 makes 3 usable, so attention blocks 4-5 are dead."""
    pool, tracker, request, _ = _swa_only_run(2, 6, [2, 3])
    assert all(cached(pool, request, i, ATTN) for i in range(6))
    assert [queued(pool, tracker, request, i, ATTN) for i in range(6)] == [
        False
    ] * 4 + [True] * 2
    assert tracker.num_freed == [2, 0, 0]
    tracker.check()


def test_swa_only_incomplete_window_is_queued():
    pool, tracker, request, _ = _swa_only_run(2, 4, [3])
    assert not tracker.nodes
    assert all(queued(pool, tracker, request, i, ATTN) for i in range(4))
    assert queued(pool, tracker, request, 3, SWA)


def test_swa_only_losing_a_window_block_queues_the_prefix():
    pool, tracker, request, swa = _swa_only_run(2, 6, [2, 3])
    pool.evict_blocks({swa[2].block_id})
    tracker.drain()
    assert not tracker.nodes
    assert all(queued(pool, tracker, request, i, ATTN) for i in range(6))
    tracker.check()


def test_swa_only_window_from_another_request():
    """Windows are matched by hash: B caches window block 0 of A's prefix, A
    caches block 1, so position 1 is usable and blocks 0-1 are kept."""
    pool, tracker = make_swa_only_pool(2)
    a = make_request("a", list(range(4 * BLOCK_SIZE)))
    b = make_request("b", list(range(BLOCK_SIZE)) + [-1] * BLOCK_SIZE)
    attn = cache_chain(pool, a, 4, ATTN)
    window = [cache_state(pool, b, 0, SWA), cache_state(pool, a, 1, SWA)]
    pool.free_blocks(reversed(attn))
    pool.free_blocks(window)
    tracker.drain()
    assert [tracker.is_queued(blk) for blk in attn] == [False, False, True, True]
    assert not any(tracker.is_queued(blk) for blk in window)
    tracker.check()
