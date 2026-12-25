# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-free replay of local, synchronous, or async tiered snapshot matching."""

import argparse
import json
import random
from functools import lru_cache

from tests.config_utils import create_test_vllm_config
from tests.v1.core.prefix_cache.sim_connector import Commands, ReplayStore, SimConnector
from tests.v1.core.test_prefix_caching import (
    _make_hybrid_kv_cache_config,
    init_none_hash,
    make_request,
    sha256,
)
from tests.v1.worker.kv_cache_sim import KVCacheSimWorker
from vllm import SamplingParams
from vllm.config import CacheConfig, KVTransferConfig, SchedulerConfig
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.tiered_snapshot import SnapshotStorePlanner
from vllm.v1.structured_output import StructuredOutputManager

LAYOUTS = {
    "mamba": ["full", "mamba"],
    "swa": ["full", "sliding_window"],
    "mixed": ["full", "sliding_window", "mamba"],
}


@lru_cache
def config(mode, lookup_steps, load_steps, budget, parallel, write_back):
    transfer = None
    if mode == "async":
        transfer = KVTransferConfig(
            kv_connector="SimConnector",
            kv_connector_module_path=SimConnector.__module__,
            kv_role="kv_both" if write_back else "kv_consumer",
            kv_load_failure_policy="recompute",
            kv_connector_extra_config=dict(
                lookup_steps=lookup_steps,
                load_steps=load_steps,
                parallel=parallel,
                write_back=write_back,
            ),
        )
    cfg = create_test_vllm_config(
        kv_transfer_config=transfer,
        model_config_kwargs=dict(max_model_len=2048, enforce_eager=True),
        scheduler_config=SchedulerConfig(
            is_encoder_decoder=False,
            max_num_seqs=4,
            max_num_batched_tokens=256,
            max_model_len=2048,
            enable_chunked_prefill=True,
            async_scheduling=False,
            long_prefill_token_threshold=128,
            watermark=0.0,
        ),
        cache_config=CacheConfig(
            block_size=16,
            enable_prefix_caching=True,
            enable_snapshot_cache=True,
        ),
    )

    cfg.cache_config.num_gpu_blocks = budget
    return cfg


def build_scheduler(
    layout,
    budget,
    mode="async",
    lookup_steps=1,
    load_steps=2,
    parallel=True,
    write_back=False,
):
    cfg = config(mode, lookup_steps, load_steps, budget, parallel, write_back)
    kv = _make_hybrid_kv_cache_config(16, budget, LAYOUTS[layout])
    scheduler = Scheduler(
        vllm_config=cfg,
        kv_cache_config=kv,
        block_size=16,
        collect_stats=True,
        structured_output_manager=StructuredOutputManager(cfg),
    )
    manager = scheduler.kv_cache_manager
    assert manager.coordinator.snapshot_cache is not None
    if mode == "async":
        assert isinstance(scheduler.connector, SimConnector)
        store = scheduler.connector.store
    else:
        store = ReplayStore()
        if mode == "sync":
            manager.snapshot_store_planner = SnapshotStorePlanner(
                manager.coordinator, [store], parallel=parallel
            )
    worker = KVCacheSimWorker(cfg, 0, 0, "env://")
    # Only execute_model runs. No device or process group is initialized.
    worker.prefill_lens = {}
    return scheduler, worker, store


def execute_step(scheduler, worker, store):
    so = scheduler.schedule()
    out = worker.execute_model(so)
    if isinstance(so.kv_connector_metadata, Commands):
        out.kv_connector_output = store.advance(so.kv_connector_metadata)
    scheduler.update_from_output(so, out)
    return so


def seed_store(store, req, layout, end=160):
    """Seed one prefix and the window or state required at its end."""
    for gid, kind in enumerate(LAYOUTS[layout]):
        width = {"full": end // 16, "mamba": 1, "sliding_window": 2}[kind]
        for h in req.block_hashes[max(0, end // 16 - width) : end // 16]:
            store.keys.add(make_block_hash_with_group_id(h, gid))


def workload(seed, kind):
    rng = random.Random(seed)
    prior = {}
    for turn in range(8):
        order = list(range(12))
        rng.shuffle(order)
        for i in order:
            num = rng.choice([8, 16, 24, 32])
            if turn == 0:
                prefix = [101] * (96 if kind == "shared" else 0) + [110 + i] * (
                    64 if kind == "shared" else 160
                )
            else:
                prefix = prior[i][-1]
                if kind == "shared" and turn in (3, 6) and i % 2 == 0:
                    prefix = prior[i][-3]
            prompt = prefix + [200 + turn * 12 + i] * rng.choice([16, 31, 48, 65])
            prior.setdefault(i, []).append(prompt + [42] * num)
            yield f"{turn}-{i}", prompt, num


def simulate(
    seed,
    kind,
    layout,
    budget,
    mode="async",
    lookup_steps=1,
    load_steps=2,
    empty=False,
    parallel=True,
    write_back=False,
):
    scheduler, worker, store = build_scheduler(
        layout, budget, mode, lookup_steps, load_steps, parallel, write_back
    )
    hits: dict[str, int] = {}
    steps = work = preempts = 0
    requests = list(workload(seed, kind))
    for j in range(0, len(requests), 4):
        pending = []
        for rid, toks, gen in requests[j : j + 4]:
            req = make_request(
                rid,
                toks,
                16,
                sha256,
                sampling_params=SamplingParams(
                    max_tokens=gen, temperature=0, ignore_eos=True, detokenize=False
                ),
            )
            if not empty and j < 12 and mode != "local":
                seed_store(store, req, layout)
            pending.append(req)
            scheduler.add_request(req)
        while any(not r.is_finished() for r in pending):
            so = execute_step(scheduler, worker, store)
            steps += 1
            assert steps < 15000, (j, steps)
            work += so.total_num_scheduled_tokens
            preempts += len(so.preempted_req_ids or ())
            # Count the first usable hit, including completed async loads.
            # A submitted or failed transfer is not a hit.
            for item in so.scheduled_new_reqs:
                hits.setdefault(item.req_id, item.num_computed_tokens)
        for r, (_, _, n) in zip(pending, requests[j : j + 4]):
            assert list(r.output_token_ids) == [42] * n
    while store.saves:
        execute_step(scheduler, worker, store)
        steps += 1
        assert steps < 15000
    assert len(hits) == len(requests)
    assert not store.pending and not store.reads
    if isinstance(scheduler.connector, SimConnector):
        assert not scheduler.connector.lookups and not scheduler.connector.plans
        assert not scheduler.connector.save_holds
    return dict(
        seed=seed,
        kind=kind,
        layout=layout,
        budget=budget,
        steps=steps,
        work=work,
        preempts=preempts,
        queries=sum(len(p) for _, p, _ in requests),
        nhits=sum(hits.values()),
        hits=hits,
        store=dict(store.stats),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("async", "sync", "local"), default="async")
    parser.add_argument("--lookup-steps", type=int, default=1)
    parser.add_argument("--load-steps", type=int, default=2)
    parser.add_argument("--lookup-order", choices=("parallel", "serial"))
    parser.add_argument(
        "--write-back",
        action="store_true",
        help="Put materialized blocks at request completion",
    )
    parser.add_argument("--empty", action="store_true")
    parser.add_argument("--grid", action="store_true", help="Run all 210 scenarios")
    args = parser.parse_args()
    if args.write_back and args.mode != "async":
        parser.error("--write-back requires async mode")
    if min(args.lookup_steps, args.load_steps) < 0:
        parser.error("step counts must be non-negative")
    init_none_hash(sha256)
    cases = [(0, "shared", "mixed", 160)]
    if args.grid:
        cases = []
        for seed in range(25):
            for kind in ("linear", "shared"):
                pairs = (
                    [(g, b) for g in LAYOUTS for b in (160, 320, 640)]
                    if seed < 5
                    else [("swa", 160), ("mixed", 640), ("mamba", 320)]
                )
                cases.extend((seed, kind, g, b) for g, b in pairs)
    for case in cases:
        print(
            json.dumps(
                simulate(
                    *case,
                    mode=args.mode,
                    lookup_steps=args.lookup_steps,
                    load_steps=args.load_steps,
                    empty=args.empty,
                    parallel=(
                        args.lookup_order
                        or ("parallel" if args.mode == "async" else "serial")
                    )
                    == "parallel",
                    write_back=args.write_back,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
