# GPU-free tiered snapshot replay

This prototype runs vLLM's V1 scheduler, snapshot tree, KV cache managers and
block pools on CPU. It uses Lucas Wilkinson's fixed-token worker from
`5aeea4470e47`. The worker emits token 42 and the store writes key markers to
simulated destinations. No model weights, CUDA device or Mooncake server are
required. The replay measures cache decisions and scheduling work. It cannot
measure network latency, GPU throughput or KV tensor correctness.

## Run

Use a vLLM CPU test environment with vLLM distribution metadata installed.
From the repository root, run one 96-request scenario or the full comparison.

```bash
export PYTHONPATH=. PYTHONHASHSEED=0 VLLM_TARGET_DEVICE=cpu OMP_NUM_THREADS=1
export VLLM_LOGGING_LEVEL=ERROR VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_NO_USAGE_STATS=1
replay=tests.v1.core.prefix_cache.replay_tiered
.venv/bin/python -m "$replay" --lookup-steps 1 --load-steps 2
.venv/bin/python -m "$replay" --grid --mode local > local.jsonl
.venv/bin/python -m "$replay" --grid --empty > empty.jsonl
.venv/bin/python -m "$replay" --grid --mode sync > sync.jsonl
.venv/bin/python -m "$replay" --grid > async.jsonl
.venv/bin/python -m pytest -q tests/v1/core/prefix_cache/test_tiered_replay.py
```

## What happens during a replay

1. On request arrival, the simulated connector probes one store for scoped
   hashes. The answer reflects the keys present at submission. The scheduler
   sees a pending lookup until the configured number of steps elapses.
2. The core planner combines the answer with the current local prefix and
   checks the context each group needs at a common boundary. The store sees
   only keys and destinations.
3. The scheduler reserves the suffix and puts the request in
   `WAITING_FOR_REMOTE_KVS`. Other requests can run. Overlapping requests
   share outstanding reads and keep separate destinations. Local sources in
   the suffix are checked again after allocation and modeled as copied on
   submission.
4. The worker advances the store every scheduler step, including empty steps.
   A successful receive lets the scheduler cache the blocks on resume. Losing
   a local source during allocation or a store key before completion triggers
   the scheduler's recompute path. An aborted transfer holds its destinations
   until completion.

Transfer delays are virtual scheduler steps. Model execution uses the
synchronous scheduler loop. The synchronous store comparison stages missing
blocks before admission, whereas the async path reserves a contiguous suffix
and may copy local blocks. The two paths have different eviction behavior.

## Workload and results

Each scenario has 12 sessions of eight turns in batches of four. Linear
sessions extend the previous answer. Shared sessions also share 96 initial
tokens and sometimes fork from an older turn. The seeded store contains the
first 160 tokens of each session and the necessary state at that boundary.
The store receives no generated tokens. Each layout has full attention plus
Mamba, a two-block sliding window, or both.

The grid uses seeds 0 through 4 for all layouts and budgets of 160, 320 and
640 blocks. Seeds 5 through 24 repeat three pairs (window at 160, Mamba at
320, mixed at 640). Each JSON line records a scenario. The token hit rate is
the sum of `nhits` divided by the sum of `queries`. A hit is counted once,
when the request first enters model execution after any transfer and recovery.

| Mode | Token hit rate | Scheduled tokens | Preemptions |
| --- | ---: | ---: | ---: |
| Local | 54.501% | 3,898,408 | 63 |
| Async, empty store | 54.501% | 3,898,408 | 63 |
| Sync, seeded | 62.183% | 3,302,576 | 38 |
| Async, seeded | 68.490% | 2,817,939 | 65 |

The grid covers 20,160 requests per mode. The empty store reproduced every
local hit. With the seeded store, async improved on local in all 210 cases.
Compared with synchronous staging, async had more hits in 125 cases, fewer in
five and equal hits in 80. Of 8,500 async loads, 123 lost local sources during
allocation and went through recovery.
