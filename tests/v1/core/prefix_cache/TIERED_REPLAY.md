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
.venv/bin/python -m "$replay" --grid --mode sync --lookup-order parallel > syncpar.jsonl
for order in parallel serial; do
    .venv/bin/python -m "$replay" --grid --lookup-order "$order" > "$order.jsonl"
    .venv/bin/python -m "$replay" --grid --lookup-order "$order" --empty --write-back > "write-$order.jsonl"
done
.venv/bin/python -m pytest -q tests/v1/core/prefix_cache/test_tiered_replay.py
```

## Matching and transfer

The store exposes three operations. Each returns a future.

- `lookup(keys)` reports the subset of group-scoped hashes present at submission.
- `get(destinations)` copies the requested keys into their assigned block IDs.
- `put(sources)` saves the keys from their assigned block IDs.

The store has no knowledge of the attention type, context window or checkpoint
boundary. Core uses the same matching helpers for both lookup orders.

1. Parallel lookup starts on arrival with all candidate keys. Serial lookup
   waits for the HBM radix walk and probes missing keys beyond the local hit.
   The async replay defaults to parallel and synchronous staging to serial.
2. Core combines the result with the current HBM blocks, preferring local
   copies. It extends full attention forward until the first gap. From there
   it scans backward for a boundary where all windows and recurrent states
   match. A shorter boundary can require rechecking an earlier group.
3. The async scheduler reserves the suffix and puts the request in
   `WAITING_FOR_REMOTE_KVS`. Other requests can run. Overlapping transfers
   share outstanding reads and keep separate destinations. Local sources
   in the suffix are checked after allocation and copied at submission.
4. A lookup error leaves the local hit intact. A failed get or loss of a local
   source during allocation discards the entire load. That request restarts
   from token zero. An aborted load retains its destinations until completion.
5. With `--write-back`, the connector saves snapshots on request completion.
   V1 holds active blocks and the planner pins earlier checkpoints until
   the put finishes. A failed put releases the holds and drops the write.

Store delays count virtual scheduler steps, including empty steps. The worker
uses a synchronous model execution loop. The sync control stages missing
blocks before admission. The async path reserves a contiguous suffix and may
copy local blocks. These choices affect eviction.

## Workload and results

Each scenario has 12 sessions of eight turns in batches of four. Linear
sessions extend the previous answer. Shared sessions also share 96 initial
tokens and sometimes fork from an older turn. The seeded store contains the
first 160 tokens of each session and the necessary state at that boundary.
The seeded runs disable writes. Write-back runs start with an empty store
and can reuse generated tokens. Each layout has full attention plus Mamba,
a two-block sliding window, or both.

The grid uses seeds 0 through 4 for all layouts and budgets of 160, 320 and
640 blocks. Seeds 5 through 24 repeat three pairs (window at 160, Mamba at
320, mixed at 640). Each JSON line records a scenario. The token hit rate is
the sum of `nhits` divided by the sum of `queries`. A hit is counted once,
when the request first enters model execution after any transfer and recovery.

| Mode | Token hit rate | Keys queried | Scheduled tokens | Preemptions |
| --- | ---: | ---: | ---: | ---: |
| Local | 54.501% | 0 | 3,898,408 | 63 |
| Async, empty store | 54.501% | 1,098,335 | 3,898,408 | 63 |
| Sync, seeded, serial | 62.183% | 632,335 | 3,302,576 | 38 |
| Sync, seeded, parallel | 62.183% | 1,292,516 | 3,302,576 | 38 |
| Async, seeded, serial | 68.359% | 452,107 | 2,828,170 | 65 |
| Async, seeded, parallel | 68.474% | 1,098,335 | 2,819,352 | 66 |
| Async, write-back, serial | 80.192% | 432,253 | 1,920,831 | 40 |
| Async, write-back, parallel | 80.983% | 1,098,335 | 1,860,637 | 43 |

The grid covers 20,160 requests per mode. The empty store reproduced every
local hit. The two synchronous orders also agreed on every request. Serial
lookup can miss an opportunity if an HBM block disappears while a query is
pending and its key was omitted. With async seeded lookup the two orders
differed on 214 requests. Allocation displaced local sources in 46 of 8,290
serial loads and 121 of 8,505 parallel loads. Both runs recovered by
recomputing from zero. Key counts measure the size of lookup batches.
They cannot predict latency for a particular store.
