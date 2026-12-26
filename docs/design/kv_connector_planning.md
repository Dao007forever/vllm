# Proposal for KV store lookup and prefill handoff

**Status** — Design proposal for KV Connector V2. The store example uses the
[CPU prototype](https://github.com/Dao007forever/vllm/pull/29). The handoff
calls below are proposed interfaces. Existing NIXL connectors still use V1.

## Why core can compute the token count

Before allocating blocks, the scheduler needs to know how much of a request
can be supplied externally. V1 asks the connector through
`get_num_new_matched_tokens(request, num_computed_tokens)`. That one question
covers store lookup and peer transfer. For peer transfer, both NIXL modes
already use the local helper
[`_get_remote_prefill_token_count`](https://github.com/Dao007forever/vllm/blob/7887b9f237494627336d4ae36867da6eb524d7c8/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py#L506-L556).
It reads request metadata and applies prefill policy without querying the peer.
The proposal moves that calculation into core.

| Source | Information the backend has | Decision core makes |
| --- | --- | --- |
| KV store | Which keys are present | Find the longest prefix usable across HBM and the store |
| NIXL pull | The prefiller's completed offer, including its actual token count | Validate the offered boundary and subtract the local hit |
| NIXL push | A way to pair the two legs of a request | Agree on a boundary before the transfer and allocate destinations early |

A separate `get_remote_token_count(request)` callback would ask the transport
to repeat information from a pull offer or predict a push boundary using
model policy. In push mode the prefiller may still be computing. A query for
what is ready *now* could return zero even though the decoder should already
register its buffers.

Keep the token count in the handoff metadata. Put the arithmetic in core.
Let `E` be the validated, exclusive end of the prefix the peer will supply and
`L` the usable local prefix length, both measured from the start of the prompt.

```python
external_tokens = max(0, E - L)
```

This is the number of **additional tokens** the scheduler plans for. The cache
managers turn the interval `[L, E)` into a separate block list for each group.
The scheduler can reserve space immediately. It must wait for successful
completion before using the received state.

## Proposed API

P denotes the prefill engine and D the decode engine. The signatures are
pseudocode. Operations return immediately. A future represents completion
and can be implemented with a job ID and a worker completion event.

```text
KVStoreConnector
    lookup(keys)                  -> Future[set[Key]]
    get(destinations)             -> Future[bool]
    put(sources)                  -> Future[bool]

KVHandoffConnector
    recv(offer, destinations)     -> Future[bool]   # pull on D
    register(plan, destinations)  -> Future[bool]   # push on D
    send(plan, sources)           -> Future[bool]   # push on P
```

For a store, a key is a group-scoped prefix hash in the appropriate cache
namespace. Sources and destinations map each key to a block ID in its pool.

For a handoff, the plan identifies the peer, transfer attempt and agreed end. Each side
passes its own block lists with a group ID, first logical block position and
physical block IDs. A pull offer also carries the actual end and source
descriptors. P publishes it through the existing request metadata path and
holds those sources until release. D need not ask P for the length again.

These are the data operations. Both modes also need lifecycle events for
declining an unused offer, cancelling an attempt and releasing buffers.
The transport handles peer discovery, descriptor exchange, leases and I/O.
Core owns matching, prefill policy, allocation and scheduling.

## One prompt in two NIXL modes

Consider a 50-token prompt with 16-token attention blocks, a 16-token
sliding window and Mamba. D has a valid 16-token prefix. Assume both engines
enable Mamba checkpoint backoff with checkpoints every 16 tokens.

1. Mamba requires P to leave at least the last token for D. The latest allowed end is 49.
2. The checkpoint policy selects 48, the last checkpoint at or before 49.
3. D needs `48 - 16 = 32` additional tokens. It will compute tokens 49 and 50
   locally, using one-based token numbers.

With zero-based block indices, core selects the following state. Physical IDs
are illustrative and belong to different engines.

| Group | Required state | P source IDs | D destination IDs |
| --- | --- | --- | --- |
| Full attention | Logical blocks 1 and 2 covering `[16, 48)` | 71, 72 | 11, 12 |
| Sliding window | Logical block 2 covering `[32, 48)` | 82 | 22 |
| Mamba | Recurrent state after 48 tokens, `h(48)` | 93 | 33 |

All three rows represent the same 32-token extension. Adding their block
counts would give the wrong token count. P excludes speculative scratch
blocks. D keeps its existing full-attention block 0.

### Pull when P finishes first

1. P finishes 48 tokens and pins the source blocks. The router forwards
   P's offer with `remote_num_tokens=48`, the transfer ID and the source
   descriptors to D.
2. D validates the offer, looks up its local hit of 16 and allocates the
   destination blocks in the table. While D waits for capacity, its connector
   keeps the source lease alive.
3. D calls `done = handoff.recv(offer, destinations)`. NIXL issues a READ
   for the selected blocks. D parks this request and runs other work.
4. On success D resumes at 48 and computes the two trailing tokens.
   The read-completion notification lets P release its sources.

### Push while P is still computing

1. The router gives both engines the same transfer ID. Both apply the
   agreed prefill policy to the original prompt. P starts computing to 48.
2. D finds its 16-token hit, allocates the same destinations and calls
   `done = handoff.register(plan, destinations)`. The registration carries
   the expected end of 48 and the requested block positions. The future
   stays pending until the write completes and D can use the data.
3. P finishes, verifies its actual end and calls
   `sent = handoff.send(plan, sources)`. The connector pairs the sources
   and registration by attempt ID. Either can arrive first. It validates
   the end and block mapping before issuing a WRITE.
4. P releases its sources when the write is complete. D resumes at 48
   after receiving completion for this attempt and computes the same tail.

The scheduler can use the same sequence in either mode. In this pseudocode,
`plan` is D's validated transfer plan. The connector can reject an invalid
peer or a missing push transfer ID before core allocates blocks.

```python
# Scheduler on D, after checking the local cache and accepting the plan.
extra = max(0, plan.end - local_hit)
if extra == 0:
    close_unused_offer(plan)
else:
    destinations = cache.allocate_for_handoff(plan, local_hit, extra)
    if plan.mode == "pull":
        done = handoff.recv(plan.offer, destinations)
    else:
        done = handoff.register(plan, destinations)
    park_until_complete(request, done)
```

Here `park_until_complete` records a pending request and returns to the
scheduling loop. It never waits on the scheduler thread. An allocation
that must be retried requires a fresh local hit check.

### What if the engines disagree?

The arithmetic only works after core establishes a usable end.

| Situation | Decision |
| --- | --- |
| Pull reports 32 instead of 48 | If all groups can resume at 32, use the actual offer. Transfer 16 tokens beyond D's hit and recompute the last 18. |
| Pull offers only `h(50)` | D needs to process at least token 50. It cannot rewind recurrent state to 49. Decline the offer and prefill locally. |
| Push registers 48 but P produces 32 | Reject the mismatch before writing. Close the registration and fall back to local prefill. Never report 48 tokens ready. |
| D already covers the offered prefix | Transfer zero tokens. Close any outstanding offer so P can release its lease. |
| The peer cannot promise a boundary in advance | Wait for an explicit offer or use pull. Early registration requires a shared policy or an agreed end in request metadata. |

A connector can still report that an offer is unavailable or incompatible.
If only the peer knows how far it got, that fact must cross the wire. A
separate synchronous count query adds no information once the offer carries it.

## Store lookup when neither tier has a complete hit

Take a separate 80-token request with full attention (FA) and Mamba, using
16-token blocks. HBM has FA through 64 and a Mamba state at 32. The store
has only the Mamba state at 64. The last prompt token must be recomputed,
so the last candidate aligned to 16 is 64.

1. **Probe.** In parallel mode, call `pending = store.lookup(keys)` on arrival
   for both groups at 16, 32, 48 and 64. Run the HBM radix walk while the
   query is pending. In serial mode, do the walk first. The reusable hit is
   32, so ask only for the missing Mamba keys at 48 and 64.
2. **Match.** Once the reply is ready, combine it with current HBM
   availability. Extend contiguous FA from 32 to 64. Search backward from
   64 for a boundary all remaining groups accept. Here `h(64)` succeeds
   immediately. If only `h(48)` is available remotely, the search backs
   up to 48. If both are missing, the hit stays at 32.
3. **Load.** Core reserves the suffix and issues
   `done = store.get({mamba_key_64: 33})`. The V1 replay copies two local
   FA blocks into the reserved suffix. Only one state crosses the store
   interface. Other requests can run while this one waits.
4. **Resume.** After the copies succeed, core resumes at 64 and computes
   the remaining 16 prompt tokens.
5. **Save.** With write-back enabled, core selects materialized snapshots,
   pins their holders and calls `saved = store.put(sources)`. It releases
   the pins after the store stops reading, including on failure.

Both orders use the same matcher. Serial lookup reduces the number of keys
probed, but a local block can disappear after its key was omitted. Parallel
lookup can discover a remote copy of that block. Neither order guarantees
that a key will survive until `get`.

## Completion and recovery

- A pending lookup consumes no destination blocks. A lookup error leaves
  the local hit usable. A failed `put` drops the write.
- A failed `get` invalidates the entire attempt. After writes stop, release
  the destinations and retry from token zero with cache reads disabled for
  that request. Other requests retain their cache entries.
- A cancelled or timed-out transfer may still access memory. Keep buffers
  pinned until the backend confirms that access has stopped. Match completion
  to the attempt ID so a late notification cannot complete a retry. A failed
  in-flight handoff follows the same restart rule as a failed `get`.

## Relationship to vLLM

The current [NIXL push flow](nixl_kv_push_connector.md) and
[lease protocol](nixl_kv_cache_lease.md) provide the transfer mechanisms.
This proposal moves the boundary decision into core and makes the expected
end explicit in push registration. It leaves the choice of worker thread
and completion channel independent of the planning API.

Related upstream work covers
[store matching](https://github.com/vllm-project/vllm/pull/73895),
[scheduler-owned handoff planning](https://github.com/vllm-project/vllm/pull/74409),
[shared transfer primitives](https://github.com/vllm-project/vllm/issues/57373)
and [V2 worker communication](https://github.com/vllm-project/vllm/pull/75709).
