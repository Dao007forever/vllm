# Proposal for KV store lookup and prefill handoff

**Status** — Design proposal for KV Connector V2. The store example uses the
[CPU prototype](https://github.com/Dao007forever/vllm/pull/29). The handoff
calls below are proposed interfaces. Existing NIXL connectors still use V1.

## Proposed API

For a prefill-to-decode transfer, the prefill engine (P) calls `send`
and the decode engine (D) calls `recv` in both push and pull modes.
**Each engine's scheduler builds its own plan.** The connector pairs the
operations and handles the NIXL READ or WRITE. For a transfer of a previous
turn from D back to P, the sender and receiver roles reverse.

```text
KVStoreConnector
    lookup(keys)              -> Future[set[Key]]
    get(destinations)         -> Future[bool]
    put(sources)              -> Future[bool]

KVHandoffConnector
    send(plan, sources)       -> SendHandle
    recv(plan, destinations)  -> RecvHandle

TransferPlan
    transfer_id     # unique to one attempt, shared by P and D
    peer            # route to the peer, optional until the peer is known
    end             # exclusive prompt end, measured from token zero
    metadata        # optional opaque transport data from the peer

SendHandle
    metadata        # serializable source offer for pull, None for push
    completion      # Future[bool], resolves when source access stops

RecvHandle
    completion      # Future[bool], destinations usable on success
```

These are nonblocking data operations. A future can be implemented with
a job ID and a worker completion event. Lifecycle operations such as declining
an offer and cancelling an attempt are described below.

For a store, a key is a group-scoped prefix hash in the appropriate cache
namespace. Sources and destinations map each key to a block ID in its pool.

For a handoff, each engine supplies its own per-group block lists. Each
list carries the group ID, first logical block position and physical block
IDs. The positions let the connector match a suffix on D to a longer list
on P, even when a sliding window skips several blocks.

## Where planning runs

There is no connector `prepare()` call. The two schedulers run their own
parts of the core handoff planner at different points in the request.

| When | Prefill scheduler | Decode scheduler |
| --- | --- | --- |
| On arrival | Choose the target end from the original prompt and model policy, before prefill. | Validate the pull offer or derive the agreed push end. Start lease tracking for a live offer, even if D is queued. |
| Before submitting I/O | Check the actual computed end and pin the available source blocks. | Check the current local hit, compute the missing interval and allocate its destinations. |
| On completion | Release the source hold when the connector confirms access has stopped. | Resume from the accepted end only after the destination data is ready. |

The router supplies a transfer ID and the routing information needed to
reach the peer. A retry gets a fresh ID. A sender can publish a pull offer
before the router selects D. A push receiver needs a route to P so it can
register its destinations. Neither engine needs the other engine's local
plan or cache manager.

Core interprets the token boundary. The connector interprets the transport
metadata, such as remote block descriptors and connection details. The
router forwards that metadata intact. A pull response carries the actual
end alongside the opaque metadata, so core can validate the end without
decoding NIXL descriptors.

### Why a separate token-count callback is redundant

V1 asks `get_num_new_matched_tokens(request, num_computed_tokens)` for
both store hits and peer transfers. For handoffs, the NIXL
[`_get_remote_prefill_token_count` helper](https://github.com/Dao007forever/vllm/blob/7887b9f237494627336d4ae36867da6eb524d7c8/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py#L506-L556)
already combines request metadata with model policy locally.

- **Pull.** P reports its actual end in the offer. Calling
  `get_remote_token_count()` would read the same field again.
- **Push.** P and D agree on a target before P finishes. Asking how much
  is ready now could return zero when D should already post its receive.
- **Unknown end.** If the engines cannot agree in advance, D waits for an
  explicit offer before allocating. The protocol still needs the peer's
  count when only the peer can know it.

D subtracts its own usable prefix length from the validated end. This
calculation belongs in core because only D knows its current cache hit.

## One prompt in two NIXL modes

Consider a 50-token prompt with 16-token attention blocks, a 16-token
sliding window and Mamba. D has a valid 16-token prefix. Assume both engines
enable Mamba checkpoint backoff with checkpoints every 16 tokens.

1. Mamba requires P to leave at least the last token for D. The latest allowed end is 49.
2. The checkpoint policy selects 48, the last checkpoint at or before 49.
3. D needs `48 - 16 = 32` additional tokens. It will compute tokens 49 and 50
   locally, using one-based token numbers.

P can offer all three full-attention blocks. Only D knows it already has
block 0. The table shows the subset D needs, using zero-based logical
positions and illustrative physical IDs.

| Group | Required state | P source IDs | D destination IDs |
| --- | --- | --- | --- |
| Full attention | Logical blocks 1 and 2 covering `[16, 48)` | 71, 72 | 11, 12 |
| Sliding window | Logical block 2 covering `[32, 48)` | 82 | 22 |
| Mamba | Recurrent state after 48 tokens, `h(48)` | 93 | 33 |

All three rows represent the same 32-token extension. Adding their block
counts would give the wrong token count. P excludes speculative scratch
blocks. D keeps its existing full-attention block 0.

### Pull when P finishes first

1. P's scheduler chooses 48. Once P finishes, it verifies the actual end,
   pins its source blocks and calls `tx = handoff.send(send_plan, sources)`.
   The connector starts a source lease and returns the offer descriptors
   in `tx.metadata`. P can respond while `tx.completion` is pending.
2. The router forwards `(transfer_id, remote_num_tokens=48, tx.metadata)`
   and P's route to D. D's scheduler builds its own receive plan with
   `end=48` and the opaque source descriptors. It validates the boundary
   and keeps the lease alive while queued.
3. D finds its 16-token hit, allocates for the 32-token extension and calls
   `rx = handoff.recv(recv_plan, destinations)`. NIXL issues a READ for
   the selected blocks. D parks this request and runs other work.
4. On successful `rx.completion`, D resumes at 48. The read-completion
   notification lets P's connector resolve `tx.completion` and release
   the source hold.

The router must forward the offer as soon as it is available. Waiting for
send completion before forwarding would deadlock because P needs D's READ
to finish the send.

### Push while P is still computing

1. The router starts both legs with the same transfer ID and gives D a
   route to P. Each scheduler derives 48 from the agreed checkpoint policy.
   P starts computing. D can proceed before P produces any KV.
2. D finds its 16-token hit, allocates the same destinations and calls
   `rx = handoff.recv(recv_plan, destinations)`. The connector sends P a
   registration containing the ID, expected end of 48, block positions
   and destination descriptors. Registration leaves `rx.completion` pending.
3. P verifies its actual end, pins its blocks and calls
   `tx = handoff.send(send_plan, sources)`. Here `tx.metadata` is `None`.
   P's connector pairs the posted send and the registration by transfer ID.
   Either can arrive first. It checks the boundary and block mapping before
   issuing a WRITE.
4. After the WRITE, P can release its sources on `tx.completion`. D resumes
   at 48 when its connector reports successful `rx.completion`.

### The same scheduler code in both modes

The following pseudocode runs on separate engines. P supplies the actual
end in its finalized plan. D's plan contains the accepted end, regardless
of whether it came from the router or a shared push policy.

```python
# P, once the planned source blocks are ready and pinned.
tx = handoff.send(send_plan, sources)
hold_until_complete(sources, tx.completion)
if tx.metadata is not None:
    publish_offer(send_plan.transfer_id, send_plan.end, tx.metadata)
```

```python
# D, once the end is known and the local cache has been checked.
extra = max(0, recv_plan.end - local_hit)
if extra == 0:
    decline_handoff(recv_plan)
else:
    destinations = cache.allocate_for_handoff(recv_plan, local_hit, extra)
    rx = handoff.recv(recv_plan, destinations)
    park_until_complete(request, rx.completion)
```

These scheduler helpers record holds and pending requests without blocking.
If allocation must be retried, D rechecks its local hit. The connector
handles READ, registration and WRITE internally.

### What if the engines disagree?

The arithmetic only works after core establishes a usable end.

| Situation | Decision |
| --- | --- |
| Pull reports 32 instead of 48 | If all groups can resume at 32, use the actual offer. Transfer 16 tokens beyond D's hit and recompute the last 18. |
| Pull offers only `h(50)` | D needs to process at least token 50. It cannot rewind recurrent state to 49. Decline the offer and prefill locally. |
| Push registers 48 but P produces 32 | Reject the mismatch before writing. Close the registration and fall back to local prefill. Never report 48 tokens ready. |
| D already covers the offered prefix | Transfer zero tokens. Close any outstanding offer so P can release its lease. |
| The peer cannot promise a boundary in advance | Wait for an explicit offer or use pull. Early registration requires a shared policy or an agreed end in request metadata. |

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

`send` and `recv` cover the data operations. The control channel also carries
lease renewals, declines and cancellations. For a pull offer, D starts
renewal on arrival because the request may queue for longer than the initial
lease. Waiting until `recv` could let P reclaim the source blocks.

- **Before posting.** If D has a full local hit, chooses another source or
  aborts before allocation, `decline_handoff` closes the attempt through the
  control channel. P can release a pull offer or stop waiting for a push
  registration. A decline can arrive before P posts its send. The connector
  must remember that decision for the lifetime of the attempt.
- **After posting.** Request cancellation asks the transport to stop.
  A timeout or a finished request alone does not make the buffers safe to
  reuse. Hold them until the connector confirms that access has stopped.
  A late completion must match the original transfer ID and cannot complete
  a retry. Lease expiry and peer failure require transport-level cleanup.
- **Failed transfer.** Discard the whole attempt on a failed receive or
  store `get`. After writes stop, release the destinations and retry from
  token zero with cache reads disabled for that request. Other requests
  retain their cache entries.
- **Store lookup and save.** A pending lookup consumes no destination
  blocks. A lookup error leaves the local hit usable. A failed `put` drops
  the write.

## Relationship to vLLM

[Upstream PR #74409](https://github.com/vllm-project/vllm/pull/74409) puts
handoff planning in the scheduler behind a V1-compatible backend. This
proposal keeps that division of responsibility and uses the same two data
operations for both transport modes.

| #74409 backend | Proposed equivalent |
| --- | --- |
| `incoming` | On arrival, core uses the offer or agreed push policy. Transport metadata stays opaque. |
| `load` | D posts `recv` for the allocated suffix, or declines an unused attempt. |
| `outgoing` | P posts `send`. Pull exposes an offer before the send completes. |
| `on_events` | Core handles request termination and signals decline or cancellation where needed. The handles separately report transport completion. |

The existing [NIXL push flow](nixl_kv_push_connector.md) and
[lease protocol](nixl_kv_cache_lease.md) supply the transport mechanisms.
This proposal makes the expected end explicit in push registration.
Related work covers [store matching](https://github.com/vllm-project/vllm/pull/73895),
[shared transfer primitives](https://github.com/vllm-project/vllm/issues/57373)
and [V2 worker communication](https://github.com/vllm-project/vllm/pull/75709).
