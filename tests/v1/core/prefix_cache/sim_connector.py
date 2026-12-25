# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deterministic V1 connector for GPU-free scheduler replay."""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import TypeVar

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    SupportsHMA,
)
from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, get_group_id
from vllm.v1.core.tiered_snapshot import SnapshotLoadPlan, SnapshotStorePlanner
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

_T = TypeVar("_T")


@dataclass
class Load:
    request_id: str
    remote: dict[BlockHashWithGroupId, int]
    local: dict[BlockHashWithGroupId, int]
    failed: bool = False


@dataclass
class Commands(KVConnectorMetadata):
    step: int
    loads: list[Load]


@dataclass
class ReplayStore:
    """Virtual clock for nonblocking store operations and V1 completions."""

    latency: int = 0
    lookup_steps: int = 0
    step: int = 0
    keys: set[BlockHashWithGroupId] = field(default_factory=set)
    pending: dict[str, tuple[Future[bool], Load]] = field(default_factory=dict)
    saves: dict[str, Future[bool]] = field(default_factory=dict)
    reads: dict[BlockHashWithGroupId, int] = field(default_factory=dict)
    copies: dict[tuple[int, int], bytes] = field(default_factory=dict)
    stats: Counter = field(default_factory=Counter)
    scheduled: dict[int, list[Callable[[], None]]] = field(default_factory=dict)
    fail_lookup: bool = False
    fail_put: bool = False

    def _at(self, step: int, fn: Callable[[], _T]) -> Future[_T]:
        result: Future[_T] = Future()

        def finish():
            if result.set_running_or_notify_cancel():
                try:
                    result.set_result(fn())
                except OSError as exc:
                    result.set_exception(exc)

        if step <= self.step:
            finish()
        else:
            self.scheduled.setdefault(step, []).append(finish)
        return result

    def lookup(
        self, keys: Sequence[BlockHashWithGroupId]
    ) -> Future[set[BlockHashWithGroupId]]:
        self.stats["queries"] += len(keys)
        available = self.keys.intersection(keys)

        def answer():
            if self.fail_lookup:
                raise OSError("lookup unavailable")
            return available

        return self._at(self.step + self.lookup_steps, answer)

    def get(self, destinations: Mapping[BlockHashWithGroupId, int]) -> Future[bool]:
        ready = self.step
        for key in destinations:
            if not self.latency:
                self.stats["reads"] += 1
                continue
            if key not in self.reads:
                self.reads[key] = self.step + self.latency
                self.stats["reads"] += 1
            else:
                self.stats["shared_reads"] += 1
            ready = max(ready, self.reads[key])

        def transfer():
            if not self.keys.issuperset(destinations):
                return False
            self._write(destinations)
            return True

        return self._at(ready, transfer)

    def put(self, sources: Mapping[BlockHashWithGroupId, int]) -> Future[bool]:
        def transfer():
            if self.fail_put:
                self.stats["put_failures"] += 1
                return False
            self.keys.update(sources)
            self.stats["saved"] += len(sources)
            return True

        return self._at(self.step + self.latency, transfer)

    def _write(self, destinations):
        for key, dst in destinations.items():
            self.copies[get_group_id(key), dst] = bytes(key)

    def advance(self, meta: Commands) -> KVConnectorOutput:
        """Run after each virtual worker step, even an empty forward batch."""
        self.step = meta.step
        for finish in self.scheduled.pop(self.step, []):
            finish()
        self.reads = {k: v for k, v in self.reads.items() if v > self.step}
        for job in meta.loads:
            assert job.request_id not in self.pending
            result = (
                self.get(job.remote)
                if not job.failed
                else self._at(self.step, lambda: False)
            )
            self.pending[job.request_id] = (result, job)
            self.stats["loads"] += 1
        self.stats["peak_inflight"] = max(
            self.stats["peak_inflight"], len(self.pending)
        )
        done: set[str] = set()
        failed: set[str] = set()
        for rid, (result, job) in list(self.pending.items()):
            if not result.done():
                continue
            done.add(rid)
            del self.pending[rid]
            try:
                ok = result.result()
            except OSError:
                ok = False
            if not ok:
                cause = "local_source_lost" if job.failed else "store_key_lost"
                self.stats[cause] += 1
                failed.add(rid)
                self.stats["failed"] += 1
            else:
                self._write(job.local)
                self.stats["local_copies"] += len(job.local)
        # A failed save is dropped. Both outcomes release the V1 source hold.
        sent = {rid for rid, result in self.saves.items() if result.done()}
        for rid in sent:
            del self.saves[rid]
        return KVConnectorOutput(
            finished_recving=done, failed_recving=failed, finished_sending=sent
        )


class SimConnector(KVConnectorBase_V1, SupportsHMA):
    """Scheduler adapter. The replay driver models the worker with ReplayStore."""

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        opts = self._kv_transfer_config.kv_connector_extra_config
        self.parallel = opts["parallel"]
        self.write_back = opts["write_back"]
        self.store = ReplayStore(opts["load_steps"], opts["lookup_steps"])
        self.step = 0
        self.lookups: dict[str, Future[set[BlockHashWithGroupId]] | None] = {}
        self.plans: dict[str, SnapshotLoadPlan] = {}
        self.jobs: list[Load] = []
        self.save_holds: dict[str, ExitStack] = {}

    def bind_kv_cache_manager(self, kv_cache_manager):
        super().bind_kv_cache_manager(kv_cache_manager)
        self.planner = SnapshotStorePlanner(kv_cache_manager.coordinator, ())
        kv_cache_manager.snapshot_store_planner = self.planner

    def on_new_request(self, request):
        if request.skip_reading_external_kv:
            return
        if not self.parallel:
            self.lookups[request.request_id] = None
        elif keys := self.planner.lookup_keys(request):
            self.lookups[request.request_id] = self.store.lookup(keys)

    def may_load_async(self, request):
        return request.request_id in self.lookups

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        rid = request.request_id
        self.plans.pop(rid, None)
        if request.skip_reading_external_kv or rid not in self.lookups:
            return 0, False
        future = self.lookups[rid]
        if future is None:
            keys = self.planner.lookup_keys(request, num_computed_tokens)
            if not keys:
                return 0, False
            future = self.lookups[rid] = self.store.lookup(keys)
        if not future.done():
            self.store.stats["pending_polls"] += 1
            return None, False
        try:
            available = future.result()
        except OSError:
            return 0, False
        plan = self.planner.plan_async_load(request, num_computed_tokens, available)
        if plan is None:
            return 0, False
        self.plans[rid] = plan
        return plan.end - num_computed_tokens, True

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        rid = request.request_id
        self.lookups.pop(rid, None)
        plan = self.plans.pop(rid, None)
        if not num_external_tokens:
            return
        assert plan is not None
        job = Load(rid, {}, {})
        for (gid, index), key in plan.remote.items():
            dst = blocks.blocks[gid][index]
            assert not dst.is_null and dst.ref_cnt and dst.block_hash is None
            job.remote[key] = dst.block_id
        # Model an immediate local copy at submission. Allocation may have
        # evicted a source since planning, in which case fail the whole load.
        for (gid, index), key in plan.local.items():
            dst = blocks.blocks[gid][index]
            pool = self.planner.cache.block_pools[gid]
            src = pool.cached_block_hash_to_block.get_one_block(key)
            if src is None or pool.is_block_unmaterialized(src):
                job.failed = True
            else:
                assert not dst.is_null and dst.ref_cnt
                job.local[key] = dst.block_id
        self.jobs.append(job)

    def build_connector_meta(self, scheduler_output):
        self.step += 1
        jobs, self.jobs = self.jobs, []
        return Commands(self.step, jobs)

    def request_finished_all_groups(self, request, block_ids):
        rid = request.request_id
        if (lookup := self.lookups.pop(rid, None)) is not None:
            lookup.cancel()
        self.plans.pop(rid, None)
        if not self.write_back or request.status in (
            RequestStatus.FINISHED_ABORTED,
            RequestStatus.FINISHED_ERROR,
        ):
            return False, None
        with ExitStack() as held:
            sources = self.planner.save_sources(request, block_ids, held)
            if not sources:
                return False, None
            try:
                self.store.saves[rid] = self.store.put(sources)
            except OSError:
                return False, None
            self.save_holds[rid] = held.pop_all()
        # V1 retains the request's blocks until finished_sending.
        return True, None

    def update_connector_output(self, connector_output):
        for rid in connector_output.finished_sending or ():
            self.save_holds.pop(rid).close()

    def start_load_kv(self, forward_context, **kwargs):
        raise NotImplementedError

    def wait_for_layer_load(self, layer_name):
        raise NotImplementedError

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        raise NotImplementedError

    def wait_for_save(self):
        raise NotImplementedError
