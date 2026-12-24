# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deterministic V1 connector for GPU-free scheduler replay."""

from collections import Counter
from dataclasses import dataclass, field

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    SupportsHMA,
)
from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, get_group_id
from vllm.v1.core.tiered_snapshot import SnapshotLoadPlan, SnapshotStorePlanner
from vllm.v1.outputs import KVConnectorOutput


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
    """A read-only external key set with one outstanding read per key."""

    latency: int = 2
    keys: set[BlockHashWithGroupId] = field(default_factory=set)
    pending: dict[str, tuple[int, Load]] = field(default_factory=dict)
    reads: dict[BlockHashWithGroupId, int] = field(default_factory=dict)
    copies: dict[tuple[int, int], bytes] = field(default_factory=dict)
    stats: Counter = field(default_factory=Counter)

    def lookup(self, keys):
        return self.keys.intersection(keys)

    def load(self, destinations):
        """Synchronous comparison mode."""
        if not self.keys.issuperset(destinations):
            return False
        self.stats["reads"] += len(destinations)
        self._write(destinations)
        return True

    def _write(self, destinations):
        for key, dst in destinations.items():
            self.copies[get_group_id(key), dst] = bytes(key)

    def advance(self, meta: Commands) -> KVConnectorOutput:
        """Run after each virtual worker step, even an empty forward batch."""
        for job in meta.loads:
            assert job.request_id not in self.pending
            ready = meta.step
            for key in job.remote:
                if key not in self.reads:
                    self.reads[key] = meta.step + self.latency
                    self.stats["reads"] += 1
                else:
                    self.stats["shared_reads"] += 1
                ready = max(ready, self.reads[key])
            self.pending[job.request_id] = (ready, job)
            self.stats["loads"] += 1
        self.stats["peak_inflight"] = max(
            self.stats["peak_inflight"], len(self.pending)
        )
        done: set[str] = set()
        failed: set[str] = set()
        for rid, (ready, job) in list(self.pending.items()):
            if ready > meta.step:
                continue
            done.add(rid)
            del self.pending[rid]
            if job.failed or not self.keys.issuperset(job.remote):
                cause = "local_source_lost" if job.failed else "store_key_lost"
                self.stats[cause] += 1
                failed.add(rid)
                self.stats["failed"] += 1
            else:
                self._write(job.remote)
                self._write(job.local)
                self.stats["local_copies"] += len(job.local)
        self.reads = {k: v for k, v in self.reads.items() if v > meta.step}
        return KVConnectorOutput(finished_recving=done, failed_recving=failed)


class SimConnector(KVConnectorBase_V1, SupportsHMA):
    """Scheduler adapter. The replay driver models the worker with ReplayStore."""

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        opts = self._kv_transfer_config.kv_connector_extra_config
        self.lookup_steps = opts["lookup_steps"]
        self.store = ReplayStore(opts["load_steps"])
        self.step = 0
        self.lookups: dict[str, tuple[int, set[BlockHashWithGroupId]]] = {}
        self.plans: dict[str, SnapshotLoadPlan] = {}
        self.jobs: list[Load] = []

    def bind_kv_cache_manager(self, kv_cache_manager):
        super().bind_kv_cache_manager(kv_cache_manager)
        self.planner = SnapshotStorePlanner(kv_cache_manager.coordinator, ())

    def on_new_request(self, request):
        keys = self.planner.lookup_keys(request)
        if keys:
            self.lookups[request.request_id] = (
                self.step + self.lookup_steps,
                self.store.lookup(keys),
            )

    def may_load_async(self, request):
        return request.request_id in self.lookups

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        rid = request.request_id
        self.plans.pop(rid, None)
        if request.skip_reading_external_kv or rid not in self.lookups:
            return 0, False
        ready, available = self.lookups[rid]
        if self.step < ready:
            self.store.stats["pending_polls"] += 1
            return None, False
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
        self.lookups.pop(request.request_id, None)
        self.plans.pop(request.request_id, None)
        # In-flight aborts still need a completion to release the destinations.
        return False, None

    def start_load_kv(self, forward_context, **kwargs):
        raise NotImplementedError

    def wait_for_layer_load(self, layer_name):
        raise NotImplementedError

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        raise NotImplementedError

    def wait_for_save(self):
        raise NotImplementedError
