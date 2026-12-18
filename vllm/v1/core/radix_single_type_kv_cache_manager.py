# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-type KV cache manager subclasses exposing unified context/block APIs."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar

from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    CircularBufferManager,
    CrossAttentionManager,
    DFlashSlidingWindowManager,
    FullAttentionManager,
    MambaManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
    SparseSlidingWindowManager,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, ManagerConfig
from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool


class RadixManagerMixin:
    """Mixin adding unified context range and block resolution APIs."""

    if TYPE_CHECKING:
        block_size: int
        block_pool: BlockPool
        kv_cache_group_id: int
        req_to_blocks: defaultdict[str, list[KVCacheBlock]]

    supports_sparse_retention: ClassVar[bool] = False
    depends_on_request_len: ClassVar[bool] = False

    @classmethod
    def get_num_required_context_tokens(
        cls,
        params: SingleTypeKVCacheManager.Params,
        hit_length: int,
        num_request_tokens: int,
    ) -> int:
        """Tokens immediately before `hit_length` needed to resume."""
        del params, num_request_tokens
        return hit_length

    def get_cached_blocks(
        self,
        block_hashes: Sequence[BlockHash],
        start_block: int,
        num_tokens: int,
        request: Request | None = None,
    ) -> list[KVCacheBlock] | None:
        """Return cached blocks covering `[start_block, cdiv(num_tokens, size))`."""
        size = self.block_size
        pool = self.block_pool
        hash_size = pool.hash_block_size
        table = self.req_to_blocks.get(request.request_id, ()) if request else ()
        blocks: list[KVCacheBlock] = []
        is_full = isinstance(self, FullAttentionManager)
        for i in range(start_block, cdiv(num_tokens, size)):
            end = (i + 1) * size
            if (
                end <= num_tokens
                and i < len(table)
                and table[i].block_hash_num_tokens == end
            ):
                blocks.append(table[i])
                continue
            key = block_hashes[min(end, num_tokens) // hash_size - 1]
            cached = pool.get_cached_block(key, [self.kv_cache_group_id])
            if (
                cached is None
                and end > num_tokens
                and end // hash_size <= len(block_hashes)
                and is_full
            ):
                key = block_hashes[end // hash_size - 1]
                cached = pool.get_cached_block(key, [self.kv_cache_group_id])
            if not cached:
                return None
            blocks.append(cached[0])
        return blocks

    def cache_missing_blocks(
        self, request: Request, start_block: int, end_block: int
    ) -> None:
        """Cache unhashed non-null blocks in `[start_block, end_block)`."""
        blocks = self.req_to_blocks.get(request.request_id)
        if blocks is None or start_block >= end_block or end_block > len(blocks):
            return
        num_hashed = len(request.block_hashes) * self.block_pool.hash_block_size
        if num_hashed < end_block * self.block_size:
            return
        window = blocks[start_block:end_block]
        if any(b.is_null for b in window):
            return
        missing = [b.block_hash is None for b in window]
        if not any(missing):
            return
        self.block_pool.cache_full_blocks(
            request=request,
            blocks=blocks,
            num_cached_blocks=start_block,
            num_full_blocks=end_block,
            block_size=self.block_size,
            kv_cache_group_id=self.kv_cache_group_id,
            block_mask=missing,
            materialized=True,
        )


class RadixFullAttentionManager(RadixManagerMixin, FullAttentionManager):
    """Full-attention manager for radix prefix-cache lookup and eviction."""


class RadixSlidingWindowManager(RadixManagerMixin, SlidingWindowManager):
    """Sliding-window manager declaring window context and sparse retention."""

    supports_sparse_retention: ClassVar[bool] = True

    @classmethod
    def get_num_required_context_tokens(
        cls,
        params: SingleTypeKVCacheManager.Params,
        hit_length: int,
        num_request_tokens: int,
    ) -> int:
        del hit_length, num_request_tokens
        assert isinstance(params, SlidingWindowManager.Params)
        return max(1, params.sliding_window - 1 + params.extra_retained_tokens)


class RadixSparseSlidingWindowManager(RadixManagerMixin, SparseSlidingWindowManager):
    """Tail-backed sparse sliding-window manager."""

    supports_sparse_retention: ClassVar[bool] = True

    @classmethod
    def get_num_required_context_tokens(
        cls,
        params: SingleTypeKVCacheManager.Params,
        hit_length: int,
        num_request_tokens: int,
    ) -> int:
        del hit_length, num_request_tokens
        assert isinstance(params, SparseSlidingWindowManager.Params)
        return max(1, params.sliding_window - 1 + params.extra_retained_tokens)


class RadixDFlashSlidingWindowManager(RadixManagerMixin, DFlashSlidingWindowManager):
    """DFlash draft manager whose required context depends on request length."""

    supports_sparse_retention: ClassVar[bool] = True
    depends_on_request_len: ClassVar[bool] = True

    @classmethod
    def get_num_required_context_tokens(
        cls,
        params: SingleTypeKVCacheManager.Params,
        hit_length: int,
        num_request_tokens: int,
    ) -> int:
        assert isinstance(params, DFlashSlidingWindowManager.Params)
        reach = params.sliding_window - 1 + params.extra_retained_tokens
        remaining_prefill = num_request_tokens - hit_length
        return max(0, reach - remaining_prefill)


class RadixChunkedLocalAttentionManager(
    RadixManagerMixin, ChunkedLocalAttentionManager
):
    """Chunked-local-attention manager."""

    @classmethod
    def get_num_required_context_tokens(
        cls,
        params: SingleTypeKVCacheManager.Params,
        hit_length: int,
        num_request_tokens: int,
    ) -> int:
        del num_request_tokens
        assert isinstance(params, ChunkedLocalAttentionManager.Params)
        return hit_length % params.attention_chunk_size


class RadixMambaManager(RadixManagerMixin, MambaManager):
    """Mamba manager with optional coordinator-owned eviction control."""

    supports_sparse_retention: ClassVar[bool] = True

    def __init__(self, kv_cache_group: KVCacheGroup, **kwargs) -> None:
        super().__init__(kv_cache_group, **kwargs)
        self.deprioritize_superseded_states: bool = True

    @classmethod
    def get_num_required_context_tokens(
        cls,
        params: SingleTypeKVCacheManager.Params,
        hit_length: int,
        num_request_tokens: int,
    ) -> int:
        del params, hit_length, num_request_tokens
        return 1

    def cache_missing_blocks(
        self, request: Request, start_block: int, end_block: int
    ) -> None:
        if self.prefix_caching and start_block in self._mid_block_states.get(
            request.request_id, ()
        ):
            return
        super().cache_missing_blocks(request, start_block, end_block)
        if (
            self.prefix_caching
            and (blocks := self.req_to_blocks.get(request.request_id)) is not None
            and 0 < end_block <= len(blocks)
        ):
            self._record_tip(request.request_id, blocks[end_block - 1])

    def cache_blocks_on_free(self, request: Request) -> None:
        if self.deprioritize_superseded_states:
            super().cache_blocks_on_free(request)


class RadixCrossAttentionManager(RadixManagerMixin, CrossAttentionManager):
    """Cross-attention manager explicitly opted out of prefix caching."""

    @classmethod
    def prefix_cacheable(cls, config: ManagerConfig) -> bool:
        del config
        return False


_RADIX_MANAGER_MAP: dict[
    type[SingleTypeKVCacheManager], type[SingleTypeKVCacheManager]
] = {
    FullAttentionManager: RadixFullAttentionManager,
    SlidingWindowManager: RadixSlidingWindowManager,
    SparseSlidingWindowManager: RadixSparseSlidingWindowManager,
    DFlashSlidingWindowManager: RadixDFlashSlidingWindowManager,
    ChunkedLocalAttentionManager: RadixChunkedLocalAttentionManager,
    MambaManager: RadixMambaManager,
    CrossAttentionManager: RadixCrossAttentionManager,
    CircularBufferManager: CircularBufferManager,
}


def resolve_radix_manager_cls(
    manager_cls: type[SingleTypeKVCacheManager],
) -> type[SingleTypeKVCacheManager] | None:
    """Return the exact radix manager subclass for `manager_cls`, or None."""
    return _RADIX_MANAGER_MAP.get(manager_cls)


def supports_radix_managers(kv_cache_config: KVCacheConfig) -> bool:
    """Whether every cacheable group maps to an explicit radix manager class."""
    return all(
        (not g.prefix_cacheable) or (g.manager_cls in _RADIX_MANAGER_MAP)
        for g in kv_cache_config.kv_cache_groups
    )


def create_radix_single_type_manager(
    kv_cache_group: KVCacheGroup,
    max_in_flight_tokens: int,
    max_model_len: int,
    **kwargs,
) -> SingleTypeKVCacheManager:
    """Create a radix-aware SingleTypeKVCacheManager for `kv_cache_group`."""
    base_cls = kv_cache_group.manager_cls
    radix_cls = _RADIX_MANAGER_MAP.get(base_cls, base_cls)
    max_admission_blocks = base_cls.max_admission_blocks(
        kv_cache_group.manager_config,
        kv_cache_group.block_size,
        max_in_flight_tokens=max_in_flight_tokens,
        max_model_len=max_model_len,
    )
    if max_admission_blocks is not None:
        kwargs["max_admission_blocks_per_request"] = max_admission_blocks
    return radix_cls(kv_cache_group, **kwargs)
