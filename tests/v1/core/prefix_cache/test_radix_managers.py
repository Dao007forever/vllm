# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the radix single-type KV cache managers."""

import pytest

from vllm.v1.core.radix_single_type_kv_cache_manager import (
    RadixChunkedLocalAttentionManager,
    RadixCrossAttentionManager,
    RadixDFlashSlidingWindowManager,
    RadixFullAttentionManager,
    RadixMambaManager,
    RadixSlidingWindowManager,
    RadixSparseSlidingWindowManager,
    resolve_radix_manager_cls,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    CrossAttentionManager,
    DFlashSlidingWindowManager,
    FullAttentionManager,
    HiSparseHostManager,
    MambaManager,
    RSWAManager,
    SinkFullAttentionManager,
    SlidingWindowManager,
    SparseSlidingWindowManager,
)

pytestmark = pytest.mark.cpu_test


def test_radix_manager_classes_and_required_context():
    """Each base manager maps to its exact radix variant (subclasses and
    unsupported managers map to None), and radix managers report the context
    a checkpoint must keep to resume."""
    assert resolve_radix_manager_cls(FullAttentionManager) is RadixFullAttentionManager
    assert resolve_radix_manager_cls(SlidingWindowManager) is RadixSlidingWindowManager
    assert (
        resolve_radix_manager_cls(SparseSlidingWindowManager)
        is RadixSparseSlidingWindowManager
    )
    assert (
        resolve_radix_manager_cls(DFlashSlidingWindowManager)
        is RadixDFlashSlidingWindowManager
    )
    assert (
        resolve_radix_manager_cls(ChunkedLocalAttentionManager)
        is RadixChunkedLocalAttentionManager
    )
    assert resolve_radix_manager_cls(MambaManager) is RadixMambaManager
    assert (
        resolve_radix_manager_cls(CrossAttentionManager) is RadixCrossAttentionManager
    )

    assert resolve_radix_manager_cls(RSWAManager) is None
    assert resolve_radix_manager_cls(SinkFullAttentionManager) is None
    assert resolve_radix_manager_cls(HiSparseHostManager) is None

    class CustomFA(FullAttentionManager):
        pass

    assert resolve_radix_manager_cls(CustomFA) is None

    fa_params = FullAttentionManager.config().params
    swa_params = SlidingWindowManager.config(sliding_window=64).params
    sparse_params = SparseSlidingWindowManager.config(sliding_window=64).params
    dflash_params = DFlashSlidingWindowManager.config(
        sliding_window=32, num_speculative_tokens=4
    ).params
    chunk_params = ChunkedLocalAttentionManager.config(attention_chunk_size=128).params
    mamba_params = MambaManager.config(enable_prefix_caching=True).params

    assert (
        RadixFullAttentionManager.get_num_required_context_tokens(fa_params, 128, 200)
        == 128
    )
    assert (
        RadixSlidingWindowManager.get_num_required_context_tokens(swa_params, 128, 200)
        == 63
    )
    assert (
        RadixSparseSlidingWindowManager.get_num_required_context_tokens(
            sparse_params, 128, 200
        )
        == 63
    )
    assert (
        RadixChunkedLocalAttentionManager.get_num_required_context_tokens(
            chunk_params, 160, 200
        )
        == 32
    )
    assert (
        RadixMambaManager.get_num_required_context_tokens(mamba_params, 128, 200) == 1
    )
    assert RadixDFlashSlidingWindowManager.depends_on_request_len
    assert RadixDFlashSlidingWindowManager.get_num_required_context_tokens(
        dflash_params, 80, 90
    ) > RadixDFlashSlidingWindowManager.get_num_required_context_tokens(
        dflash_params, 80, 120
    )
    assert RadixSlidingWindowManager.supports_sparse_retention
    assert RadixMambaManager.supports_sparse_retention
    assert not RadixFullAttentionManager.supports_sparse_retention
    assert not RadixChunkedLocalAttentionManager.supports_sparse_retention
