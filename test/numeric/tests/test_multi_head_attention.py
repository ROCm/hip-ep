#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Tests for com.microsoft.MultiHeadAttention custom op.

These tests target the standard "Q_K_V_BSNH" path the runtime currently
implements:

    query : [B, S_q,  N * H]   fp16
    key   : [B, S_kv, N * H]   fp16
    value : [B, S_kv, N * H]   fp16
    output: [B, S_q,  N * H]   fp16

  attributes used:
    num_heads
    scale  (default 1/sqrt(head_size) when 0.0)
    unidirectional  (0 = no mask, 1 = causal mask)

  not yet exercised here (validated by runtime to fail loudly):
    bias / key_padding_mask / attention_bias
    past_key / past_value / past_sequence_length / cache_indirection
    present_key / present_value / qk outputs
    packed QKV layouts (rank-5 query, rank-5 key)

Shapes are kept small for fast iteration plus one Llama-style shape sanity
case (batch=1, S=128, num_heads=32, head_dim=128 -> hidden=4096) to match
the LIT e2e test in onnx-hipdnn-ep.
"""

import numpy as np
import pytest
from onnx import TensorProto, helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

SEQ_LENS = [1, 128]


def _make_mha_model(
    batch: int,
    seq_q: int,
    seq_kv: int,
    num_heads: int,
    head_dim: int,
    scale: float = 0.0,
    unidirectional: int = 0,
    fp32: bool = False,
):
    """Build a self-/cross-attention MHA ONNX model (Q_K_V_BSNH).

    Cross-attention is exercised when ``seq_q != seq_kv``. ``scale=0.0`` keeps
    the runtime default (``1/sqrt(head_dim)``) -- matches GQA's convention
    and the LIT e2e test. ``fp32=True`` selects float tensors. The runtime
    kernel accepts fp16 only; float runs through the rocMLIR decomposition.
    """
    hidden = num_heads * head_dim
    dtype = TensorProto.FLOAT if fp32 else TensorProto.FLOAT16

    query = helper.make_tensor_value_info("query", dtype, [batch, seq_q, hidden])
    key = helper.make_tensor_value_info("key", dtype, [batch, seq_kv, hidden])
    value = helper.make_tensor_value_info("value", dtype, [batch, seq_kv, hidden])
    output = helper.make_tensor_value_info("output", dtype, [batch, seq_q, hidden])

    # Effective scale forwarded to the runtime: 0.0 means "auto-compute
    # 1/sqrt(head_dim) at runtime" (matches the GQA convention and the
    # default the lowering propagates when the attribute is absent).
    eff_scale = scale if scale != 0.0 else float(1.0 / np.sqrt(head_dim))

    node = helper.make_node(
        "MultiHeadAttention",
        ["query", "key", "value"],
        ["output"],
        domain="com.microsoft",
        num_heads=num_heads,
        scale=eff_scale,
        mask_filter_value=-10000.0,
        unidirectional=unidirectional,
    )
    ms_opset = helper.make_opsetid("com.microsoft", 1)
    return make_model_from_nodes(
        [node],
        [query, key, value],
        [output],
        extra_opsets=[ms_opset],
    )


def _qkv_inputs(
    batch, seq_q, seq_kv, num_heads, head_dim, seed=42, scale=1.0, fp32=False
):
    """Sample Q/K/V tensors with a small, reproducible range.

    A modest range (`scale` ~ 1.0) keeps softmax inside fp16's safe band and
    matches what natural attention scores look like during inference.
    """
    rng = np.random.default_rng(seed)
    hidden = num_heads * head_dim
    dtype = np.float32 if fp32 else np.float16
    q = rng.uniform(-scale, scale, [batch, seq_q, hidden]).astype(dtype)
    k = rng.uniform(-scale, scale, [batch, seq_kv, hidden]).astype(dtype)
    v = rng.uniform(-scale, scale, [batch, seq_kv, hidden]).astype(dtype)
    return q, k, v


class TestMultiHeadAttention:
    """End-to-end correctness for the Q_K_V_BSNH MHA path."""

    @pytest.mark.parametrize("seq_q", SEQ_LENS)
    def test_self_attention_small(self, model_runner, seq_q):
        """Self-attention (S_q == S_kv) with a small head config.

        Shape: B=1, N=4, H=16 -> hidden=64. Catches kernel + GEMM stride
        bugs early at a size that exercises both transpose (S>1) and decode
        (S==1) code paths.
        """
        batch, num_heads, head_dim = 1, 4, 16
        model = _make_mha_model(batch, seq_q, seq_q, num_heads, head_dim)

        q, k, v = _qkv_inputs(batch, seq_q, seq_q, num_heads, head_dim)

        actual, expected = model_runner.run_sample(model, [q, k, v])
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("seq_q", SEQ_LENS)
    def test_self_attention_causal_small(self, model_runner, seq_q):
        """Self-attention with unidirectional=1 (causal mask).

        Same small shape as ``test_self_attention_small`` but
        ``unidirectional=1`` so the runtime applies the lower-triangular
        causal mask before softmax. At S==1 the mask is a no-op (a single
        query attends to a single key), so this test also covers the
        S_q==1 + unidirectional=1 corner.
        """
        batch, num_heads, head_dim = 1, 4, 16
        model = _make_mha_model(
            batch,
            seq_q,
            seq_q,
            num_heads,
            head_dim,
            unidirectional=1,
        )

        q, k, v = _qkv_inputs(batch, seq_q, seq_q, num_heads, head_dim)

        actual, expected = model_runner.run_sample(model, [q, k, v])
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    def test_cross_attention_small(self, model_runner):
        """Cross-attention: S_q != S_kv.

        The runtime takes the BSHD->BNSD transpose path on both the query
        (S_q=4 != 1) and the K/V (S_kv=6 != 1), so this exercises the
        general transpose / strided-batched GEMM combination.
        """
        batch, num_heads, head_dim = 1, 4, 16
        seq_q, seq_kv = 4, 6
        model = _make_mha_model(batch, seq_q, seq_kv, num_heads, head_dim)

        q, k, v = _qkv_inputs(batch, seq_q, seq_kv, num_heads, head_dim)

        actual, expected = model_runner.run_sample(model, [q, k, v])
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    def test_batched_self_attention(self, model_runner):
        """Batch > 1, exercising the strided-batched GEMM batch dimension."""
        batch, seq, num_heads, head_dim = 2, 8, 4, 32
        model = _make_mha_model(batch, seq, seq, num_heads, head_dim)

        q, k, v = _qkv_inputs(batch, seq, seq, num_heads, head_dim)

        actual, expected = model_runner.run_sample(model, [q, k, v])
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    def test_self_attention_llama_shape(self, model_runner):
        """Self-attention at the Llama-style shape used in the LIT e2e test.

        B=1, S=128, N=32, H=128 -> hidden=4096. Exercises the realistic
        prefill workload: 4 KB-tile Score GEMM and Value GEMM, B*N=32
        batch count for the strided-batched matmul.
        """
        batch, seq, num_heads, head_dim = 1, 128, 32, 128
        model = _make_mha_model(batch, seq, seq, num_heads, head_dim)

        q, k, v = _qkv_inputs(batch, seq, seq, num_heads, head_dim)

        actual, expected = model_runner.run_sample(model, [q, k, v])
        # Slightly more forgiving thresholds at hidden=4096 because the
        # softmax + Value-GEMM accumulation stretches fp16 precision.
        compare_outputs(actual, expected, atol=2e-2, rtol=2e-2, cos_threshold=0.998)

    @pytest.mark.parametrize(
        "fp32,seq_q,seq_kv",
        [
            # f16 decode. Query sequence 1 is not the flash prefill path.
            (False, 1, 4),
            # f32 prefill. The runtime MultiHeadAttention kernel is fp16-only,
            # so this executes only after the rocMLIR decomposition.
            (True, 4, 4),
        ],
    )
    def test_mha_rocmlir_decomposed(self, rocmlir_session, fp32, seq_q, seq_kv):
        """Static attention with the rocMLIR pipeline forced on.

        FileCheck covers the split. This runs it: f16 query sequence 1, and
        an f32 self-attention. An f16 prefill with a small head dim stays on
        the runtime flash path and is covered by the other tests. f16 splits
        only where the attention merge keeps its scores in fp32, so on a
        target that does not accelerate f16 that case stays on the runtime op.
        """
        batch, num_heads, head_dim = 1, 2, 8
        model = _make_mha_model(
            batch,
            seq_q,
            seq_kv,
            num_heads,
            head_dim,
            fp32=fp32,
        )
        q, k, v = _qkv_inputs(batch, seq_q, seq_kv, num_heads, head_dim, fp32=fp32)
        actual, expected = rocmlir_session.run_sample(model, [q, k, v])
        decomposed = fp32 or _f16_merges(rocmlir_session)
        _expect_path(rocmlir_session, decomposed=decomposed)
        assert np.isfinite(actual[0]).all()
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("no_attention", [False, True])
    def test_f16_large_scores_stay_finite(
        self, rocmlir_session, monkeypatch, no_attention
    ):
        """An f16 score that overflows f16 must not turn the output into NaN.

        head_dim=8, q = 128 everywhere, keys 128 and 0: the first dot product
        is 131072, which f16 cannot hold, but the runtime kernel (and the
        merged rock.attention) keep scores in fp32 and the softmax then picks
        the first key. A split that wrote f16 scores would return NaN. With
        the attention merge off the op must stay on the runtime kernel.
        """
        if no_attention:
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_NO_ATTENTION", "1")
        batch, num_heads, head_dim, seq_kv = 1, 1, 8, 2
        model = _make_mha_model(batch, 1, seq_kv, num_heads, head_dim)
        q = np.full((batch, 1, head_dim), 128, np.float16)
        k = np.stack([np.full(head_dim, 128), np.zeros(head_dim)]).astype(np.float16)
        k = k.reshape(batch, seq_kv, head_dim)
        _, _, v = _qkv_inputs(batch, 1, seq_kv, num_heads, head_dim)
        actual = rocmlir_session.run(model, [q, k, v])
        assert np.isfinite(actual[0]).all()
        if no_attention:
            _expect_path(rocmlir_session, decomposed=False)
        # The softmax picks the first key exactly, so the output is its value.
        expected = v[:, :1, :]
        compare_outputs(actual, [expected], atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize(
        "seq_q,seq_kv",
        [
            (32, 32),  # self-attention
            (16, 48),  # cross-attention
        ],
    )
    def test_f16_prefill_decomposed_and_fused(
        self, rocmlir_session, monkeypatch, seq_q, seq_kv
    ):
        """A forced low threshold splits an f16 prefill and merges it.

        The threshold is 1 score per head, so any prefill is eligible. On a
        target that accelerates f16 the split must end as one merged
        attention kernel (the fusion report shows a softmax inside a kernel
        and none left on the host) and match the reference. Elsewhere the
        split would keep f16 scores in memory, so the op stays on the
        runtime kernel.
        """
        monkeypatch.setenv("HIPDNN_EP_MHA_DECOMPOSE_PREFILL_MIN_SCORES", "1")
        batch, num_heads, head_dim = 1, 4, 16
        model = _make_mha_model(batch, seq_q, seq_kv, num_heads, head_dim)
        q, k, v = _qkv_inputs(batch, seq_q, seq_kv, num_heads, head_dim)
        actual, expected = rocmlir_session.run_sample(model, [q, k, v])
        merges = _f16_merges(rocmlir_session)
        _expect_path(rocmlir_session, decomposed=merges)
        if merges:
            rocmlir_session.expect(merged=1, host=0)
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize(
        "min_scores,no_attention",
        [
            # Threshold 0 keeps every f16 prefill on the runtime kernel.
            ("0", False),
            # The default threshold (2^24 scores) is far above this shape.
            (None, False),
            # No attention merge: the split would write the score matrix.
            ("1", True),
        ],
    )
    def test_f16_prefill_keeps_runtime_kernel(
        self, rocmlir_session, monkeypatch, min_scores, no_attention
    ):
        """Threshold 0, a small prefill, and NO_ATTENTION keep the runtime op."""
        if min_scores is not None:
            monkeypatch.setenv("HIPDNN_EP_MHA_DECOMPOSE_PREFILL_MIN_SCORES", min_scores)
        if no_attention:
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_NO_ATTENTION", "1")
        batch, seq, num_heads, head_dim = 1, 16, 4, 16
        model = _make_mha_model(batch, seq, seq, num_heads, head_dim)
        q, k, v = _qkv_inputs(batch, seq, seq, num_heads, head_dim)
        actual, expected = rocmlir_session.run_sample(model, [q, k, v])
        _expect_path(rocmlir_session, decomposed=False)
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)


def _f16_merges(session) -> bool:
    """Whether the target runs f16 gemms on matrix cores (the merge's gate)."""
    return "f16" in session.accel_types


def _expect_path(session, *, decomposed: bool) -> None:
    """Assert which path the op took, from the fusion report.

    A decomposed op leaves no ``hip.multi_head_attention`` on the host and
    its matmuls become rocMLIR kernels; one on the runtime path stays on the
    host and no kernel is dispatched for it.
    """
    on_host = session.host_op_count("hip.multi_head_attention")
    if decomposed:
        assert on_host == 0, "expected the split, but the runtime op is still there"
        assert session.kernel_count() > 0, "expected rocMLIR kernels for the split"
    else:
        assert on_host == 1, "expected the runtime op, but it was split"
        assert session.kernel_count() == 0, "the runtime path dispatched kernels"
