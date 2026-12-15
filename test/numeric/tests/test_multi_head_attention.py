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

  also exercised: the projection bias [3 * hidden] and the int32
  key_padding_mask in its [B], [B, S_kv] and [B, S_q, S_kv] layouts, plus
  malformed bias, mask, key and value extents, which the runtime must reject.

  not yet exercised here (validated by runtime to fail loudly):
    attention_bias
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
    bias_len: int | None = None,
    mask_shape: list[int] | None = None,
    key_shape: list[int] | None = None,
    value_shape: list[int] | None = None,
    mask_filter_value: float = -10000.0,
):
    """Build a self-/cross-attention MHA ONNX model (Q_K_V_BSNH).

    Cross-attention is exercised when ``seq_q != seq_kv``. ``scale=0.0`` keeps
    the runtime default (``1/sqrt(head_dim)``) -- matches GQA's convention
    and the LIT e2e test. ``fp32=True`` selects float tensors. The runtime
    kernel accepts fp16 only; float runs through the rocMLIR decomposition.
    ``bias_len`` adds an fp16 ``bias`` input of that length (3 * hidden is the
    valid size) and ``mask_shape`` an int32 ``key_padding_mask`` input.
    ``key_shape`` and ``value_shape`` override ``[batch, seq_kv, hidden]``.
    """
    hidden = num_heads * head_dim
    dtype = TensorProto.FLOAT if fp32 else TensorProto.FLOAT16

    query = helper.make_tensor_value_info("query", dtype, [batch, seq_q, hidden])
    key = helper.make_tensor_value_info(
        "key", dtype, key_shape or [batch, seq_kv, hidden]
    )
    value = helper.make_tensor_value_info(
        "value", dtype, value_shape or [batch, seq_kv, hidden]
    )
    output = helper.make_tensor_value_info("output", dtype, [batch, seq_q, hidden])

    # Effective scale forwarded to the runtime: 0.0 means "auto-compute
    # 1/sqrt(head_dim) at runtime" (matches the GQA convention and the
    # default the lowering propagates when the attribute is absent).
    eff_scale = scale if scale != 0.0 else float(1.0 / np.sqrt(head_dim))

    graph_inputs = [query, key, value]
    node_inputs = ["query", "key", "value"]
    if bias_len is not None:
        graph_inputs.append(helper.make_tensor_value_info("bias", dtype, [bias_len]))
        node_inputs.append("bias")
    if mask_shape is not None:
        if bias_len is None:
            node_inputs.append("")
        graph_inputs.append(
            helper.make_tensor_value_info(
                "key_padding_mask", TensorProto.INT32, mask_shape
            )
        )
        node_inputs.append("key_padding_mask")

    node = helper.make_node(
        "MultiHeadAttention",
        node_inputs,
        ["output"],
        domain="com.microsoft",
        num_heads=num_heads,
        scale=eff_scale,
        mask_filter_value=mask_filter_value,
        unidirectional=unidirectional,
    )
    ms_opset = helper.make_opsetid("com.microsoft", 1)
    return make_model_from_nodes(
        [node],
        graph_inputs,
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


def _uniform(rng, shape):
    """An fp16 tensor of ``shape`` in [-1, 1]."""
    return rng.uniform(-1.0, 1.0, shape).astype(np.float16)


def _bias_input(hidden, seed=7):
    """A [3 * hidden] bias whose Q, K and V slices differ in value and scale.

    The slices are scaled 0.5, 1 and 2, so a wrong slice offset in the runtime
    changes the result well beyond the comparison tolerance.
    """
    rng = np.random.default_rng(seed)
    bias = rng.uniform(-1.0, 1.0, 3 * hidden)
    bias *= np.repeat([0.5, 1.0, 2.0], hidden)
    return bias.astype(np.float16)


def _mask_input(layout, batch, seq_q, seq_kv, seed=11):
    """An int32 key_padding_mask in one of the three supported layouts.

    Key 0 stays valid for every query, so no row is fully masked and the
    reference and the runtime agree on the result under causal masking too.
    """
    rng = np.random.default_rng(seed)
    if layout == "1d":
        # Valid key length per batch entry; the last entry is unpadded.
        lengths = rng.integers(1, seq_kv, batch)
        lengths[-1] = seq_kv
        return lengths.astype(np.int32)
    shape = [batch, seq_kv] if layout == "2d" else [batch, seq_q, seq_kv]
    mask = rng.integers(0, 2, shape).astype(np.int32)
    mask[..., 0] = 1
    return mask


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
        an f32 self-attention. f16 prefill is covered by the other tests. f16 splits
        only where the attention merge keeps its scores on chip (in f32,
        through the split's cast right after the first matmul), so on a
        target that does not accelerate f16 that case stays on the runtime op.
        """
        batch, num_heads, head_dim = 1, 2, 16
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

        head_dim=16, q = 128 everywhere, keys 128 and 0: the first dot product
        is 262144 (65536 after the scale 0.25), which f16 cannot hold, but
        the runtime kernel keeps scores in fp32, and so does the merged
        rock.attention: the split casts the f16 scores to f32 directly after
        the first matmul, which cancels rocMLIR's narrowing of the f32
        accumulator. The softmax then picks the first key. A split that
        narrowed the scores to f16 would return NaN. With the attention merge
        off the op must stay on the runtime kernel.
        """
        if no_attention:
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_NO_ATTENTION", "1")
        batch, num_heads, head_dim, seq_kv = 1, 1, 16, 2
        model = _make_mha_model(batch, 1, seq_kv, num_heads, head_dim)
        q = np.full((batch, 1, head_dim), 128, np.float16)
        k = np.stack([np.full(head_dim, 128), np.zeros(head_dim)]).astype(np.float16)
        k = k.reshape(batch, seq_kv, head_dim)
        _, _, v = _qkv_inputs(batch, 1, seq_kv, num_heads, head_dim)
        actual = rocmlir_session.run(model, [q, k, v])
        assert np.isfinite(actual[0]).all()
        decomposed = not no_attention and _f16_merges(rocmlir_session)
        _expect_path(rocmlir_session, decomposed=decomposed)
        if decomposed:
            # One attention kernel: the scores never leave the chip.
            rocmlir_session.expect(merged=1, host=0)
        # The softmax picks the first key exactly, so the output is its value.
        expected = v[:, :1, :]
        compare_outputs(actual, [expected], atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("min_scores", [None, "1"])
    @pytest.mark.parametrize(
        "seq_q,seq_kv",
        [
            (32, 32),  # self-attention
            (16, 48),  # cross-attention
        ],
    )
    def test_f16_prefill_decomposed_and_fused(
        self, rocmlir_session, monkeypatch, seq_q, seq_kv, min_scores
    ):
        """The default threshold splits an f16 prefill and merges it.

        The default, like an explicit 1, is 1 score per head, so any prefill
        is eligible. On a target that accelerates f16 the split must end as
        one merged attention kernel (the fusion report shows a softmax inside
        a kernel and none left on the host) and match the reference.
        Elsewhere the split would keep f16 scores in memory, so the op stays
        on the runtime kernel.
        """
        if min_scores is not None:
            monkeypatch.setenv("HIPDNN_EP_MHA_DECOMPOSE_PREFILL_MIN_SCORES", min_scores)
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
            # No attention merge: the split would write the score matrix.
            ("1", True),
        ],
    )
    def test_f16_prefill_keeps_runtime_kernel(
        self, rocmlir_session, monkeypatch, min_scores, no_attention
    ):
        """Threshold 0 and NO_ATTENTION keep the runtime op."""
        monkeypatch.setenv("HIPDNN_EP_MHA_DECOMPOSE_PREFILL_MIN_SCORES", min_scores)
        if no_attention:
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_NO_ATTENTION", "1")
        batch, seq, num_heads, head_dim = 1, 16, 4, 16
        model = _make_mha_model(batch, seq, seq, num_heads, head_dim)
        q, k, v = _qkv_inputs(batch, seq, seq, num_heads, head_dim)
        actual, expected = rocmlir_session.run_sample(model, [q, k, v])
        _expect_path(rocmlir_session, decomposed=False)
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("head_dim,scale", [(128, 0.0), (16, 0.12506103515625)])
    def test_f16_inexact_scale_splits(self, rocmlir_session, head_dim, scale):
        """An f16 decode whose scale f16 would round still splits.

        1/sqrt(128) and 0.12506103515625 (0.125 in f16) are not exact in f16,
        but the split scales the f32 scores with an f32 constant, as the
        runtime kernel does.
        """
        batch, seq_kv, num_heads = 1, 8, 2
        model = _make_mha_model(batch, 1, seq_kv, num_heads, head_dim, scale=scale)
        q, k, v = _qkv_inputs(batch, 1, seq_kv, num_heads, head_dim)
        actual, expected = rocmlir_session.run_sample(model, [q, k, v])
        _expect_path(rocmlir_session, decomposed=_f16_merges(rocmlir_session))
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)


class TestMultiHeadAttentionBiasAndMask:
    """Projection bias and key_padding_mask, checked against ORT on the CPU.

    The model runner disables CPU fallback, so the runtime kernel computes the
    actual values.
    """

    @pytest.mark.parametrize("layout", ["1d", "2d"])
    def test_large_mask_filter_splits(self, rocmlir_session, monkeypatch, layout):
        """A large penalty must not let a padded high-scoring key win.

        -FLT_MAX is outside the f16 range but finite in f32, and the split adds
        the mask to the f32 scores after the cast, as the runtime kernel does,
        so the op splits where f16 merges.
        """
        monkeypatch.setenv("HIPDNN_EP_STRICT", "1")
        monkeypatch.setenv("HIPDNN_EP_MHA_DECOMPOSE_PREFILL_MIN_SCORES", "1")
        mask = np.array([1] if layout == "1d" else [[1, 0]], dtype=np.int32)
        model = _make_mha_model(
            1,
            2,
            2,
            1,
            16,
            scale=1.0,
            mask_shape=list(mask.shape),
            mask_filter_value=-float(np.finfo(np.float32).max),
        )
        q = np.ones((1, 2, 16), dtype=np.float16)
        k = np.array([[[-4000] * 16, [4000] * 16]], dtype=np.float16)
        v = np.array([[[1] * 16, [-1] * 16]], dtype=np.float16)
        actual = rocmlir_session.run(model, [q, k, v, mask])
        _expect_path(rocmlir_session, decomposed=_f16_merges(rocmlir_session))
        np.testing.assert_allclose(actual[0], np.ones_like(q), atol=1e-2, rtol=1e-2)

    @pytest.mark.parametrize("layout", ["1d", "2d"])
    def test_infinite_mask_filter_keeps_runtime_kernel(self, rocmlir_session, layout):
        """A -inf filter stays on the runtime kernel: the split would make NaN."""
        batch, seq, num_heads, head_dim = 1, 4, 2, 16
        mask = np.array([2] if layout == "1d" else [[1, 1, 0, 0]], dtype=np.int32)
        model = _make_mha_model(
            batch,
            seq,
            seq,
            num_heads,
            head_dim,
            mask_shape=list(mask.shape),
            mask_filter_value=-np.inf,
        )
        q, k, v = _qkv_inputs(batch, seq, seq, num_heads, head_dim)
        actual, expected = rocmlir_session.run_sample(model, [q, k, v, mask])
        _expect_path(rocmlir_session, decomposed=False)
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("fp32", [False, True])
    @pytest.mark.parametrize("layout", ["1d", "2d"])
    @pytest.mark.parametrize(
        "seq_q,seq_kv",
        [
            (1, 12),  # decode
            (8, 12),  # prefill, cross-attention
        ],
    )
    def test_bias_and_mask_decomposed(
        self, rocmlir_session, fp32, layout, seq_q, seq_kv
    ):
        """The split with a projection bias and a key padding mask matches ORT.

        Batch entry 0 pads every key (length 0, or all-zero flags), so its rows
        are fully masked: every score takes the same filter, and the softmax
        must return the unmasked distribution as ORT does. Entry 1 pads some
        keys. f32 always splits; f16 splits where the merge runs, with the
        mask added to the f32 scores after the cast.
        """
        batch, num_heads, head_dim = 2, 2, 16
        hidden = num_heads * head_dim
        if layout == "1d":
            mask = np.array([0, seq_kv - 5], dtype=np.int32)
        else:
            mask = np.ones((batch, seq_kv), dtype=np.int32)
            mask[0, :] = 0
            mask[1, [2, 5, seq_kv - 1]] = 0
        model = _make_mha_model(
            batch,
            seq_q,
            seq_kv,
            num_heads,
            head_dim,
            fp32=fp32,
            bias_len=3 * hidden,
            mask_shape=list(mask.shape),
        )
        q, k, v = _qkv_inputs(batch, seq_q, seq_kv, num_heads, head_dim, fp32=fp32)
        bias = _bias_input(hidden).astype(np.float32 if fp32 else np.float16)
        actual, expected = rocmlir_session.run_sample(model, [q, k, v, bias, mask])
        decomposed = fp32 or _f16_merges(rocmlir_session)
        _expect_path(rocmlir_session, decomposed=decomposed)
        if decomposed and not fp32:
            # One attention kernel: the mask is an input of its scores
            # epilogue, and no softmax is left on the host.
            rocmlir_session.expect(merged=1, host=0)
        assert np.isfinite(actual[0]).all()
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize(
        "seq_q,seq_kv",
        [
            (1, 8),  # decode
            (16, 16),  # prefill, self-attention
            (4, 6),  # cross-attention
        ],
    )
    def test_projection_bias(self, model_runner, seq_q, seq_kv):
        """Distinct Q, K and V bias slices, on decode and prefill, batched."""
        batch, num_heads, head_dim = 2, 4, 16
        hidden = num_heads * head_dim
        model = _make_mha_model(
            batch, seq_q, seq_kv, num_heads, head_dim, bias_len=3 * hidden
        )
        q, k, v = _qkv_inputs(batch, seq_q, seq_kv, num_heads, head_dim)
        actual, expected = model_runner.run_sample(
            model, [q, k, v, _bias_input(hidden)]
        )
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("layout", ["1d", "2d", "3d"])
    @pytest.mark.parametrize(
        "seq_q,seq_kv,unidirectional",
        [
            (4, 6, 0),  # batched cross-attention
            (8, 8, 1),  # batched self-attention with the causal mask
        ],
    )
    def test_key_padding_mask(
        self, model_runner, layout, seq_q, seq_kv, unidirectional
    ):
        """Each mask layout on a batch of two, with and without causal masking."""
        batch, num_heads, head_dim = 2, 4, 16
        mask = _mask_input(layout, batch, seq_q, seq_kv)
        model = _make_mha_model(
            batch,
            seq_q,
            seq_kv,
            num_heads,
            head_dim,
            unidirectional=unidirectional,
            mask_shape=list(mask.shape),
        )
        q, k, v = _qkv_inputs(batch, seq_q, seq_kv, num_heads, head_dim)
        actual, expected = model_runner.run_sample(model, [q, k, v, mask])
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize(
        "seq_q,seq_kv,unidirectional",
        [
            (1, 4, 0),  # padding mask only
            (4, 4, 1),  # causal mask plus padding mask
        ],
    )
    def test_key_padding_mask_many_heads(
        self, model_runner, seq_q, seq_kv, unidirectional
    ):
        """B * N above the 65535 grid.y limit: both mask launches cover every head."""
        batch, num_heads, head_dim = 520, 128, 16
        mask = _mask_input("2d", batch, seq_q, seq_kv)
        model = _make_mha_model(
            batch,
            seq_q,
            seq_kv,
            num_heads,
            head_dim,
            unidirectional=unidirectional,
            mask_shape=list(mask.shape),
        )
        q, k, v = _qkv_inputs(batch, seq_q, seq_kv, num_heads, head_dim)
        actual, expected = model_runner.run_sample(model, [q, k, v, mask])
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    def test_bias_with_key_padding_mask(self, model_runner):
        """Both inputs together: the bias must not disturb the mask indexing."""
        batch, seq_q, seq_kv, num_heads, head_dim = 2, 4, 6, 4, 16
        hidden = num_heads * head_dim
        mask = _mask_input("2d", batch, seq_q, seq_kv)
        model = _make_mha_model(
            batch,
            seq_q,
            seq_kv,
            num_heads,
            head_dim,
            bias_len=3 * hidden,
            mask_shape=list(mask.shape),
        )
        q, k, v = _qkv_inputs(batch, seq_q, seq_kv, num_heads, head_dim)
        actual, expected = model_runner.run_sample(
            model, [q, k, v, _bias_input(hidden), mask]
        )
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    def test_oversized_score_tensor_merges(self, rocmlir_session, monkeypatch):
        """A score tensor past 32-bit offsets runs in the merged kernel.

        B=2, N=2, Sq=Skv=46341 is 8.6e9 scores, and Sq * Skv alone exceeds
        INT32_MAX by 4634. The split is taken only for the attention merge,
        which never writes the scores to memory, so the result must be right
        in every batch entry and head, at the first and the last rows. Entry 0
        pads the keys from 30000 on; entry 1 pads none. The inputs are a few
        MB. ORT on the CPU would need the 8.6e9 scores, so 32 query rows per
        batch entry and head are checked against a float64 reference.

        A small twin runs first: it checks the setup against ORT and shows
        whether the target merges f16. Where it does not, the op stays on the
        runtime kernel and the test is skipped.
        """
        monkeypatch.setenv("HIPDNN_EP_MHA_DECOMPOSE_PREFILL_MIN_SCORES", "1")
        batch, num_heads, head_dim, seq = 2, 2, 16, 46341
        hidden = num_heads * head_dim
        filter_value = -10000.0

        def build(seq, lengths):
            mask = np.array(lengths, dtype=np.int32)
            model = _make_mha_model(
                batch,
                seq,
                seq,
                num_heads,
                head_dim,
                mask_shape=list(mask.shape),
                mask_filter_value=filter_value,
            )
            # A range of 3 gives scores a spread of about 3 after the scale,
            # so each row weighs a few keys and a misread key shows.
            q, k, v = _qkv_inputs(batch, seq, seq, num_heads, head_dim, scale=3.0)
            return model, [q, k, v, mask]

        model, feeds = build(16, [10, 16])
        actual, expected = rocmlir_session.run_sample(model, feeds)
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)
        if not _f16_merges(rocmlir_session):
            pytest.skip("no f16 attention merge on this target")

        model, feeds = build(seq, [30000, seq])
        q, k, v, mask = feeds
        assert batch * num_heads * seq * seq > np.iinfo(np.uint32).max
        assert seq * seq > np.iinfo(np.int32).max
        actual = rocmlir_session.run(model, feeds)[0]
        _expect_path(rocmlir_session, decomposed=True)
        rocmlir_session.expect(merged=1, host=0)
        assert actual.shape == (batch, seq, hidden)

        rows = np.unique(np.linspace(0, seq - 1, 32).astype(np.int64))
        scale = 1.0 / np.sqrt(head_dim)
        for b in range(batch):
            for h in range(num_heads):
                head = slice(h * head_dim, (h + 1) * head_dim)
                scores = (
                    q[b, rows, head].astype(np.float64)
                    @ k[b, :, head].astype(np.float64).T
                ) * scale
                scores[:, mask[b] :] += filter_value
                probs = np.exp(scores - scores.max(axis=1, keepdims=True))
                probs /= probs.sum(axis=1, keepdims=True)
                expected = probs @ v[b, :, head].astype(np.float64)
                np.testing.assert_allclose(
                    actual[b, rows, head].astype(np.float64),
                    expected,
                    atol=1e-2,
                    rtol=1e-2,
                    err_msg=f"batch {b}, head {h}",
                )

    @pytest.mark.parametrize(
        "case",
        [
            "short_bias",  # 3 * hidden - 1 elements: the V slice would overrun
            "short_mask_2d",  # [B, S_kv - 1]
            "short_mask_3d",  # [B, S_q, S_kv - 1]
            "wrong_sq_mask_3d",  # [B, S_q + 1, S_kv]
            "kv_batch_1",  # key and value [1, S_kv, hidden] under a batch of 2
            "short_value_seq",  # value [B, S_kv - 1, hidden]
            "wide_key_hidden",  # key [B, S_kv, hidden + head_dim]
        ],
    )
    def test_malformed_extents_rejected(self, model_runner, case):
        """A bias, mask, key or value whose extents do not match must fail.

        A well-formed twin of each model runs first, so a failure below comes
        from the extents and not from the model or the setup. The key and value
        cases carry the bias, so the bias add would read past those buffers.
        """
        batch, seq_q, seq_kv, num_heads, head_dim = 2, 4, 6, 4, 16
        hidden = num_heads * head_dim
        q, k, v = _qkv_inputs(batch, seq_q, seq_kv, num_heads, head_dim)
        rng = np.random.default_rng(7)

        def build(bad):
            bias_len = None
            mask = None
            key_shape = [batch, seq_kv, hidden]
            value_shape = [batch, seq_kv, hidden]
            if case == "short_bias":
                bias_len = 3 * hidden - (1 if bad else 0)
            elif case == "short_mask_2d":
                mask = _mask_input("2d", batch, seq_q, seq_kv - (1 if bad else 0))
            elif case in ("short_mask_3d", "wrong_sq_mask_3d"):
                mask = _mask_input(
                    "3d",
                    batch,
                    seq_q + (1 if (bad and case == "wrong_sq_mask_3d") else 0),
                    seq_kv - (1 if (bad and case == "short_mask_3d") else 0),
                )
            else:
                bias_len = 3 * hidden
                if bad and case == "kv_batch_1":
                    key_shape[0] = value_shape[0] = 1
                elif bad and case == "short_value_seq":
                    value_shape[1] = seq_kv - 1
                elif bad:
                    key_shape[2] = hidden + head_dim
            model = _make_mha_model(
                batch,
                seq_q,
                seq_kv,
                num_heads,
                head_dim,
                bias_len=bias_len,
                mask_shape=None if mask is None else list(mask.shape),
                key_shape=key_shape,
                value_shape=value_shape,
            )
            kk = k if list(k.shape) == key_shape else _uniform(rng, key_shape)
            vv = v if list(v.shape) == value_shape else _uniform(rng, value_shape)
            feeds = [q, kk, vv]
            if bias_len is not None:
                feeds.append(_bias_input(hidden)[:bias_len])
            if mask is not None:
                feeds.append(mask)
            return model, feeds

        model, feeds = build(bad=False)
        actual, expected = model_runner.run_sample(model, feeds, name=f"{case}_ok")
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

        model, feeds = build(bad=True)
        sub = model_runner._next_subdir(f"{case}_bad")
        path = sub / "model.onnx"
        path.write_bytes(model.SerializeToString())
        with pytest.raises(Exception):
            model_runner.backend.run(str(path), feeds)

    # Causal only: it always takes the runtime kernel. A key padding mask is
    # split for the merged attention kernel on the rocMLIR path, which runs
    # this shape (test_oversized_score_tensor_merges).
    @pytest.mark.parametrize("masking", ["causal"])
    def test_oversized_score_plane_rejected(self, model_runner, capfd, masking):
        """A score plane past 32-bit strides must fail instead of narrowing.

        B=1, N=2, Sq=Skv=46341 makes Sq * Skv exceed INT32_MAX by 4634, so the
        decomposed path's softmax and mask strides would wrap and the second
        head would read outside the score buffer. The inputs are a few MB; the
        runtime has to refuse the shape before it sizes a workspace. A small
        twin of the same model runs first, so the failure comes from the
        extent and not from the model or the setup.
        """
        num_heads, head_dim = 2, 16
        hidden = num_heads * head_dim

        def build(seq):
            mask = (
                _mask_input("1d", 1, seq, seq)
                if masking == "key_padding_mask"
                else None
            )
            model = _make_mha_model(
                1,
                seq,
                seq,
                num_heads,
                head_dim,
                unidirectional=1 if masking == "causal" else 0,
                mask_shape=None if mask is None else list(mask.shape),
            )
            q, k, v = _qkv_inputs(1, seq, seq, num_heads, head_dim)
            feeds = [q, k, v] + ([] if mask is None else [mask])
            return model, feeds

        model, feeds = build(16)
        actual, expected = model_runner.run_sample(model, feeds, name=f"{masking}_ok")
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

        model, feeds = build(46341)
        assert feeds[0].shape == (1, 46341, hidden)
        sub = model_runner._next_subdir(f"{masking}_oversized")
        path = sub / "model.onnx"
        path.write_bytes(model.SerializeToString())
        capfd.readouterr()
        with pytest.raises(Exception):
            model_runner.backend.run(str(path), feeds)
        assert "score matrix is too large" in capfd.readouterr().err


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
