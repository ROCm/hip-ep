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
):
    """Build a self-/cross-attention MHA ONNX model (Q_K_V_BSNH fp16).

    Cross-attention is exercised when ``seq_q != seq_kv``. ``scale=0.0`` keeps
    the runtime default (``1/sqrt(head_dim)``) -- matches GQA's convention
    and the LIT e2e test.
    """
    hidden = num_heads * head_dim

    query = helper.make_tensor_value_info(
        "query", TensorProto.FLOAT16, [batch, seq_q, hidden]
    )
    key = helper.make_tensor_value_info(
        "key", TensorProto.FLOAT16, [batch, seq_kv, hidden]
    )
    value = helper.make_tensor_value_info(
        "value", TensorProto.FLOAT16, [batch, seq_kv, hidden]
    )
    output = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT16, [batch, seq_q, hidden]
    )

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


def _qkv_inputs(batch, seq_q, seq_kv, num_heads, head_dim, seed=42, scale=1.0):
    """Sample Q/K/V tensors with a small, reproducible range.

    A modest range (`scale` ~ 1.0) keeps softmax inside fp16's safe band and
    matches what natural attention scores look like during inference.
    """
    rng = np.random.default_rng(seed)
    hidden = num_heads * head_dim
    q = rng.uniform(-scale, scale, [batch, seq_q, hidden]).astype(np.float16)
    k = rng.uniform(-scale, scale, [batch, seq_kv, hidden]).astype(np.float16)
    v = rng.uniform(-scale, scale, [batch, seq_kv, hidden]).astype(np.float16)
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

    @pytest.mark.parametrize("head_dim", [160, 168, 200])
    def test_prefill_wide_head_dims(self, model_runner, head_dim):
        """Head dims past 128.

        160 (the 16x16 and 8x8 levels of the SD1.5 UNet) runs the BSND kernel.
        168 and 200 are past its 160 and pad to 176 and 208, which have no tile
        in the transposing kernel, so they run the decomposed path.
        """
        batch, seq, num_heads = 2, 64, 2
        model = _make_mha_model(batch, seq, seq, num_heads, head_dim)

        q, k, v = _qkv_inputs(batch, seq, seq, num_heads, head_dim)

        actual, expected = model_runner.run_sample(model, [q, k, v])
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize(
        "batch, seq_q, seq_kv, num_heads, head_dim",
        [
            (1, 96, 4500, 16, 64),
            (2, 80, 5000, 12, 72),
            (1, 72, 2100, 16, 128),
        ],
    )
    def test_flash_prefill_long_key_range(
        self, model_runner, batch, seq_q, seq_kv, num_heads, head_dim
    ):
        """Key ranges long enough that K and V are read per head.

        From 8 MiB of K per batch item the runtime transposes K and V to
        [B, N, S, H] and the BSND kernel reads those instead of the in-place
        layout. All shapes are just past that, and all end in a partial key
        tile and a partial query block; the second also pads its head dim
        (72 -> 80) and has two batch items, and the third runs the head-dim-128
        tile.

        Q and K are drawn wider than V so that the attention is peaked: an
        output row then depends on which keys its query matched, so K or V
        rows taken from the wrong head or position change it.
        """
        assert seq_kv * num_heads * head_dim * 2 >= 8 << 20
        model = _make_mha_model(batch, seq_q, seq_kv, num_heads, head_dim)

        rng = np.random.default_rng(7)
        hidden = num_heads * head_dim
        q = rng.uniform(-2.5, 2.5, [batch, seq_q, hidden]).astype(np.float16)
        k = rng.uniform(-2.5, 2.5, [batch, seq_kv, hidden]).astype(np.float16)
        v = rng.uniform(-1.0, 1.0, [batch, seq_kv, hidden]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [q, k, v])
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("seq_kv", [77, 300])
    @pytest.mark.parametrize("head_dim", [8, 24, 40, 56, 96])
    def test_flash_prefill_bsnd_tiles(self, model_runner, head_dim, seq_kv):
        """The BSND tiles the other tests do not reach.

        8, 24, 40, 56 and 96 pad to 16, 32, 48, 64 and 96; 77 keys take the
        32-key tile and 300 the 64-key one (d_pad <= 64). 200 queries end in a
        partial query block, and 3 heads catch a wrong head stride.
        """
        batch, seq_q, num_heads = 2, 200, 3
        model = _make_mha_model(batch, seq_q, seq_kv, num_heads, head_dim)
        q, k, v = _qkv_inputs(batch, seq_q, seq_kv, num_heads, head_dim)

        actual, expected = model_runner.run_sample(model, [q, k, v])
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize(
        "seq_q, seq_kv, head_dim",
        [
            (1024, 1024, 40),  # first complete long tile range
            (1025, 1088, 40),  # last query block has one valid query
            (1023, 1024, 40),  # short query range
            (1024, 1025, 40),  # last key tile needs masking
            (1024, 1024, 48),  # same WMMA width, no padding
        ],
    )
    def test_flash_prefill_bsnd_d40(self, model_runner, seq_q, seq_kv, head_dim):
        """Check full-tile dispatch and its masked neighbors with peaked scores."""
        batch, num_heads = 2, 2
        model = _make_mha_model(batch, seq_q, seq_kv, num_heads, head_dim)
        q, k, v = _qkv_inputs(batch, seq_q, seq_kv, num_heads, head_dim, scale=2.5)
        actual, expected = model_runner.run_sample(model, [q, k, v])
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("head_dim, scale", [(36, 0.0), (64, -0.125)])
    def test_flash_prefill_bsnd_declined(self, model_runner, head_dim, scale):
        """Shapes the BSND kernel declines run the transposing kernel: a head
        dim that is not a multiple of 8, and a negative scale.

        Inputs in [-3, 3] make a query's scaled scores span more than 16 in
        log2 units. The BSND kernel takes its running max before the scale, so
        with a negative scale its fp16 probabilities would overflow.
        """
        batch, seq, num_heads = 1, 128, 4
        model = _make_mha_model(batch, seq, seq, num_heads, head_dim, scale=scale)
        q, k, v = _qkv_inputs(batch, seq, seq, num_heads, head_dim, scale=3.0)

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
