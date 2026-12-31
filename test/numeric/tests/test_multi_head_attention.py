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
):
    """Build a self-/cross-attention MHA ONNX model (Q_K_V_BSNH).

    Cross-attention is exercised when ``seq_q != seq_kv``. ``scale=0.0`` keeps
    the runtime default (``1/sqrt(head_dim)``) -- matches GQA's convention
    and the LIT e2e test. ``fp32=True`` selects float tensors. The runtime
    kernel accepts fp16 only; float is rejected when lowering.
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
        mask_filter_value=-10000.0,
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

    @pytest.mark.parametrize("head_dim", [8, 40, 80, 104, 120, 128, 136, 160])
    def test_flash_prefill_bsnd_output_groups(self, model_runner, head_dim):
        """Every 8-channel store must contain both WMMA accumulator parities.

        One key makes the expected output exactly V for every query. Distinct,
        exactly representable channels expose a swapped half-wave or a missing
        last group; query 128 is alone in the last tile.
        """
        batch, seq_q, num_heads = 2, 129, 3
        model = _make_mha_model(batch, seq_q, 1, num_heads, head_dim)
        q, k, v = _qkv_inputs(batch, seq_q, 1, num_heads, head_dim)
        v[:] = np.arange(v.size, dtype=np.float16).reshape(v.shape) / 1024
        actual, expected = model_runner.run_sample(model, [q, k, v])
        compare_outputs(actual, expected, atol=0, rtol=0, cos_threshold=0.999)

    @pytest.mark.parametrize(
        "batch, seq_q, seq_kv, num_heads, head_dim",
        [
            (1, 512, 512, 4, 128),  # first complete 8-wave tile range
            (2, 512, 544, 2, 128),  # odd tile count, distinct batches and heads
            (1, 512, 4096, 8, 128),  # exactly 8 MiB of K, transposed K/V
            (1, 384, 512, 2, 128),  # aligned, too few queries
            (1, 512, 480, 2, 128),  # aligned, too few keys
            (1, 513, 512, 2, 128),  # partial query block
            (1, 512, 513, 2, 128),  # partial key tile
            (1, 512, 512, 2, 120),  # padded to 128, must not read channel 120
            (1, 2048, 77, 2, 128),  # long queries, short cross-attention
        ],
    )
    def test_flash_prefill_bsnd_d128(
        self, model_runner, batch, seq_q, seq_kv, num_heads, head_dim
    ):
        """Exercise the exact d128 tile and its masked neighbors with peaked scores."""
        model = _make_mha_model(batch, seq_q, seq_kv, num_heads, head_dim)
        q, k, v = _qkv_inputs(batch, seq_q, seq_kv, num_heads, head_dim, scale=2.5)
        actual, expected = model_runner.run_sample(model, [q, k, v])
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize(
        "seq_q, seq_kv, head_dim",
        [
            (4096, 4096, 40),  # first complete long tile range
            (4097, 4160, 40),  # last query block has one valid query
            (4095, 4096, 40),  # short query range
            (4096, 4032, 40),  # aligned, too few keys
            (4096, 4097, 40),  # last key tile needs masking
            (4096, 4096, 48),  # same WMMA width, no padding
        ],
    )
    def test_flash_prefill_bsnd_d40(self, model_runner, seq_q, seq_kv, head_dim):
        """Check the full tile and its masked neighbors with peaked scores."""
        # The native test covers multiple batches and heads in both K/V
        # layouts. Keep the CPU reference's quadratic score buffer to one head.
        batch, num_heads = 1, 1
        model = _make_mha_model(batch, seq_q, seq_kv, num_heads, head_dim)
        q, k, v = _qkv_inputs(batch, seq_q, seq_kv, num_heads, head_dim, scale=2.5)
        actual, expected = model_runner.run_sample(model, [q, k, v])
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize(
        "seq_q, seq_kv, head_dim",
        [
            (256, 256, 64),  # whole 64-key tiles and query blocks
            (200, 300, 64),  # partial last key tile, waves without a query
            (2752, 200, 64),  # 258 query blocks: past the read-ahead
            (129, 77, 64),  # 32-key tiles
            (65, 128, 64),  # last short-key length
            (65, 129, 64),  # one key in the first read-ahead tail
            (200, 300, 72),  # half of the last WMMA tile is padding
            (130, 33, 72),  # one key in the last tile
            (17, 65, 72),  # reuse the first V buffer with two empty query waves
            (257, 257, 80),
            (200, 320, 96),
        ],
    )
    def test_flash_prefill_bsnd_stream(self, model_runner, seq_q, seq_kv, head_dim):
        """Head dims whose tiles read K from memory on Strix Halo.

        Peaked scores and 3 heads make an output row depend on which key, head
        and tile its K and V came from.
        """
        batch, num_heads = 2, 3
        model = _make_mha_model(batch, seq_q, seq_kv, num_heads, head_dim)
        q, k, v = _qkv_inputs(batch, seq_q, seq_kv, num_heads, head_dim, scale=2.5)
        actual, expected = model_runner.run_sample(model, [q, k, v])
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    def test_flash_prefill_bsnd_padding_is_not_the_next_head(self, model_runner):
        """K past a padded head dim must be zero, not whatever follows it.

        In [B, S, N, H] that is the next head. Finite values there would go
        unnoticed, because they meet Q's zero padding; an infinity turns every
        score of the first head into NaN.
        """
        batch, seq, num_heads, head_dim = 1, 100, 2, 72
        model = _make_mha_model(batch, seq, seq, num_heads, head_dim)
        q, k, v = _qkv_inputs(batch, seq, seq, num_heads, head_dim)
        k[..., head_dim : head_dim + 8] = np.inf
        actual, expected = model_runner.run_sample(model, [q, k, v])
        compare_outputs(
            [out[..., :head_dim] for out in actual],
            [out[..., :head_dim] for out in expected],
            atol=1e-2,
            rtol=1e-2,
            cos_threshold=0.999,
        )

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


class TestMultiHeadAttentionBiasAndMask:
    """Projection bias and key_padding_mask, checked against ORT on the CPU.

    The model runner disables CPU fallback, so the runtime kernel computes the
    actual values.
    """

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

    @pytest.mark.parametrize("masking", ["key_padding_mask", "causal"])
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

    def test_causal_plane_rounding_rejected(self, model_runner, capfd):
        """A causal plane that fits in int32 but not in (plane + 255) must fail.

        Sq=30783 and Skv=69762 give Sq * Skv = 2147483646, one below
        INT32_MAX, so the stride check alone accepts it. The causal launcher
        then computes (Sq * Skv + 255) in a signed int and overflows. The
        inputs are a few MB; the runtime refuses the shape before sizing the
        score workspace. A small twin runs first.
        """
        num_heads, head_dim = 1, 16

        def build(seq_q, seq_kv):
            model = _make_mha_model(
                1, seq_q, seq_kv, num_heads, head_dim, unidirectional=1
            )
            q, k, v = _qkv_inputs(1, seq_q, seq_kv, num_heads, head_dim)
            return model, [q, k, v]

        model, feeds = build(16, 16)
        actual, expected = model_runner.run_sample(model, feeds, name="causal_ok")
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

        model, feeds = build(30783, 69762)
        sub = model_runner._next_subdir("causal_rounding")
        path = sub / "model.onnx"
        path.write_bytes(model.SerializeToString())
        capfd.readouterr()
        with pytest.raises(Exception):
            model_runner.backend.run(str(path), feeds)
        assert "score matrix is too large" in capfd.readouterr().err

    def test_empty_key_padding_mask_rejected(self, model_runner, capfd):
        """An empty [B, 0] mask must fail, not run unmasked.

        An empty tensor arrives with a null device pointer. The runtime must
        still see that a mask was supplied, so the mask extents are checked
        and the call is refused.
        """
        batch, seq_q, seq_kv, num_heads, head_dim = 1, 1, 4, 2, 16
        q, k, v = _qkv_inputs(batch, seq_q, seq_kv, num_heads, head_dim)
        model = _make_mha_model(
            batch,
            seq_q,
            seq_kv,
            num_heads,
            head_dim,
            mask_shape=[batch, 0],
        )
        feeds = [q, k, v, np.zeros((batch, 0), np.int32)]
        sub = model_runner._next_subdir("empty_mask")
        path = sub / "model.onnx"
        path.write_bytes(model.SerializeToString())
        capfd.readouterr()
        with pytest.raises(Exception):
            model_runner.backend.run(str(path), feeds)
        assert "unsupported key_padding_mask" in capfd.readouterr().err

    def test_empty_bias_rejected(self, model_runner, capfd):
        """An empty bias must fail, not be taken as no bias.

        An empty tensor arrives with a null pointer, the same as an absent
        bias. The lowering sends its length as -1 so the runtime refuses it.
        """
        batch, seq_q, seq_kv, num_heads, head_dim = 1, 1, 4, 2, 16
        q, k, v = _qkv_inputs(batch, seq_q, seq_kv, num_heads, head_dim)
        model = _make_mha_model(batch, seq_q, seq_kv, num_heads, head_dim, bias_len=0)
        feeds = [q, k, v, np.zeros((0,), np.float16)]
        sub = model_runner._next_subdir("empty_bias")
        path = sub / "model.onnx"
        path.write_bytes(model.SerializeToString())
        capfd.readouterr()
        with pytest.raises(Exception):
            model_runner.backend.run(str(path), feeds)
        assert "bias must be a rank-1 tensor" in capfd.readouterr().err

    def test_decode_batch_over_grid_limit(self, model_runner):
        """A decode with B above 65535 runs: no transpose launches with grid.y=B.

        Sq = Skv = 1 skips the flash kernel and all four transposes, so the
        batch is not limited by the 65535 grid cap. With one key the softmax
        is 1 and each output row is its value.
        """
        batch, num_heads, head_dim = 65536, 1, 16
        model = _make_mha_model(batch, 1, 1, num_heads, head_dim)
        q, k, v = _qkv_inputs(batch, 1, 1, num_heads, head_dim)
        actual, expected = model_runner.run_sample(model, [q, k, v])
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    def test_prefill_batch_over_grid_limit_rejected(self, model_runner, capfd):
        """A prefill with B above 65535 still fails: its transposes use grid.y=B."""
        batch, seq, num_heads, head_dim = 65536, 2, 1, 16
        model = _make_mha_model(batch, seq, seq, num_heads, head_dim)
        feeds = list(_qkv_inputs(batch, seq, seq, num_heads, head_dim))
        sub = model_runner._next_subdir("prefill_batch_grid")
        path = sub / "model.onnx"
        path.write_bytes(model.SerializeToString())
        capfd.readouterr()
        with pytest.raises(Exception):
            model_runner.backend.run(str(path), feeds)
        assert "transpose grid" in capfd.readouterr().err
