#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Tests for the MatMulNBits custom op (com.microsoft).

MatMulNBits performs matrix multiplication with N-bit quantized weights.
Weights are stored as uint8 (4-bit packed) with per-block f16 scales.

Two model families are covered:

GPT-OSS-20B (block_size = 32, accuracy_level = 4):
  hidden = 2880, attn_hidden = 4096 (num_heads * head_dim)
  qkv_out = 5120 (q: 4096, k: 512, v: 512 fused)
  num_experts = 32 (router output)
  vocab = 201088 (lm_head output)

  Scale magnitudes (from real model weights):
    qkv:     |scale| mean ~ 0.021,  max ~ 0.25
    o_proj:  |scale| mean ~ 0.002,  max ~ 0.39
    router:  |scale| mean ~ 0.008,  max ~ 0.03
    lm_head: |scale| mean ~ 0.002,  max ~ 0.01

Llama-3.1-8B AWQ-int4-g128 (block_size = 128, accuracy_level = 4):
  hidden = 4096, kv_hidden = 1024, head_dim = 128 (32 Q / 8 KV heads, GQA 4:1)
  intermediate = 14336 (SwiGLU MLP)
  vocab = 128256 (lm_head output)

  Shapes per decoder layer (K -> N):
    q_proj / o_proj      : 4096 ->  4096
    k_proj / v_proj      : 4096 ->  1024
    gate_proj / up_proj  : 4096 -> 14336
    down_proj            : 14336 -> 4096
    lm_head              : 4096 -> 128256
"""

import numpy as np
import pytest
from ml_dtypes import bfloat16
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes


@pytest.mark.parametrize("rows,k", [(1, 32), (7, 33), (7, 256), (16, 31)])
@pytest.mark.parametrize(
    "dtype,element_type,positive_bits",
    [
        (
            np.float16,
            TensorProto.FLOAT16,
            [0x0001, 0x03FF, 0x0400, 0x1001, 0x3555, 0x3C01, 0x4800],
        ),
        (
            bfloat16,
            TensorProto.BFLOAT16,
            [0x0080, 0x1001, 0x3555, 0x3F81, 0x4800, 0x7001],
        ),
    ],
    ids=["fp16", "bf16"],
)
def test_int4_weight_rounding(
    model_runner, rows, k, dtype, element_type, positive_bits
):
    scale_bits = np.array(
        positive_bits,
        dtype=np.uint16,
    )
    scale_values = np.concatenate((scale_bits, scale_bits | np.uint16(0x8000))).view(
        dtype
    )
    byte = np.tile(np.arange(256, dtype=np.uint8), len(scale_values))
    scale = np.repeat(scale_values, 256)
    n, groups = len(byte), (k + 31) // 32
    group_bytes = byte[:, None] ^ np.arange(groups, dtype=np.uint8)[None, :]
    packed = np.broadcast_to(group_bytes[:, :, None], (n, groups, 16)).copy()
    scales = np.stack([np.roll(scale, group) for group in range(groups)], axis=1)
    column_bytes = np.repeat(group_bytes, 32, axis=1)[:, :k]
    codes = np.where(np.arange(k) % 2, column_bytes >> 4, column_bytes & 15)
    dense = (codes.astype(np.float32) - 8) * np.repeat(
        scales.astype(np.float32), 32, axis=1
    )[:, :k]
    dense = dense.astype(dtype)
    source = np.zeros((rows, k), dtype=np.float32)
    columns = np.arange(rows) * 7 % k
    columns[0] = k - 1
    if rows > 2:
        columns[1:3] = [min(31, k - 1), min(32, k - 1)]
    source[np.arange(rows), columns] = 1
    graph = helper.make_graph(
        [
            helper.make_node("Cast", ["X"], ["typed_X"], to=element_type),
            helper.make_node(
                "MatMulNBits",
                ["typed_X", "packed", "scales"],
                ["typed_Y"],
                domain="com.microsoft",
                K=k,
                N=n,
                bits=4,
                block_size=32,
            ),
            helper.make_node("Cast", ["typed_Y"], ["Y"], to=TensorProto.FLOAT),
        ],
        "packed_weight_rounding",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [rows, k])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [rows, n])],
        initializer=[
            numpy_helper.from_array(packed, "packed"),
            helper.make_tensor(
                "scales", element_type, scales.shape, scales.tobytes(), raw=True
            ),
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 21),
            helper.make_opsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 10
    reference = helper.make_model(
        helper.make_graph(
            [helper.make_node("MatMul", ["X", "dense"], ["Y"])],
            "independent_rounded_weights",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [rows, k])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [rows, n])],
            initializer=[numpy_helper.from_array(dense.T.astype(np.float32), "dense")],
        ),
        opset_imports=[helper.make_opsetid("", 21)],
    )
    reference.ir_version = 10
    actual, expected = model_runner.run_sample(
        model, [source], reference="cpu", reference_model=reference
    )
    np.testing.assert_array_equal(
        actual[0].view(np.uint32), expected[0].view(np.uint32)
    )


@pytest.mark.parametrize("rows", [16, 17])
def test_fp16_scales_preserve_rounding_across_gemv_boundary(model_runner, rows):
    k, n = 32, 8
    packed = np.full((n, 1, 16), 0x88, dtype=np.uint8)
    packed[:, 0, 0] = 0x8B
    scales = np.full((n, 1), 1.0003999471664429, dtype=np.float32).astype(np.float16)
    source = np.zeros((rows, k), dtype=np.float32)
    source[:, 0] = 1
    dense = np.zeros((k, n), dtype=np.float32)
    dense[0] = (
        (np.float32(3) * scales[:, 0].astype(np.float32))
        .astype(np.float16)
        .astype(np.float32)
    )
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Cast", ["X"], ["typed_X"], to=TensorProto.FLOAT16),
                helper.make_node(
                    "MatMulNBits",
                    ["typed_X", "packed", "scales"],
                    ["typed_Y"],
                    domain="com.microsoft",
                    K=k,
                    N=n,
                    bits=4,
                    block_size=32,
                ),
                helper.make_node("Cast", ["typed_Y"], ["Y"], to=TensorProto.FLOAT),
            ],
            "fp16_scale_boundary",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [rows, k])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [rows, n])],
            initializer=[
                numpy_helper.from_array(packed, "packed"),
                numpy_helper.from_array(scales, "scales"),
            ],
        ),
        opset_imports=[
            helper.make_opsetid("", 21),
            helper.make_opsetid("com.microsoft", 1),
        ],
    )
    reference = helper.make_model(
        helper.make_graph(
            [helper.make_node("MatMul", ["X", "dense"], ["Y"])],
            "fp16_rounded_scale_reference",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [rows, k])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [rows, n])],
            initializer=[numpy_helper.from_array(dense, "dense")],
        ),
        opset_imports=[helper.make_opsetid("", 21)],
    )
    model.ir_version = reference.ir_version = 10
    actual, expected = model_runner.run_sample(
        model, [source], reference="cpu", reference_model=reference
    )
    np.testing.assert_array_equal(
        actual[0].view(np.uint32), expected[0].view(np.uint32)
    )


# 1 is the row-major GEMV, 128 the WMMA path. 2/7/15 cover the tier between
# them, where M is below the 16-row WMMA fragment so every tile is a partial
# one -- the case that depends on the bounds-checked kernel variant.
SEQ_LENS = [1, 2, 7, 15, 128]

# --- GPT-OSS-20B constants ---
HIDDEN = 2880
ATTN_HIDDEN = 4096
QKV_OUT = 5120
NUM_EXPERTS = 32
VOCAB = 201088

BITS = 4
BLOCK_SIZE = 32

# --- Llama-3.1-8B AWQ-int4-g128 constants ---
# Source: Llama-3.1-8B-awq-g128-int4-onnx-directml/model.onnx
LLAMA_HIDDEN = 4096
LLAMA_KV_HIDDEN = 1024
LLAMA_INTERMEDIATE = 14336
LLAMA_VOCAB = 128256
LLAMA_BLOCK_SIZE = 128

# --- Qwen3.5 mixed bits=4 / bits=8 model constants ---
# Two real Qwen3.5 model variants ship with mixed-precision MatMulNBits
# graphs.  Both default to zero_point=128 (no explicit zp tensor) and
# block_size=128 for every 8-bit op, so a single shared block size and
# bits constant cover both models.  Per-model shape constants live with
# the corresponding test sections below.
QWEN_INT8_BLOCK_SIZE = 128
QWEN_INT8_BITS = 8

# Sequence lengths exercised for every int8 case below -- capped to the
# project-wide {1, 128} sweep used everywhere else in this suite.
QWEN_INT8_SEQ_LENS = [1, 128]

# --- Qwen3.5-35B-A3B int4_rtn_128gs (MoE) ---
# Source: Qwen3.5-35B-A3B_int4_rtn_128gs_cuda/text.onnx -- the model
# mixes bits=4 (241 ops) and bits=8 (150 ops) in the same graph.  The
# 8-bit ops cluster around four shapes (K, N, block_size):
#   (2048,   32, 128) x60  -- MoE router-style narrow-N projection
#   (2048, 8192, 128) x30  -- MoE expert up_proj-style fan-out
#   (2048, 4096, 128) x30  -- attention out / fan-in projection
#   (4096, 2048, 128) x30  -- attention QKV / fan-in projection
QWEN_35B_INT8_HIDDEN = 2048

# --- Qwen3.5-9B-rtn-int4-int8-128gs (dense) ---
# Source: Qwen3.5-9B-rtn-int4-int8-128gs-fp16-onnx-gpu/text.onnx -- the
# model leans even more heavily on bits=8 (192 of 249 MatMulNBits ops,
# 77%).  All bits=8 ops use block_size=128 and default zp=128.  Five
# unique shapes are observed; together they exercise both the very
# wide-N (12288 = 3 * intermediate) and very wide-K (12288, down_proj)
# accumulation paths the 35B suite doesn't reach:
#   (4096,    32, 128) x48  -- router-style narrow-N
#   (4096,  4096, 128) x48  -- attention projection (square)
#   (4096,  8192, 128) x24  -- gate / up_proj fan-out
#   (4096, 12288, 128) x48  -- combined gate_up fan-out
#   (12288, 4096, 128) x24  -- down_proj wide-K accumulation
QWEN_9B_INT8_HIDDEN = 4096
QWEN_9B_INT8_INTERMEDIATE = 12288

# --- Qwen3.8-Flash-Next (bits=4, block_size=32, symmetric) ---
# Source: the Qwen3.8-Flash-Next text graph. Speculative verify runs these at
# M = 1..8 rows, the band the W4A8 dp4a kernels own with
# HIPDNN_EP_MATMUL_DP4A_MAX_M=8:
#   (320, 10240) x97  -- hyper-connection input_mix_weight_up (small K)
#   (2560, 16384) x36 -- linear-attention qkv_z_proj (tile_m=8 band at M>=5)
#   (640, 2560) x48   -- mlp down_proj (small-K kernel from M=5)
#   (10240, 324) x96  -- hyper-connection input_mix_down (320 K-groups per row)
FLASH_NEXT_HC_RANK = 320
FLASH_NEXT_HC_WIDTH = 10240
FLASH_NEXT_HIDDEN = 2560
FLASH_NEXT_QKVZ = 16384
FLASH_NEXT_MLP_RANK = 640
FLASH_NEXT_HC_DOWN = 324
FLASH_NEXT_VERIFY_ROWS = [1, 2, 3, 4, 5, 6, 7, 8]


def _make_matmul_nbits_model(
    batch: int,
    seq_len: int,
    K: int,
    N: int,
    scale_range: tuple[float, float] = (-0.05, 0.05),
    bits: int = 4,
    block_size: int = 32,
    accuracy_level: int = 4,
    seed: int = 42,
    fp32: bool = False,
    zero_points: np.ndarray | None = None,
):
    """Build a MatMulNBits ONNX model with random quantized weights.

    For bits=4 the weight tensor is packed two-nibbles-per-byte:
        Weight   shape: [N, ceil(K / block_size), block_size // 2]
        Scales   shape: [N, ceil(K / block_size)]

    For bits=8 each weight is one byte (no packing):
        Weight   shape: [N, ceil(K / block_size), block_size]
        Scales   shape: [N, ceil(K / block_size)]

    ``scale_range`` controls the uniform distribution used to generate
    per-block quantization scales -- set it to match the target projection.

    ``fp32``: when True, X/Y and the scales initializer are fp32 instead of
    fp16 (ONNX MatMulNBits allows either dtype for scales, independent of the
    packed-weight dtype -- e.g. the PSU_MF_LORA lm_head submodel uses fp32
    activations with fp32 scales). Regression coverage for the bug where the
    HIP EP always read `scales` as raw fp16 regardless of its actual dtype,
    producing NaN/Inf logits for fp32-scale models.

    ``zero_points``: optional f16 per-block zero points, shape
    ``[N, ceil(K / block_size)]``. Omitted means the op's default of 8.
    A uint8 nibble-packed zero point is a different path and is not
    accepted here.
    """
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")

    n_blocks = (K + block_size - 1) // block_size
    if bits == 4:
        weights_per_byte = 2
        weight_name = "weight_Q4"
    else:
        weights_per_byte = 1
        weight_name = "weight_Q8"
    bytes_per_block = block_size // weights_per_byte

    onnx_dtype = TensorProto.FLOAT if fp32 else TensorProto.FLOAT16
    np_dtype = np.float32 if fp32 else np.float16

    x = helper.make_tensor_value_info(
        "X",
        onnx_dtype,
        [batch, seq_len, K],
    )
    y = helper.make_tensor_value_info(
        "Y",
        onnx_dtype,
        [batch, seq_len, N],
    )

    rng = np.random.default_rng(seed)
    q_weight = rng.integers(
        0,
        256,
        [N, n_blocks, bytes_per_block],
        dtype=np.uint8,
    )
    scales = rng.uniform(
        scale_range[0],
        scale_range[1],
        [N, n_blocks],
    ).astype(np_dtype)

    initializers = [
        numpy_helper.from_array(q_weight, name=weight_name),
        numpy_helper.from_array(scales, name="weight_scales"),
    ]
    node_inputs = ["X", weight_name, "weight_scales"]
    if zero_points is not None:
        if zero_points.shape != (N, n_blocks) or zero_points.dtype != np.float16:
            raise ValueError(
                "zero_points must be f16 with shape [N, ceil(K / block_size)]"
            )
        initializers.append(
            numpy_helper.from_array(zero_points, name="weight_zero_points")
        )
        node_inputs.append("weight_zero_points")

    node = helper.make_node(
        "MatMulNBits",
        node_inputs,
        ["Y"],
        domain="com.microsoft",
        K=K,
        N=N,
        bits=bits,
        block_size=block_size,
        accuracy_level=accuracy_level,
    )

    ms_opset = helper.make_opsetid("com.microsoft", 1)
    model = make_model_from_nodes(
        [node],
        [x],
        [y],
        initializers=initializers,
        opset=21,
        extra_opsets=[ms_opset],
    )
    model.ir_version = 10
    return model


class TestMatMulNBits:
    @pytest.mark.parametrize(
        "batch,rows,K,N,with_bias",
        [
            (1, 1, 5120, 10240, True),
            (1, 2, 5120, 5120, False),
            (1, 3, 65, 35, True),
            (1, 7, 128, 35, True),
            (2, 4, 65, 17, False),
            (1, 9, 128, 35, True),
            (1, 16, 65, 16387, True),
            (1, 17, 128, 35, False),
            (1, 32, 65, 35, True),
            (1, 33, 65, 16387, True),
            (1, 512, 65, 16387, False),
        ],
    )
    def test_matmul_nbits_fp32_small_m(
        self, model_runner, batch, rows, K, N, with_bias
    ):
        """Keep FP32 boundaries across fused decode and tiled-GEMM dispatch."""
        model = _make_matmul_nbits_model(
            batch, rows, K, N, scale_range=(-0.01, 0.01), fp32=True
        )
        rng = np.random.default_rng(73)
        x = rng.uniform(-1, 1, [batch, rows, K]).astype(np.float32)
        bias = rng.uniform(-0.1, 0.1, N).astype(np.float32)
        if with_bias:
            model.graph.node[0].input.extend(["", "", "bias"])
            model.graph.initializer.append(numpy_helper.from_array(bias, name="bias"))

        constants = {
            tensor.name: numpy_helper.to_array(tensor)
            for tensor in model.graph.initializer
        }
        packed = constants["weight_Q4"]
        codes = np.empty([N, (K + 31) // 32, 32], dtype=np.float32)
        codes[:, :, ::2] = (packed & 15).astype(np.float32) - 8
        codes[:, :, 1::2] = (packed >> 4).astype(np.float32) - 8
        weights = (codes * constants["weight_scales"][:, :, None]).reshape(N, -1)[:, :K]
        reference = x @ weights.T
        if with_bias:
            reference += bias
        actual, _ = model_runner.run_sample(model, [x])
        np.testing.assert_allclose(actual[0], reference, atol=3e-5, rtol=3e-5)

    @pytest.mark.parametrize(
        "K,N",
        [
            (64, 32),
            (128, 64),
        ],
    )
    def test_matmul_nbits(self, model_runner, K, N):
        """MatMulNBits with small shapes for fast sanity checking."""
        model = _make_matmul_nbits_model(1, 4, K, N, scale_range=(-0.05, 0.05))

        rng = np.random.default_rng(99)
        x = rng.uniform(-1, 1, [1, 4, K]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2)

    @pytest.mark.parametrize("explicit_zp", [False, True])
    def test_matmul_nbits_rocmlir_fused(self, model_runner, monkeypatch, explicit_zp):
        """Static bits=4 MatMulNBits with the rocMLIR pipeline forced on.

        FileCheck covers the outlined IR only. This executes that path,
        including the omitted zero point (inline 8) and an explicit f16
        zero point, one value per block. Packed uint8 zero points stay on
        the custom kernel and are not part of this case.
        """
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR", "1")
        K, N, block_size = 32, 16, 32
        n_blocks = K // block_size
        zp = None
        if explicit_zp:
            zp = (
                np.random.default_rng(7)
                .integers(0, 16, [N, n_blocks])
                .astype(np.float16)
            )
        model = _make_matmul_nbits_model(
            1,
            1,
            K,
            N,
            scale_range=(-0.05, 0.05),
            block_size=block_size,
            seed=7,
            zero_points=zp,
        )
        x = np.random.default_rng(99).uniform(-1, 1, [1, 1, K]).astype(np.float16)
        actual, expected = model_runner.run_sample(model, [x])
        assert np.isfinite(actual[0]).all()
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2)

    @pytest.mark.parametrize("seq_len", [1, 8, 64])
    def test_matmul_nbits_fp32_activation_fp32_scale(self, model_runner, seq_len):
        """fp32 activation + fp32 scale (PSU_MF_LORA lm_head shape/dtype).

        Regression test: ONNX MatMulNBits allows `scales` to be fp16 or fp32
        independent of the packed-weight dtype. The HIP EP used to always
        read `scales` as raw fp16 regardless of its declared dtype, so a
        fp32-scale model (e.g. PSU_MF_LORA_lm_head.onnx: fp32 hidden states,
        fp32 scales, K=2048, N=200029, bits=4, block_size=32) produced
        NaN/Inf logits on GPU while the CPU EP was correct. Uses a smaller N
        than the real model to keep the test fast.
        """
        K, N = 64, 256
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            K,
            N,
            scale_range=(-0.01, 0.01),
            fp32=True,
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-1, 1, [1, seq_len, K]).astype(np.float32)

        actual, expected = model_runner.run_sample(model, [x])
        assert np.isfinite(actual[0]).all(), "GPU EP produced NaN/Inf logits"
        compare_outputs(actual, expected, atol=2e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("seq_len", SEQ_LENS)
    def test_matmul_nbits_qkv_gpt_oss_shape(self, model_runner, seq_len):
        """QKV fused projection: [1, S, 2880] -> [1, S, 5120].

        Input: post-layernorm hidden states (~ normalised, range [-1, 1]).
        Scales: mean |s| ~ 0.021, max ~ 0.25 (widest among projections).
        """
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            HIDDEN,
            QKV_OUT,
            scale_range=(-0.05, 0.05),
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-0.5, 0.5, [1, seq_len, HIDDEN]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=5e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("seq_len", SEQ_LENS)
    def test_matmul_nbits_o_proj_gpt_oss_shape(self, model_runner, seq_len):
        """Output projection: [1, S, 4096] -> [1, S, 2880].

        Input: post-attention hidden states (range [-2, 2]).
        Scales: mean |s| ~ 0.002, but sparse outliers up to 0.39.
        Larger K (4096) means more accumulation error.
        """
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            ATTN_HIDDEN,
            HIDDEN,
            scale_range=(-0.01, 0.01),
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-2, 2, [1, seq_len, ATTN_HIDDEN]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=5e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("seq_len", SEQ_LENS)
    def test_matmul_nbits_router_gpt_oss_shape(self, model_runner, seq_len):
        """MoE router: [1, S, 2880] -> [1, S, 32].

        Input: post-layernorm hidden states (range [-1, 1]).
        Scales: small, mean |s| ~ 0.008, max ~ 0.03.
        Small N (32) so output is compact.
        """
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            HIDDEN,
            NUM_EXPERTS,
            scale_range=(-0.03, 0.03),
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-0.5, 0.5, [1, seq_len, HIDDEN]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=2e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("seq_len", range(1, 8))
    def test_matmul_nbits_single_column(self, model_runner, seq_len):
        """N=1 projection: [1, S, 2560] -> [1, S, 1] (Qwen3.8-Flash-Next).

        No small-M config is as narrow as N=1, so the dp4a kernel runs its
        fallback config, whose tile_m=4 needs two row blocks at M=5..7.
        """
        K = 2560
        model = _make_matmul_nbits_model(1, seq_len, K, 1, scale_range=(-0.03, 0.03))

        rng = np.random.default_rng(99)
        x = rng.uniform(-1, 1, [1, seq_len, K]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=2e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("seq_len", SEQ_LENS)
    def test_matmul_nbits_lm_head_gpt_oss_shape(self, model_runner, seq_len):
        """LM head (vocab projection): [1, S, 2880] -> [1, S, 201088].

        Input: post-final-layernorm hidden states (range [-1, 1]).
        Scales: very small, mean |s| ~ 0.002, max ~ 0.01.
        WARNING: ~310 MB of quantized weight initializers.
        """
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            HIDDEN,
            VOCAB,
            scale_range=(-0.01, 0.01),
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-1, 1, [1, seq_len, HIDDEN]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=2e-2, rtol=1e-2, cos_threshold=0.999)

    # ------------------------------------------------------------------
    # Qwen3.8-Flash-Next verify-width shapes (bits=4, block_size=32)
    # ------------------------------------------------------------------

    @pytest.mark.parametrize("seq_len", FLASH_NEXT_VERIFY_ROWS)
    def test_matmul_nbits_hc_weight_up_flash_next_shape(self, model_runner, seq_len):
        """Hyper-connection input_mix_weight_up: [1, S, 320] -> [1, S, 10240].

        K = 320 is 10 dp4a chunks, below the threads of every K-parallel
        config, so S = 2..8 takes the column-per-thread small-K kernel.
        """
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            FLASH_NEXT_HC_RANK,
            FLASH_NEXT_HC_WIDTH,
            scale_range=(-0.05, 0.05),
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-1, 1, [1, seq_len, FLASH_NEXT_HC_RANK]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=2e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("seq_len", FLASH_NEXT_VERIFY_ROWS)
    def test_matmul_nbits_qkv_z_flash_next_shape(self, model_runner, seq_len):
        """Linear-attention qkv_z_proj: [1, S, 2560] -> [1, S, 16384].

        S = 5..8 runs on tile_m=8 blocks, whose rows past S are discarded.
        """
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            FLASH_NEXT_HIDDEN,
            FLASH_NEXT_QKVZ,
            scale_range=(-0.05, 0.05),
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-0.5, 0.5, [1, seq_len, FLASH_NEXT_HIDDEN]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=5e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("seq_len", FLASH_NEXT_VERIFY_ROWS)
    def test_matmul_nbits_mlp_down_flash_next_shape(self, model_runner, seq_len):
        """MLP down_proj: [1, S, 640] -> [1, S, 2560].

        K = 640 stays on the K-parallel kernels at S = 1..4 and takes the
        column-per-thread small-K kernel at S = 5..8.
        """
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            FLASH_NEXT_MLP_RANK,
            FLASH_NEXT_HIDDEN,
            scale_range=(-0.05, 0.05),
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-1, 1, [1, seq_len, FLASH_NEXT_MLP_RANK]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=2e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("seq_len", FLASH_NEXT_VERIFY_ROWS)
    def test_matmul_nbits_hc_down_flash_next_shape(self, model_runner, seq_len):
        """Hyper-connection input_mix_down: [1, S, 10240] -> [1, S, 324].

        The widest K of the model: 320 activation groups per row, quantized
        by the thread-per-group kernel (block_size 32).
        """
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            FLASH_NEXT_HC_WIDTH,
            FLASH_NEXT_HC_DOWN,
            scale_range=(-0.05, 0.05),
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-0.5, 0.5, [1, seq_len, FLASH_NEXT_HC_WIDTH]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=1e-1, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("seq_len", FLASH_NEXT_VERIFY_ROWS)
    def test_matmul_nbits_single_output_flash_next_shape(self, model_runner, seq_len):
        """MoE shared_expert_gate: [1, S, 2560] -> [1, S, 1].

        N = 1 is narrower than every tile of the M-blocked dp4a table. At
        S = 5..8 it used to run on two row tiles, and the second one read the
        activations of rows 0..3: rows 4..7 came out as other rows' values.
        """
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            FLASH_NEXT_HIDDEN,
            1,
            scale_range=(-0.05, 0.05),
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-1, 1, [1, seq_len, FLASH_NEXT_HIDDEN]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=1e-1, rtol=2e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("seq_len", [2, 4, 7])
    def test_matmul_nbits_out_proj_k4096_shape(self, model_runner, seq_len):
        """An out_proj / o_proj with K = 4096: [1, S, 4096] -> [1, S, 2048].

        K = 4096 is 128 chunks of 32, one per thread of a 128-thread block
        (hc_down above, K = 10240, takes 256-thread blocks).
        """
        model = _make_matmul_nbits_model(
            1, seq_len, 4096, 2048, scale_range=(-0.05, 0.05)
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-0.5, 0.5, [1, seq_len, 4096]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=5e-2, rtol=1e-2, cos_threshold=0.999)

    # ------------------------------------------------------------------
    # Llama-3.1-8B AWQ-int4-g128 single-node shapes
    #
    # The full decoder model has 225 MatMulNBits nodes (32 layers x 7 per
    # layer + lm_head).  All use bits=4, block_size=128, accuracy_level=4.
    # block_size=128 is 4x the GPT-OSS g32 groups, so these tests exercise
    # a distinct code path in the WMMA / GEMV kernels.
    #
    # seq_len=1 hits the GEMV (decode) path; seq_len=128 crosses into the
    # WMMA (prefill / long-context) path.
    # ------------------------------------------------------------------

    @pytest.mark.parametrize("seq_len", SEQ_LENS)
    def test_matmul_nbits_q_proj_llama_shape(self, model_runner, seq_len):
        """Llama q_proj: [1, S, 4096] -> [1, S, 4096], block_size=128.

        Same shape as o_proj; both drive attention-side GEMMs with K=4096
        accumulation.  AWQ scales are generally tight -- use (-0.01, 0.01).
        """
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            LLAMA_HIDDEN,
            LLAMA_HIDDEN,
            scale_range=(-0.01, 0.01),
            block_size=LLAMA_BLOCK_SIZE,
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-1, 1, [1, seq_len, LLAMA_HIDDEN]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=5e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("seq_len", SEQ_LENS)
    def test_matmul_nbits_kv_proj_llama_shape(self, model_runner, seq_len):
        """Llama k_proj / v_proj: [1, S, 4096] -> [1, S, 1024], block_size=128.

        Narrow-N GQA KV projection (num_key_value_heads=8, head_dim=128).
        """
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            LLAMA_HIDDEN,
            LLAMA_KV_HIDDEN,
            scale_range=(-0.01, 0.01),
            block_size=LLAMA_BLOCK_SIZE,
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-1, 1, [1, seq_len, LLAMA_HIDDEN]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=5e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("seq_len", SEQ_LENS)
    def test_matmul_nbits_o_proj_llama_shape(self, model_runner, seq_len):
        """Llama o_proj: [1, S, 4096] -> [1, S, 4096], block_size=128.

        Consumes post-attention hidden states whose magnitude is larger
        than normalized LN output -- use range [-2, 2] to stress the
        accumulator.
        """
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            LLAMA_HIDDEN,
            LLAMA_HIDDEN,
            scale_range=(-0.01, 0.01),
            block_size=LLAMA_BLOCK_SIZE,
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-2, 2, [1, seq_len, LLAMA_HIDDEN]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=5e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("seq_len", SEQ_LENS)
    def test_matmul_nbits_gate_up_proj_llama_shape(self, model_runner, seq_len):
        """Llama gate_proj / up_proj: [1, S, 4096] -> [1, S, 14336], block_size=128.

        Wide-N SwiGLU MLP projection; covers both gate and up since they
        share shape and scale layout.
        """
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            LLAMA_HIDDEN,
            LLAMA_INTERMEDIATE,
            scale_range=(-0.01, 0.01),
            block_size=LLAMA_BLOCK_SIZE,
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-1, 1, [1, seq_len, LLAMA_HIDDEN]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=5e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("seq_len", SEQ_LENS)
    def test_matmul_nbits_down_proj_llama_shape(self, model_runner, seq_len):
        """Llama down_proj: [1, S, 14336] -> [1, S, 4096], block_size=128.

        Largest-K projection in the model (K=14336); stresses in-kernel
        FP16 accumulation.  Scale range tightened to keep outputs in-range.
        """
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            LLAMA_INTERMEDIATE,
            LLAMA_HIDDEN,
            scale_range=(-0.005, 0.005),
            block_size=LLAMA_BLOCK_SIZE,
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-1, 1, [1, seq_len, LLAMA_INTERMEDIATE]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=5e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("seq_len", SEQ_LENS)
    def test_matmul_nbits_lm_head_llama_shape(self, model_runner, seq_len):
        """Llama lm_head: [1, S, 4096] -> [1, S, 128256], block_size=128.

        Vocab projection.  ~260 MB of quantized weights; runs fine at
        seq_len=1 and 128 but is the heaviest non-slow test.
        """
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            LLAMA_HIDDEN,
            LLAMA_VOCAB,
            scale_range=(-0.005, 0.005),
            block_size=LLAMA_BLOCK_SIZE,
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-1, 1, [1, seq_len, LLAMA_HIDDEN]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=2e-2, rtol=1e-2, cos_threshold=0.999)

    # ------------------------------------------------------------------
    # Qwen3.5-35B-A3B int4_rtn_128gs single-node shapes (bits=8 ops)
    #
    # The model mixes bits=4 and bits=8 MatMulNBits in the same graph.
    # Until we land 8-bit support every bits=8 op fails at runtime, so
    # these tests double as a gate: they compile and run a single 8-bit
    # MatMulNBits node and compare against the CPU reference.  All four
    # canonical shapes are covered at decode (S=1) and prefill-ish
    # (S=128) so we exercise both the small-M and wide-M dispatch paths.
    #
    # Tolerance notes:
    # The int8 path accumulates K up to 4096 partials of (uint8-128) *
    # f16 input * f16 scale in fp32.  Outputs reach |y| ~ 20-40 so an
    # absolute atol of ~0.2 is needed to cover f16 round-off; rtol stays
    # at 1e-2 (~0.4% relative error) and cosine >= 0.9995 catches any
    # real correctness regression.
    # ------------------------------------------------------------------

    @pytest.mark.parametrize("seq_len", QWEN_INT8_SEQ_LENS)
    def test_matmul_nbits_qwen35b_router_shape_int8(self, model_runner, seq_len):
        """Qwen-35B int8 router-style: [1, S, 2048] -> [1, S, 32], block_size=128."""
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            QWEN_35B_INT8_HIDDEN,
            32,
            scale_range=(-0.01, 0.01),
            bits=QWEN_INT8_BITS,
            block_size=QWEN_INT8_BLOCK_SIZE,
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-0.5, 0.5, [1, seq_len, QWEN_35B_INT8_HIDDEN]).astype(
            np.float16
        )

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=2e-1, rtol=1e-2, cos_threshold=0.9995)

    @pytest.mark.parametrize("seq_len", QWEN_INT8_SEQ_LENS)
    def test_matmul_nbits_qwen35b_expert_up_shape_int8(self, model_runner, seq_len):
        """Qwen-35B int8 expert up_proj-style: [1, S, 2048] -> [1, S, 8192], block_size=128.

        Wide-N fan-out -- exercises the int8 naive kernel's grid scaling
        in the N dimension (largest unique 8-bit shape in the 35B model).
        """
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            QWEN_35B_INT8_HIDDEN,
            8192,
            scale_range=(-0.01, 0.01),
            bits=QWEN_INT8_BITS,
            block_size=QWEN_INT8_BLOCK_SIZE,
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-0.5, 0.5, [1, seq_len, QWEN_35B_INT8_HIDDEN]).astype(
            np.float16
        )

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=2e-1, rtol=1e-2, cos_threshold=0.9995)

    @pytest.mark.parametrize("seq_len", QWEN_INT8_SEQ_LENS)
    def test_matmul_nbits_qwen35b_attn_out_shape_int8(self, model_runner, seq_len):
        """Qwen-35B int8 attn-out-style: [1, S, 2048] -> [1, S, 4096], block_size=128."""
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            QWEN_35B_INT8_HIDDEN,
            4096,
            scale_range=(-0.01, 0.01),
            bits=QWEN_INT8_BITS,
            block_size=QWEN_INT8_BLOCK_SIZE,
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-0.5, 0.5, [1, seq_len, QWEN_35B_INT8_HIDDEN]).astype(
            np.float16
        )

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=2e-1, rtol=1e-2, cos_threshold=0.9995)

    @pytest.mark.parametrize("seq_len", QWEN_INT8_SEQ_LENS)
    def test_matmul_nbits_qwen35b_attn_qkv_shape_int8(self, model_runner, seq_len):
        """Qwen-35B int8 attn-qkv-style: [1, S, 4096] -> [1, S, 2048], block_size=128.

        Wide-K accumulation over K=4096 with int8 weights and zp=128 default.
        """
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            4096,
            QWEN_35B_INT8_HIDDEN,
            scale_range=(-0.01, 0.01),
            bits=QWEN_INT8_BITS,
            block_size=QWEN_INT8_BLOCK_SIZE,
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-0.5, 0.5, [1, seq_len, 4096]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=2e-1, rtol=1e-2, cos_threshold=0.9995)

    # ------------------------------------------------------------------
    # Qwen3.5-9B-rtn-int4-int8-128gs single-node shapes (bits=8 ops)
    #
    # The 9B dense variant leans even more heavily on bits=8 (192 of
    # 249 MatMulNBits ops, 77%).  All bits=8 ops use block_size=128 and
    # default zp=128.  Compared with the 35B section above, these tests
    # add coverage for two regimes the 35B suite doesn't reach:
    #   * very wide-N fan-out (N=12288, the combined gate_up width)
    #   * very wide-K accumulation (K=12288, down_proj)
    #
    # Tolerance notes:
    # K up to 12288 means roughly 3x the round-off budget of the 35B
    # cases.  Outputs reach |y| ~ 60-70, max absolute diffs ~0.28; the
    # relative error stays well under 0.5% (rtol=1e-2) and cosine
    # similarity remains >= 0.999992 across every shape, so we widen
    # atol to 0.3 only for the K=12288 down_proj case.
    # ------------------------------------------------------------------

    @pytest.mark.parametrize("seq_len", QWEN_INT8_SEQ_LENS)
    def test_matmul_nbits_qwen9b_router_shape_int8(self, model_runner, seq_len):
        """Qwen-9B int8 router-style: [1, S, 4096] -> [1, S, 32], block_size=128."""
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            QWEN_9B_INT8_HIDDEN,
            32,
            scale_range=(-0.01, 0.01),
            bits=QWEN_INT8_BITS,
            block_size=QWEN_INT8_BLOCK_SIZE,
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-0.5, 0.5, [1, seq_len, QWEN_9B_INT8_HIDDEN]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=2e-1, rtol=1e-2, cos_threshold=0.9995)

    @pytest.mark.parametrize("seq_len", QWEN_INT8_SEQ_LENS)
    def test_matmul_nbits_qwen9b_attn_proj_shape_int8(self, model_runner, seq_len):
        """Qwen-9B int8 attn projection (square): [1, S, 4096] -> [1, S, 4096], block_size=128."""
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            QWEN_9B_INT8_HIDDEN,
            QWEN_9B_INT8_HIDDEN,
            scale_range=(-0.01, 0.01),
            bits=QWEN_INT8_BITS,
            block_size=QWEN_INT8_BLOCK_SIZE,
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-0.5, 0.5, [1, seq_len, QWEN_9B_INT8_HIDDEN]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=2e-1, rtol=1e-2, cos_threshold=0.9995)

    @pytest.mark.parametrize("seq_len", QWEN_INT8_SEQ_LENS)
    def test_matmul_nbits_qwen9b_up_proj_shape_int8(self, model_runner, seq_len):
        """Qwen-9B int8 up_proj-style: [1, S, 4096] -> [1, S, 8192], block_size=128."""
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            QWEN_9B_INT8_HIDDEN,
            8192,
            scale_range=(-0.01, 0.01),
            bits=QWEN_INT8_BITS,
            block_size=QWEN_INT8_BLOCK_SIZE,
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-0.5, 0.5, [1, seq_len, QWEN_9B_INT8_HIDDEN]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=2e-1, rtol=1e-2, cos_threshold=0.9995)

    @pytest.mark.parametrize("seq_len", QWEN_INT8_SEQ_LENS)
    def test_matmul_nbits_qwen9b_gate_up_shape_int8(self, model_runner, seq_len):
        """Qwen-9B int8 combined gate_up: [1, S, 4096] -> [1, S, 12288], block_size=128.

        Widest-N case in the model (3x intermediate fan-out) -- stresses
        the int8 naive kernel's per-N parallelism on the GPU grid.
        """
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            QWEN_9B_INT8_HIDDEN,
            QWEN_9B_INT8_INTERMEDIATE,
            scale_range=(-0.01, 0.01),
            bits=QWEN_INT8_BITS,
            block_size=QWEN_INT8_BLOCK_SIZE,
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-0.5, 0.5, [1, seq_len, QWEN_9B_INT8_HIDDEN]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=2e-1, rtol=1e-2, cos_threshold=0.9995)

    @pytest.mark.parametrize("seq_len", QWEN_INT8_SEQ_LENS)
    def test_matmul_nbits_qwen9b_down_proj_shape_int8(self, model_runner, seq_len):
        """Qwen-9B int8 down_proj-style: [1, S, 12288] -> [1, S, 4096], block_size=128.

        Widest-K case in the model (3x hidden accumulation).  fp32
        accumulation over K=12288 partials of (uint8-128)*f16*f16
        scale produces |y| ~ 65 and max abs-diffs near 0.28, so this
        case uses a slightly looser atol than the rest of the suite.
        Cosine similarity stays at 0.999992 -- the comparator's strict
        guardrail confirms correctness.
        """
        model = _make_matmul_nbits_model(
            1,
            seq_len,
            QWEN_9B_INT8_INTERMEDIATE,
            QWEN_9B_INT8_HIDDEN,
            scale_range=(-0.01, 0.01),
            bits=QWEN_INT8_BITS,
            block_size=QWEN_INT8_BLOCK_SIZE,
        )

        rng = np.random.default_rng(99)
        x = rng.uniform(-0.5, 0.5, [1, seq_len, QWEN_9B_INT8_INTERMEDIATE]).astype(
            np.float16
        )

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=3e-1, rtol=1e-2, cos_threshold=0.9995)


class TestMatMulNBitsSlicedOutput:
    """MatMulNBits read only through last-axis Slices (Flash-Next qkv_z).

    Groupable projections use the grouped path. Bias selects the standalone
    fallback for static M > 1. Each slice then reads its weights through
    row_offset. Single-row biased cases keep the original projection.
    """

    @pytest.mark.parametrize("seq_len", [1, 7, 2048])
    @pytest.mark.parametrize("with_bias", [False, True])
    def test_split_slices(self, model_runner, seq_len, with_bias):
        K, N0, N1, block_size = 256, 1024, 512, 32
        N = N0 + N1
        n_blocks = K // block_size
        rng = np.random.default_rng(44)
        weight = numpy_helper.from_array(
            rng.integers(0, 256, [N, n_blocks, block_size // 2], dtype=np.uint8),
            name="weight_Q4",
        )
        scales = numpy_helper.from_array(
            rng.uniform(-0.05, 0.05, [N, n_blocks]).astype(np.float16),
            name="weight_scales",
        )
        zero_points = numpy_helper.from_array(
            rng.integers(0, 256, [N * (n_blocks // 2)], dtype=np.uint8),
            name="weight_zp",
        )

        def const(name, values):
            return numpy_helper.from_array(np.array(values, dtype=np.int64), name)

        inputs = ["X", "weight_Q4", "weight_scales", "weight_zp"]
        bias_initializers = []
        if with_bias:
            inputs.extend(["", "bias"])
            bias_initializers.append(
                numpy_helper.from_array(
                    rng.uniform(-0.1, 0.1, [N]).astype(np.float16), name="bias"
                )
            )
        nodes = [
            helper.make_node(
                "MatMulNBits",
                inputs,
                ["Y"],
                domain="com.microsoft",
                K=K,
                N=N,
                bits=4,
                block_size=block_size,
                accuracy_level=4,
            ),
            helper.make_node("Slice", ["Y", "s0", "e0", "axes"], ["Q"]),
            helper.make_node("Slice", ["Y", "s1", "e1", "axes"], ["Z"]),
        ]
        model = make_model_from_nodes(
            nodes,
            [helper.make_tensor_value_info("X", TensorProto.FLOAT16, [1, seq_len, K])],
            [
                helper.make_tensor_value_info(
                    "Q", TensorProto.FLOAT16, [1, seq_len, N0]
                ),
                helper.make_tensor_value_info(
                    "Z", TensorProto.FLOAT16, [1, seq_len, N1]
                ),
            ],
            initializers=[
                weight,
                scales,
                zero_points,
                *bias_initializers,
                const("s0", [0]),
                const("e0", [N0]),
                const("s1", [N0]),
                const("e1", [N]),
                const("axes", [2]),
            ],
            opset=21,
            extra_opsets=[helper.make_opsetid("com.microsoft", 1)],
        )
        x = rng.uniform(-1, 1, [1, seq_len, K]).astype(np.float16)
        actual, expected = model_runner.run_sample(model, [x])
        # At 2048 rows the fp16 WMMA path differs from the reference by up to
        # 0.04 on outputs near 10, split or not.
        compare_outputs(actual, expected, atol=5e-2, rtol=1e-2, cos_threshold=0.999)
