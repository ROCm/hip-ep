#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Numeric verification for the MatMul op (fp16, constant weight).

Weight shapes mirror Llama-3.1-8B projections:
  q_proj / o_proj       : [4096, 4096]
  gate_proj / up_proj   : [4096, 14336]

The 4096x4096 and 4096x14336 CPU MatMuls are seconds each on a single
core, which is exactly where ``reference="cache"`` pays for itself:
first run computes once, every subsequent run loads from disk.
"""

import os

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

SEQ_LENS = [1, 128]

LLAMA_HIDDEN = 4096
LLAMA_INTERMEDIATE = 14336


def _make_matmul_model(
    input_shape: list[int], weight_shape: list[int], dtype=np.float16
):
    """Build a MatMul ONNX model with input X and constant weight W (fp16 unless given)."""
    tp = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    X = helper.make_tensor_value_info("X", tp, input_shape)
    output_shape = input_shape[:-1] + [weight_shape[-1]]
    Y = helper.make_tensor_value_info("Y", tp, output_shape)
    node = helper.make_node("MatMul", ["X", "W"], ["Y"])

    rng = np.random.default_rng(123)
    w_data = rng.uniform(-0.5, 0.5, weight_shape).astype(dtype)
    w_init = numpy_helper.from_array(w_data, name="W")
    return make_model_from_nodes([node], [X], [Y], initializers=[w_init])


def _make_bf16_matmul_models(input_shape: list[int], weight_shape: list[int]):
    """bf16 MatMul behind f32 inputs/outputs, plus an f32 CPU reference.

    ORT Python cannot feed bf16 arrays; ORT CPU has no bf16 MatMul.
    """
    f32, bf16 = TensorProto.FLOAT, TensorProto.BFLOAT16
    output_shape = input_shape[:-1] + [weight_shape[-1]]
    X = helper.make_tensor_value_info("X", f32, input_shape)
    W = helper.make_tensor_value_info("W", f32, weight_shape)
    Y = helper.make_tensor_value_info("Y", f32, output_shape)
    to_bf16 = [
        helper.make_node("Cast", ["X"], ["Xb"], to=bf16),
        helper.make_node("Cast", ["W"], ["Wb"], to=bf16),
    ]
    model = make_model_from_nodes(
        to_bf16
        + [
            helper.make_node("MatMul", ["Xb", "Wb"], ["Yb"]),
            helper.make_node("Cast", ["Yb"], ["Y"], to=f32),
        ],
        [X, W],
        [Y],
    )
    reference = make_model_from_nodes(
        to_bf16
        + [
            helper.make_node("Cast", ["Xb"], ["X32"], to=f32),
            helper.make_node("Cast", ["Wb"], ["W32"], to=f32),
            helper.make_node("MatMul", ["X32", "W32"], ["Y32"]),
            helper.make_node("Cast", ["Y32"], ["Yr"], to=bf16),
            helper.make_node("Cast", ["Yr"], ["Y"], to=f32),
        ],
        [X, W],
        [Y],
    )
    return model, reference


class TestMatMul:
    @pytest.mark.parametrize(
        "input_shape,weight_shape",
        [
            ([1, 4, 16], [16, 8]),
            ([1, 8, 32], [32, 16]),
        ],
    )
    def test_matmul_small(self, model_runner, input_shape, weight_shape):
        """Small MatMul sanity. Trivial CPU cost, so reference='cpu' is fine."""
        model = _make_matmul_model(input_shape, weight_shape)

        rng = np.random.default_rng(42)
        x = rng.uniform(-1, 1, input_shape).astype(np.float16)

        actual, expected = model_runner.run_sample(
            model,
            [x],
            reference="cpu",
        )
        compare_outputs(actual, expected, atol=1e-4)

    @pytest.mark.parametrize(
        "input_shape,weight_shape",
        [
            ([1, 1, 2880], [2880, 128]),  # gpt-oss-120b router
            ([1, 1, 2880], [2880, 32]),  # gpt-oss-20b router
            ([1, 520], [520, 8]),
            ([1, 1, 2048], [2048, 256]),
            ([1, 1, 2048], [2048, 512]),
            ([1, 1000], [1000, 512]),  # 2-lane layout, K ends in a partial step
            ([1, 1, 2048], [2048, 520]),  # above the one-row GEMV N cap
            ([1, 8192], [8192, 128]),
            ([1, 8200], [8200, 128]),  # above the one-row GEMV K cap
        ],
    )
    def test_matmul_one_row(self, model_runner, input_shape, weight_shape):
        """One-row MatMul with a narrow weight, the MoE router's shape."""
        model = _make_matmul_model(input_shape, weight_shape)

        rng = np.random.default_rng(42)
        x = rng.uniform(-1, 1, input_shape).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x], reference="cpu")
        compare_outputs(actual, expected, atol=1e-3)

    @pytest.mark.parametrize(
        "input_shape,weight_shape",
        [
            ([1, 1, 2880], [2880, 128]),  # gpt-oss-120b router
            ([1, 1, 2048], [2048, 512]),  # at the one-row GEMV N cap
            ([1, 8192], [8192, 128]),  # at the one-row GEMV K cap
        ],
    )
    def test_matmul_one_row_bf16(self, model_runner, input_shape, weight_shape):
        """bf16 inside the GEMV bounds must skip the fp16-only GEMV kernel."""
        model, reference = _make_bf16_matmul_models(input_shape, weight_shape)

        rng = np.random.default_rng(42)
        x = rng.uniform(-1, 1, input_shape).astype(np.float32)
        w = rng.uniform(-0.5, 0.5, weight_shape).astype(np.float32)

        actual, expected = model_runner.run_sample(
            model, [x, w], reference="cpu", reference_model=reference
        )
        compare_outputs(actual, expected, atol=2e-1, rtol=1e-2)

    @pytest.mark.parametrize("rows", [2, 4, 5])  # 5: above the GEMV row cap
    @pytest.mark.parametrize("k,n", [(2048, 512), (2880, 128)], ids=["n512", "router"])
    def test_matmul_few_rows_bf16(self, model_runner, rows, k, n):
        """bf16 with up to 4 rows inside the GEMV bounds must skip the fp16 GEMV."""
        input_shape = [1, rows, k]
        model, reference = _make_bf16_matmul_models(input_shape, [k, n])

        rng = np.random.default_rng(42)
        x = rng.uniform(-1, 1, input_shape).astype(np.float32)
        w = rng.uniform(-0.5, 0.5, [k, n]).astype(np.float32)

        actual, expected = model_runner.run_sample(
            model, [x, w], reference="cpu", reference_model=reference
        )
        compare_outputs(actual, expected, atol=2e-1, rtol=1e-2)

    @pytest.mark.parametrize("rows", [2, 4, 5])  # 5: above the GEMV row cap
    @pytest.mark.parametrize(
        "k,n", [(2048, 32), (2048, 512), (2880, 128)], ids=["n32", "n512", "router"]
    )
    def test_matmul_few_rows(self, model_runner, rows, k, n):
        """A few rows against a narrow weight, the rows of a verify call.

        Up to 4 rows run the one-row GEMV once per row, so a row's output is
        bit for bit what its own one-row call gives.
        """
        model = _make_matmul_model([1, rows, k], [k, n])

        rng = np.random.default_rng(42)
        x = rng.uniform(-1, 1, [1, rows, k]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x], reference="cpu")
        compare_outputs(actual, expected, atol=1e-3)

        # HIPDNN_EP_MATMUL_GEMV_MAX_M moves the cap (1 sends every row count
        # above one to hipBLASLt).
        try:
            cap = int(os.environ.get("HIPDNN_EP_MATMUL_GEMV_MAX_M", "4"))
        except ValueError:
            cap = 4
        if rows <= min(cap, 8):
            one_row = _make_matmul_model([1, 1, k], [k, n])
            for r in (0, rows - 1):
                alone, _ = model_runner.run_sample(
                    one_row, [x[:, r : r + 1]], reference="cpu"
                )
                np.testing.assert_array_equal(alone[0][0, 0], actual[0][0, r])

    @pytest.mark.parametrize("dtype", [np.float16, np.float32], ids=["fp16", "fp32"])
    @pytest.mark.parametrize("rows", [2, 3, 5, 8])
    @pytest.mark.parametrize(
        "k,n", [(2048, 32), (1024, 2048), (512, 20000)], ids=["n32", "n2048", "wide"]
    )
    def test_matmul_one_row_batches(self, model_runner, rows, k, n, dtype):
        """One-row batches against a shared weight: [rows, 1, K] @ [K, N].

        The runtime runs them as the dense [rows, K] @ [K, N] GEMM
        (HIPDNN_EP_MATMUL_FOLD_BATCH_ROWS=0 keeps the batched call).
        """
        model = _make_matmul_model([rows, 1, k], [k, n], dtype)

        rng = np.random.default_rng(42)
        x = rng.uniform(-1, 1, [rows, 1, k]).astype(dtype)

        actual, expected = model_runner.run_sample(model, [x], reference="cpu")
        assert actual[0].shape == (rows, 1, n)
        compare_outputs(actual, expected, atol=1e-3)

    @pytest.mark.parametrize(
        "input_shape,weight_shape",
        [
            ([1, 1, 2048], [2048, 256]),  # Laguna-XS router
            ([1, 1, 3072], [3072, 256]),  # Laguna-S router
            ([1, 1, 4096], [4096, 128]),  # Mistral-Small-4 router
            ([1, 1, 4096], [4096, 288]),  # Step-3.5-Flash router
            ([1, 1, 2048], [2048, 64]),  # GLM-4.7-Flash router
            ([1, 520], [520, 4]),
            ([1, 1000], [1000, 256]),  # 2-lane layout, K ends in a partial step
            ([1, 1, 2048], [2048, 260]),  # the last workgroup has one vector
            ([1, 1, 2048], [2048, 516]),  # above the one-row GEMV N cap
            ([1, 8200], [8200, 128]),  # above the one-row GEMV K cap
        ],
    )
    def test_matmul_one_row_f32(self, model_runner, input_shape, weight_shape):
        """One-row fp32 MatMul with a narrow weight, an fp32 MoE router's shape."""
        model = _make_matmul_model(input_shape, weight_shape, np.float32)

        rng = np.random.default_rng(42)
        x = rng.uniform(-1, 1, input_shape).astype(np.float32)

        actual, expected = model_runner.run_sample(model, [x], reference="cpu")
        compare_outputs(actual, expected, atol=1e-4)

    @pytest.mark.parametrize("seq_len", SEQ_LENS)
    def test_matmul_qo_proj_llama_shape(self, model_runner, seq_len):
        """Llama Q/O projection: [1, S, 4096] @ [4096, 4096] -> [1, S, 4096]."""
        model = _make_matmul_model(
            [1, seq_len, LLAMA_HIDDEN],
            [LLAMA_HIDDEN, LLAMA_HIDDEN],
        )

        rng = np.random.default_rng(42)
        x = rng.uniform(-1, 1, [1, seq_len, LLAMA_HIDDEN]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=1e-3)

    @pytest.mark.parametrize("seq_len", SEQ_LENS)
    def test_matmul_gate_up_proj_llama_shape(self, model_runner, seq_len):
        """Llama gate/up projection: [1, S, 4096] @ [4096, 14336] -> [1, S, 14336]."""
        model = _make_matmul_model(
            [1, seq_len, LLAMA_HIDDEN],
            [LLAMA_HIDDEN, LLAMA_INTERMEDIATE],
        )

        rng = np.random.default_rng(42)
        x = rng.uniform(-1, 1, [1, seq_len, LLAMA_HIDDEN]).astype(np.float16)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=1e-3)

    @staticmethod
    def _model_b_dynamic_batch(a_shape, k, n):
        """MatMul of a constant A and an input B whose batch dim is dynamic."""
        tp = TensorProto.FLOAT16
        rng = np.random.default_rng(654)
        a = numpy_helper.from_array(
            rng.uniform(-0.5, 0.5, a_shape).astype(np.float16), name="A"
        )
        B = helper.make_tensor_value_info("B", tp, ["batch", k, n])
        Y = helper.make_tensor_value_info("Y", tp, ["batch", a_shape[-2], n])
        model = make_model_from_nodes(
            [helper.make_node("MatMul", ["A", "B"], ["Y"])], [B], [Y], initializers=[a]
        )
        return model, rng

    @pytest.mark.parametrize("a_shape", [[24, 16], [1, 24, 16]], ids=["rank2", "unit"])
    def test_matmul_b_dynamic_batch_one(self, model_runner, a_shape):
        """A has no batch (or a unit one) and B's dynamic batch is 1 at run time.

        The output must be [1, M, N]. The destination used to take its batch
        from A's first dim, which is M for a rank-2 A.
        """
        model, rng = self._model_b_dynamic_batch(a_shape, 16, 8)
        b = rng.uniform(-1, 1, [1, 16, 8]).astype(np.float16)
        actual, expected = model_runner.run_sample(model, [b], reference="cpu")
        assert actual[0].shape == (1, 24, 8)
        compare_outputs(actual, expected, atol=1e-3)

    @pytest.mark.parametrize("batch", [2, 3])
    @pytest.mark.parametrize("a_shape", [[24, 16], [1, 24, 16]], ids=["rank2", "unit"])
    def test_matmul_b_dynamic_batch_shape(self, model_runner, a_shape, batch):
        """The output shape follows B's batch, whatever its size.

        Only the shape is compared: the values of a matmul with a shared A
        and a batch above 1 depend on the matmul lowering, not on the shape
        of the destination.
        """
        model, rng = self._model_b_dynamic_batch(a_shape, 16, 8)
        b = rng.uniform(-1, 1, [batch, 16, 8]).astype(np.float16)
        actual, _ = model_runner.run_sample(model, [b], reference="cpu")
        assert actual[0].shape == (batch, 24, 8)

    @pytest.mark.parametrize("batch", [1, 2, 3])
    @pytest.mark.parametrize("group", [5, 7])
    def test_matmul_dynamic_rows_returned_as_batch(self, model_runner, batch, group):
        """A dynamic [rows, N] matmul result returned as [rows / group, group, N].

        The output is a view of the matmul buffer through an expand with one
        dynamic dim beside a static one, so the output allocator must be told
        rows / group, not rows.
        """
        k, n = 16, 8
        tp = TensorProto.FLOAT16
        X = helper.make_tensor_value_info("X", tp, ["rows", k])
        Y = helper.make_tensor_value_info("Y", tp, ["batch", group, n])
        rng = np.random.default_rng(321)
        w = numpy_helper.from_array(
            rng.uniform(-0.5, 0.5, [k, n]).astype(np.float16), name="W"
        )
        shape = numpy_helper.from_array(np.array([-1, group, n], np.int64), name="S")
        model = make_model_from_nodes(
            [
                helper.make_node("MatMul", ["X", "W"], ["M"]),
                helper.make_node("Reshape", ["M", "S"], ["Y"]),
            ],
            [X],
            [Y],
            initializers=[w, shape],
        )

        x = rng.uniform(-1, 1, [batch * group, k]).astype(np.float16)
        actual, expected = model_runner.run_sample(model, [x], reference="cpu")
        assert actual[0].shape == (batch, group, n)
        compare_outputs(actual, expected, atol=1e-3)


class TestMatMulVectorOperand:
    """ONNX MatMul with a 1-D operand (numpy.matmul promotion).

    A 1-D B is [K] -> [K, 1] and a 1-D A is [K] -> [1, K]; the inserted dim is
    dropped from the result. These used to stay unconverted, which rejected
    the whole graph.
    """

    @staticmethod
    def _model(a_shape, b_shape, y_shape, const, dtype=np.float32):
        tp = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
        rng = np.random.default_rng(321)
        Y = helper.make_tensor_value_info("Y", tp, y_shape)
        node = helper.make_node("MatMul", ["A", "B"], ["Y"])
        if const == "B":
            b = numpy_helper.from_array(
                rng.uniform(-0.5, 0.5, b_shape).astype(dtype), name="B"
            )
            A = helper.make_tensor_value_info("A", tp, a_shape)
            return make_model_from_nodes([node], [A], [Y], initializers=[b]), rng
        a = numpy_helper.from_array(
            rng.uniform(-0.5, 0.5, a_shape).astype(dtype), name="A"
        )
        B = helper.make_tensor_value_info("B", tp, b_shape)
        return make_model_from_nodes([node], [B], [Y], initializers=[a]), rng

    @pytest.mark.parametrize("dtype", [np.float16, np.float32], ids=["fp16", "fp32"])
    @pytest.mark.parametrize(
        "a_shape,b_shape,y_shape,const",
        [
            ([1, 300, 256], [256], [1, 300], "B"),  # vector weight on a batched input
            ([4, 64], [64], [4], "B"),
            ([64], [64, 32], [32], "A"),  # vector input, matrix weight
            ([64], [2, 64, 32], [2, 32], "A"),  # vector broadcast over B's batch
            ([64], [64], [], "B"),  # dot product -> rank-0 scalar
        ],
        ids=[
            "batched_vec_b",
            "matrix_vec_b",
            "vec_a_matrix",
            "vec_a_batched",
            "vec_both",
        ],
    )
    def test_vector_operand(
        self, model_runner, a_shape, b_shape, y_shape, const, dtype
    ):
        model, rng = self._model(a_shape, b_shape, y_shape, const, dtype)
        x_shape = a_shape if const == "B" else b_shape
        x = rng.uniform(-1, 1, x_shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x], reference="cpu")
        assert list(actual[0].shape) == y_shape
        compare_outputs(actual, expected, atol=1e-2 if dtype == np.float16 else 1e-4)


class TestMatMulBatchBroadcast:
    """ONNX MatMul batch broadcast beyond a shared (unit-batch) B.

    An unbatched or unit-batch A against a batched B, and batch dims that
    broadcast in both directions, used to give wrong values on the library
    path and fail the rocMLIR lowering.
    """

    @pytest.mark.parametrize("dtype", [np.float16, np.float32], ids=["fp16", "fp32"])
    @pytest.mark.parametrize(
        "a_shape,b_shape",
        [
            ([8, 16], [3, 16, 4]),  # unbatched A, batched B
            ([1, 8, 16], [3, 16, 4]),  # unit-batch A
            ([1, 6, 1, 3, 3], [1, 1, 5, 3, 1]),  # two-way broadcast
            ([2, 1, 8, 16], [1, 3, 16, 4]),  # two-way broadcast, two batch dims
            (
                [8, 16],
                [2, 1, 1, 1, 1, 1, 1, 16, 4],
            ),  # rank-9 broadcast squeezed to rank-3 hip.expand
        ],
        ids=["unbatched_a", "unit_a", "two_way", "two_way_4d", "rank9_squeezed"],
    )
    def test_batch_broadcast(self, model_runner, a_shape, b_shape, dtype):
        tp = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
        batch = np.broadcast_shapes(tuple(a_shape[:-2]), tuple(b_shape[:-2]))
        y_shape = [*batch, a_shape[-2], b_shape[-1]]
        rng = np.random.default_rng(987)
        A = helper.make_tensor_value_info("A", tp, a_shape)
        B = helper.make_tensor_value_info("B", tp, b_shape)
        Y = helper.make_tensor_value_info("Y", tp, y_shape)
        node = helper.make_node("MatMul", ["A", "B"], ["Y"])
        model = make_model_from_nodes([node], [A, B], [Y])
        a = rng.uniform(-1, 1, a_shape).astype(dtype)
        b = rng.uniform(-1, 1, b_shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [a, b], reference="cpu")
        assert list(actual[0].shape) == y_shape
        compare_outputs(actual, expected, atol=1e-2 if dtype == np.float16 else 1e-4)
