#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Numeric checks for Einsum lowered to transposes, reshapes, slices,
ReduceSum, MatMul and Mul, with static and run-time extents."""

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes


def _make_einsum_model(equation, a_shape, b_shape, y_shape, dtype):
    tp = {np.float16: TensorProto.FLOAT16, np.float32: TensorProto.FLOAT}[dtype]
    a = helper.make_tensor_value_info("A", tp, a_shape)
    b = helper.make_tensor_value_info("B", tp, b_shape)
    y = helper.make_tensor_value_info("Y", tp, y_shape)
    node = helper.make_node("Einsum", ["A", "B"], ["Y"], equation=equation)
    return make_model_from_nodes([node], [a, b], [y])


CASES = [
    ("bhwc,hkc->bhwk", [2, 3, 4, 8], [3, 5, 8], [2, 3, 4, 5]),
    ("bhwc,wkc->bhwk", [2, 3, 4, 8], [4, 5, 8], [2, 3, 4, 5]),
    ("ij,jk->ik", [4, 8], [8, 6], [4, 6]),
    ("bhk,bhkv->bhv", [1, 8, 32], [1, 8, 32, 16], [1, 8, 16]),
    ("bhmk,bhk->bhm", [2, 4, 6, 5], [2, 4, 5], [2, 4, 6]),
    # Multi-letter free group on the result.
    ("bk,bkvw->bvw", [2, 8], [2, 8, 3, 4], [2, 3, 4]),
    # Multi-letter contracted group.
    ("bhkl,bhklv->bhv", [2, 3, 4, 5], [2, 3, 4, 5, 6], [2, 3, 6]),
    # No batch letter.
    ("k,kv->v", [8], [8, 6], [6]),
]


class TestEinsum:
    @pytest.mark.parametrize("equation,a_shape,b_shape,y_shape", CASES)
    def test_einsum_f32(self, model_runner, equation, a_shape, b_shape, y_shape):
        model = _make_einsum_model(equation, a_shape, b_shape, y_shape, np.float32)
        rng = np.random.default_rng(11)
        a = rng.uniform(-1, 1, a_shape).astype(np.float32)
        b = rng.uniform(-1, 1, b_shape).astype(np.float32)
        actual, expected = model_runner.run_sample(model, [a, b])
        compare_outputs(actual, expected, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("equation,a_shape,b_shape,y_shape", CASES)
    def test_einsum_f16(self, model_runner, equation, a_shape, b_shape, y_shape):
        model = _make_einsum_model(equation, a_shape, b_shape, y_shape, np.float16)
        rng = np.random.default_rng(12)
        a = rng.uniform(-1, 1, a_shape).astype(np.float16)
        b = rng.uniform(-1, 1, b_shape).astype(np.float16)
        actual, expected = model_runner.run_sample(model, [a, b])
        compare_outputs(actual, expected, atol=2e-2, rtol=1e-2)


def _make_general_model(equation, shapes, y_shape, dtype):
    tp = {np.float16: TensorProto.FLOAT16, np.float32: TensorProto.FLOAT}[dtype]
    names = [f"X{i}" for i in range(len(shapes))]
    inputs = [helper.make_tensor_value_info(n, tp, s) for n, s in zip(names, shapes)]
    y = helper.make_tensor_value_info("Y", tp, y_shape)
    node = helper.make_node("Einsum", names, ["Y"], equation=equation)
    return make_model_from_nodes([node], inputs, [y], opset=12)


# Equation, operand shapes, result shape.
GENERAL_CASES = [
    pytest.param("ij->i", [[4, 7]], [4], id="row_sum"),
    pytest.param("ij->", [[4, 7]], [], id="full_sum"),
    pytest.param("ij->ji", [[4, 7]], [7, 4], id="transpose"),
    pytest.param("ba", [[4, 7]], [7, 4], id="implicit_transpose"),
    pytest.param("bii->bi", [[2, 5, 5]], [2, 5], id="diagonal"),
    pytest.param("ibi->bi", [[5, 3, 5]], [3, 5], id="diagonal_apart"),
    pytest.param("ii", [[6, 6]], [], id="trace"),
    pytest.param("ij,j->i", [[4, 9], [9]], [4], id="matvec"),
    pytest.param("i,i->", [[16], [16]], [], id="dot"),
    pytest.param("i,j", [[3], [5]], [3, 5], id="implicit_outer"),
    pytest.param(
        "...ij,...jk->...ik",
        [[2, 3, 4, 5], [2, 3, 5, 6]],
        [2, 3, 4, 6],
        id="ellipsis",
    ),
    pytest.param(
        "...ij,...jk->...ik",
        [[2, 1, 4, 5], [2, 3, 5, 6]],
        [2, 3, 4, 6],
        id="ellipsis_broadcast",
    ),
    # Implicit: b occurs twice, so it is summed like j.
    pytest.param("bij,bjk", [[2, 4, 5], [2, 5, 3]], [4, 3], id="implicit_two_sums"),
    pytest.param("ij,jk,kl->il", [[3, 4], [4, 5], [5, 6]], [3, 6], id="three_operands"),
    pytest.param("ijk,jl->il", [[3, 4, 7], [4, 5]], [3, 5], id="sum_then_matmul"),
    # Summed letters that are not adjacent: one reduction per run.
    pytest.param("abc->b", [[2, 3, 4]], [3], id="sum_apart"),
    pytest.param("abcd->bd", [[2, 3, 4, 5]], [3, 5], id="sum_apart_two_kept"),
    # A diagonal of an operand that broadcasts along the ellipsis.
    pytest.param(
        "...ii,...i->...i", [[1, 3, 3], [2, 3]], [2, 3], id="diagonal_broadcast"
    ),
    pytest.param(
        "bhqd,bhkd->bhqk",
        [[1, 2, 8, 16], [1, 2, 6, 16]],
        [1, 2, 8, 6],
        id="attention_scores",
    ),
]


class TestEinsumGeneral:
    """Einsum forms beyond a binary contraction with M, N and K: one or three
    operands, implicit outputs, ellipsis (with a broadcast unit axis),
    repeated letters, letters summed out of one operand, and matrix-vector
    and dot products."""

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize("equation,shapes,y_shape", GENERAL_CASES)
    def test_general(self, model_runner, dtype, equation, shapes, y_shape):
        model = _make_general_model(equation, shapes, y_shape, dtype)
        rng = np.random.default_rng(13)
        xs = [rng.uniform(-1, 1, s).astype(dtype) for s in shapes]
        actual, expected = model_runner.run_sample(model, xs)
        tol = 1e-4 if dtype == np.float32 else 2e-2
        compare_outputs(actual, expected, atol=tol, rtol=tol)


# Equation, declared operand shapes, declared result shape. A name is an
# extent only known at run time, and takes its value from _RUN_SIZES.
DYNAMIC_CASES = [
    pytest.param(
        "bhwc,hkc->bhwk", [["b", 3, 4, 8], [3, 5, 8]], ["b", 3, 4, 5], id="batch"
    ),
    pytest.param(
        "bhwc,wkc->bhwk",
        [["b", 3, 4, 8], [4, 5, 8]],
        ["b", 3, 4, 5],
        id="batch_second_axis",
    ),
    # A declares nothing; `c` is 8 on B, and every other letter is read.
    pytest.param(
        "bhwc,hkc->bhwk",
        [["b", "h", "w", "c"], ["h", "k", 8]],
        ["b", "h", "w", "k"],
        id="extent_from_other_operand",
    ),
    pytest.param("ij,jk->ik", [["i", "j"], ["j", "k"]], ["i", "k"], id="matmul"),
    pytest.param("ij,j->i", [["i", "j"], ["j"]], ["i"], id="matvec"),
    pytest.param("i,i->", [["n"], ["n"]], [], id="dot"),
    pytest.param("i,j->ij", [["i"], ["j"]], ["i", "j"], id="outer"),
    pytest.param("ijk->k", [["i", 5, "k"]], ["k"], id="reduce"),
    pytest.param("ijk->kij", [["i", 5, "k"]], ["k", "i", 5], id="permute"),
    pytest.param("bii->bi", [["b", 5, 5]], ["b", 5], id="diagonal"),
    # The unit axis is on the second operand: ONNX shape inference takes a
    # letter's extent from the first operand that has it, so the other way
    # round it types the result batch as 1, and the lowering declines.
    pytest.param(
        "bij,bjk->bik", [["b", 4, 5], [1, 5, 6]], ["b", 4, 6], id="unit_axis_broadcast"
    ),
    pytest.param(
        "...ij,...jk->...ik",
        [["b", 3, 4, 5], ["b", 3, 5, 6]],
        ["b", 3, 4, 6],
        id="ellipsis",
    ),
    pytest.param(
        "ij,jk,kl->il",
        [["i", 4], [4, "k"], ["k", 6]],
        ["i", 6],
        id="three_operands",
    ),
    pytest.param(
        "ijk,jl->il", [["i", 4, "k"], [4, "l"]], ["i", "l"], id="sum_then_matmul"
    ),
    pytest.param(
        "bhqd,bhkd->bhqk",
        [["b", 2, "i", 16], ["b", 2, "k", 16]],
        ["b", 2, "i", "k"],
        id="attention_scores",
    ),
]

# Two sizes per name, so a destination sized from the wrong operand or axis
# is wrong for at least one of them. `c` has to be the 8 the other operand
# declares.
_RUN_SIZES = [
    {"b": 1, "c": 8, "h": 3, "i": 2, "j": 5, "k": 4, "l": 3, "n": 7, "w": 2},
    {"b": 3, "c": 8, "h": 5, "i": 6, "j": 3, "k": 2, "l": 5, "n": 16, "w": 4},
]


# Equation, declared operand shapes, declared result shape, run-time sizes with
# a 0 among them. Each op the lowering emits gets an empty operand.
EMPTY_CASES = [
    pytest.param(
        "ij,jk->ik",
        [["i", "j"], ["j", "k"]],
        ["i", "k"],
        {"i": 2, "j": 0, "k": 4},
        id="matmul_summed",
    ),
    pytest.param(
        "ij,jk->ik",
        [["i", "j"], ["j", "k"]],
        ["i", "k"],
        {"i": 0, "j": 3, "k": 4},
        id="matmul_rows",
    ),
    pytest.param(
        "bij,bjk->bik",
        [["b", "i", "j"], ["b", "j", "k"]],
        ["b", "i", "k"],
        {"b": 0, "i": 2, "j": 3, "k": 4},
        id="matmul_batch",
    ),
    pytest.param("ij->i", [["i", "j"]], ["i"], {"i": 3, "j": 0}, id="reduce_summed"),
    pytest.param("ij->i", [["i", "j"]], ["i"], {"i": 0, "j": 3}, id="reduce_kept"),
    pytest.param(
        "ij,k->ik",
        [["i", "j"], ["k"]],
        ["i", "k"],
        {"i": 3, "j": 0, "k": 4},
        id="reduce_then_outer",
    ),
    pytest.param("i,j->ij", [["i"], ["j"]], ["i", "j"], {"i": 0, "j": 4}, id="outer"),
    pytest.param("i,i->", [["i"], ["i"]], [], {"i": 0}, id="dot"),
]


def _bind(shape, sizes):
    return [sizes[d] if isinstance(d, str) else d for d in shape]


class TestEinsumDynamic:
    """Einsum whose extents are only known at run time: the sizes of the
    intermediate reshapes and of the result are computed in the graph."""

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize("sizes", _RUN_SIZES, ids=["small", "large"])
    @pytest.mark.parametrize("equation,shapes,y_shape", DYNAMIC_CASES)
    def test_dynamic_extents(
        self, model_runner, dtype, sizes, equation, shapes, y_shape
    ):
        model = _make_general_model(equation, shapes, y_shape, dtype)
        rng = np.random.default_rng(17)
        xs = [rng.uniform(-1, 1, _bind(s, sizes)).astype(dtype) for s in shapes]
        actual, expected = model_runner.run_sample(model, xs)
        assert actual[0].shape == tuple(_bind(y_shape, sizes))
        tol = 1e-4 if dtype == np.float32 else 2e-2
        compare_outputs(actual, expected, atol=tol, rtol=tol)

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize("equation,shapes,y_shape,sizes", EMPTY_CASES)
    def test_empty_extents(self, model_runner, dtype, equation, shapes, y_shape, sizes):
        """An extent of 0 at run time: a sum over it is 0, and a result that
        has it is empty."""
        model = _make_general_model(equation, shapes, y_shape, dtype)
        xs = [np.ones(_bind(s, sizes), dtype=dtype) for s in shapes]
        actual, expected = model_runner.run_sample(model, xs)
        # The reference cache returns a scalar with shape (1,), so the shape is
        # checked against the declared one.
        shape = tuple(_bind(y_shape, sizes))
        assert actual[0].shape == shape
        np.testing.assert_array_equal(actual[0], expected[0].reshape(shape))


# Equation, declared operand shapes, declared result shape, run-time shapes
# the lowering is built for, and run-time shapes where one axis of a letter
# is 1 and the other is not. ONNX broadcasts the second set; the lowering
# does not, and has to reject it.
MISMATCH_CASES = [
    # The first operand states the batch, the second leaves it open.
    pytest.param(
        "...ij,...jk->...ik",
        [[3, 2, 4], ["b", 4, 2]],
        [3, 2, 2],
        [[3, 2, 4], [3, 4, 2]],
        [[3, 2, 4], [1, 4, 2]],
        id="static_on_other_operand",
    ),
    # `j` is open on both operands, and the first one sizes the result.
    pytest.param(
        "ij,jk->ik",
        [["i", "j"], ["m", "k"]],
        ["i", "k"],
        [[2, 5], [5, 4]],
        [[2, 5], [1, 4]],
        id="second_operand_shorter",
    ),
    pytest.param(
        "ij,jk->ik",
        [["i", "j"], ["m", "k"]],
        ["i", "k"],
        [[2, 5], [5, 4]],
        [[2, 1], [5, 4]],
        id="first_operand_shorter",
    ),
]


class TestEinsumExtentMismatch:
    """A run-time extent that differs from the one its letter has on another
    operand fails the run. Reading the shorter operand with the longer extent
    would go past its end, and sizing the result from the shorter one would
    drop elements."""

    @pytest.mark.parametrize("equation,shapes,y_shape,good,bad", MISMATCH_CASES)
    def test_unequal_extents_fail(
        self, model_runner, request, equation, shapes, y_shape, good, bad
    ):
        model = _make_general_model(equation, shapes, y_shape, np.float32)
        rng = np.random.default_rng(23)
        case = request.node.callspec.id
        # Equal extents prove that the graph compiles and runs on the backend.
        xs = [rng.uniform(-1, 1, s).astype(np.float32) for s in good]
        actual, expected = model_runner.run_sample(
            model, xs, name=f"einsum_equal_extents_{case}"
        )
        compare_outputs(actual, expected, atol=1e-4, rtol=1e-4)

        xs = [rng.uniform(-1, 1, s).astype(np.float32) for s in bad]
        with pytest.raises(Exception, match="inference_compute"):
            model_runner.run_sample(model, xs, name=f"einsum_unequal_extents_{case}")

    def test_unequal_extents_fail_in_if_branch(self, model_runner):
        """A failing extent check inside an outlined If branch ends the run
        when taken, and does not fire when the branch is skipped."""
        then_graph = helper.make_graph(
            [helper.make_node("Einsum", ["a", "b"], ["y_then"], equation="ij,jk->ik")],
            "then_branch",
            [],
            [helper.make_tensor_value_info("y_then", TensorProto.FLOAT, ["i", "k"])],
        )
        else_graph = helper.make_graph(
            [
                helper.make_node(
                    "ConstantOfShape",
                    ["out_shape"],
                    ["y_else"],
                    value=helper.make_tensor("v", TensorProto.FLOAT, [1], [0.0]),
                )
            ],
            "else_branch",
            [],
            [helper.make_tensor_value_info("y_else", TensorProto.FLOAT, ["i", "k"])],
        )
        nodes = [
            helper.make_node(
                "If",
                ["cond"],
                ["y"],
                then_branch=then_graph,
                else_branch=else_graph,
            )
        ]
        inputs = [
            helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
            helper.make_tensor_value_info("a", TensorProto.FLOAT, ["i", "j"]),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, ["m", "k"]),
        ]
        outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["i", "k"])]
        inits = [numpy_helper.from_array(np.array([2, 4], dtype=np.int64), "out_shape")]
        model = make_model_from_nodes(nodes, inputs, outputs, initializers=inits)

        rng = np.random.default_rng(29)
        a_good = rng.uniform(-1, 1, (2, 5)).astype(np.float32)
        b_good = rng.uniform(-1, 1, (5, 4)).astype(np.float32)
        actual, expected = model_runner.run_sample(
            model,
            [np.array(True), a_good, b_good],
            name="einsum_if_branch_equal",
        )
        compare_outputs(actual, expected, atol=1e-4, rtol=1e-4)

        b_bad = rng.uniform(-1, 1, (1, 4)).astype(np.float32)
        # Untaken branch: unequal extents do not fail.
        actual, expected = model_runner.run_sample(
            model,
            [np.array(False), a_good, b_bad],
            name="einsum_if_branch_skipped",
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

        # Taken branch: extent check fails the run.
        with pytest.raises(Exception, match="inference_compute"):
            model_runner.run_sample(
                model,
                [np.array(True), a_good, b_bad],
                name="einsum_if_branch_mismatch",
            )

    def test_unequal_extents_fail_in_loop_body(self, model_runner):
        """A failing extent check inside a Loop body ends the run."""
        body = helper.make_graph(
            [
                helper.make_node("Identity", ["cond_in"], ["cond_out"]),
                helper.make_node("Einsum", ["a", "b"], ["ab"], equation="ij,jk->ik"),
                helper.make_node("Add", ["acc_in", "ab"], ["acc_out"]),
            ],
            "body",
            [
                helper.make_tensor_value_info("iter", TensorProto.INT64, []),
                helper.make_tensor_value_info("cond_in", TensorProto.BOOL, []),
                helper.make_tensor_value_info("acc_in", TensorProto.FLOAT, [2, 4]),
            ],
            [
                helper.make_tensor_value_info("cond_out", TensorProto.BOOL, []),
                helper.make_tensor_value_info("acc_out", TensorProto.FLOAT, [2, 4]),
            ],
        )
        model = make_model_from_nodes(
            [helper.make_node("Loop", ["trip", "cond", "acc"], ["y"], body=body)],
            [
                helper.make_tensor_value_info("a", TensorProto.FLOAT, [2, "j"]),
                helper.make_tensor_value_info("b", TensorProto.FLOAT, ["m", 4]),
                helper.make_tensor_value_info("acc", TensorProto.FLOAT, [2, 4]),
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
            initializers=[
                numpy_helper.from_array(np.array(3, dtype=np.int64), "trip"),
                numpy_helper.from_array(np.array(True), "cond"),
            ],
        )
        rng = np.random.default_rng(31)
        a, b, acc = (
            rng.uniform(-1, 1, s).astype(np.float32) for s in ((2, 5), (5, 4), (2, 4))
        )
        actual, expected = model_runner.run_sample(
            model, [a, b, acc], name="einsum_loop_body_equal"
        )
        compare_outputs(actual, expected, atol=1e-4, rtol=1e-4)

        with pytest.raises(Exception, match="inference_compute"):
            model_runner.run_sample(
                model, [a, b[:1], acc], name="einsum_loop_body_mismatch"
            )


_HEIGHT = 3
_WIDTH = 4
_CHANNELS = 8
_TABLE = 5


def _einsum_after_computed_reshape(dtype):
    """``x[batch, H * W, C]`` -> ``y[batch, H, W, K]``.

    A Reshape splits the token dim into rows of ``W``, and an Einsum
    contracts the channels with a constant table. Two entries of the Reshape
    target are quotients of ``Shape`` entries, so the target is not a
    constant.
    """
    tp = {np.float16: TensorProto.FLOAT16, np.float32: TensorProto.FLOAT}[dtype]
    table = (
        np.random.default_rng(19)
        .uniform(-1, 1, [_HEIGHT, _TABLE, _CHANNELS])
        .astype(dtype)
    )
    initializers = [
        numpy_helper.from_array(np.array([0], dtype=np.int64), "zero_vec"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "one_vec"),
        numpy_helper.from_array(np.array([_WIDTH], dtype=np.int64), "width_vec"),
        numpy_helper.from_array(np.array([_WIDTH, _CHANNELS], dtype=np.int64), "tail"),
        numpy_helper.from_array(table, "table"),
    ]
    nodes = [
        helper.make_node("Shape", ["x"], ["shape"]),
        helper.make_node("Gather", ["shape", "zero_vec"], ["batch_dim"], axis=0),
        helper.make_node("Gather", ["shape", "one_vec"], ["tokens"], axis=0),
        helper.make_node("Mul", ["batch_dim", "tokens"], ["batch_tokens"]),
        helper.make_node("Div", ["batch_tokens", "tokens"], ["batch_vec"]),
        helper.make_node("Div", ["tokens", "width_vec"], ["rows_vec"]),
        helper.make_node(
            "Concat", ["batch_vec", "rows_vec", "tail"], ["target"], axis=0
        ),
        helper.make_node("Reshape", ["x", "target"], ["grid"]),
        helper.make_node(
            "Einsum", ["grid", "table"], ["scores"], equation="bhwc,hkc->bhwk"
        ),
        # Keeps the Einsum result interior: a graph output has a declared shape.
        helper.make_node("Sigmoid", ["scores"], ["y"]),
    ]
    x = helper.make_tensor_value_info("x", tp, ["batch", "tokens", _CHANNELS])
    y = helper.make_tensor_value_info("y", tp, [None, _HEIGHT, _WIDTH, _TABLE])
    # Opset 13: from opset 14 a Reshape with a computed target still gets its
    # rank from the length of the target, and nothing arrives unranked.
    return make_model_from_nodes(nodes, [x], [y], initializers=initializers, opset=13)


class TestEinsumUnrankedResult:
    """An Einsum whose result has no rank at import.

    Shape inference for an opset-13 Reshape needs a constant target, so the
    values after a Reshape with a computed target arrive unranked and no
    intermediate shape is stored. The compiler has to work out the Einsum
    result rank from the equation before it can lower the op.
    """

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize("batch", [1, 3])
    def test_einsum_after_computed_reshape(self, model_runner, dtype, batch):
        model = _einsum_after_computed_reshape(dtype)
        rng = np.random.default_rng(batch)
        x = rng.uniform(-1, 1, [batch, _HEIGHT * _WIDTH, _CHANNELS]).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        assert actual[0].shape == (batch, _HEIGHT, _WIDTH, _TABLE)
        tol = 1e-4 if dtype == np.float32 else 2e-2
        compare_outputs(actual, expected, atol=tol, rtol=tol)
