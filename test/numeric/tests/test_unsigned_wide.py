#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""uint32 and uint64 tensors: no op may give a silent wrong result.

The runtime has no unsigned 32- or 64-bit type. The ops that copy elements, and
those that do not depend on the sign (see also test_bitwise.py), run on the GPU
and are exact. Every other op must refuse the model, so that it fails when the
CPU fallback is off and gives the exact CPU result when it is on.
"""

import numpy as np
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from framework.onnx_utils import make_model_from_nodes

# Each case: op, output type (None: the type of the input), number of inputs.
OPS = [
    ("Less", TensorProto.BOOL, 2),
    ("Greater", TensorProto.BOOL, 2),
    ("Add", None, 2),
    ("Mul", None, 2),
    ("Div", None, 2),
    ("Mod", None, 2),
    ("Min", None, 2),
    ("Max", None, 2),
]
CASTS = [TensorProto.FLOAT, TensorProto.INT32, TensorProto.INT64, TensorProto.BOOL]
DTYPES = [np.uint32, np.uint64]


def _values(dtype):
    bits = np.iinfo(dtype).bits
    top = 1 << (bits - 1)
    values = np.array([1, 2, 3, top - 1, top, top + 1, 2 * top - 1], dtype)
    n = len(values)
    return np.repeat(values, n), np.tile(values, n)


def _session(backend, model, fallback):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    if not fallback:
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options.add_provider_for_devices(
        [backend._ep_device], dict(backend._provider_options)
    )
    return ort.InferenceSession(model.SerializeToString(), sess_options=options)


@pytest.fixture(autouse=True)
def _no_strict(monkeypatch):
    """A refused model is the expected result here, so it must not abort."""
    monkeypatch.delenv("HIPDNN_EP_STRICT", raising=False)


def _check_refused(model_runner, model, feeds):
    backend = model_runner.backend
    if not hasattr(backend, "_ep_device"):
        pytest.skip("requires the ORT EP backend")
    with pytest.raises(Exception, match="fallback|CPU"):
        _session(backend, model, fallback=False)
    actual = _session(backend, model, fallback=True).run(None, feeds)
    expected = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, feeds)
    for a, e in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, e, strict=True)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("op,out,arity", OPS, ids=[o[0] for o in OPS])
def test_op(model_runner, op, out, arity, dtype):
    elem = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    a, b = _values(dtype)
    names = ["A", "B"][:arity]
    model = make_model_from_nodes(
        [helper.make_node(op, names, ["Y"])],
        [helper.make_tensor_value_info(n, elem, a.shape) for n in names],
        [helper.make_tensor_value_info("Y", out or elem, a.shape)],
        opset=18,
    )
    _check_refused(model_runner, model, dict(list(zip("AB", (a, b)))[:arity]))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("to", CASTS, ids=TensorProto.DataType.Name)
def test_cast_from(model_runner, to, dtype):
    elem = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    a, _ = _values(dtype)
    model = make_model_from_nodes(
        [helper.make_node("Cast", ["A"], ["Y"], to=to)],
        [helper.make_tensor_value_info("A", elem, a.shape)],
        [helper.make_tensor_value_info("Y", to, a.shape)],
        opset=18,
    )
    _check_refused(model_runner, model, {"A": a})


@pytest.mark.parametrize("dtype", DTYPES)
def test_hidden_between_casts(model_runner, dtype):
    """int64 inputs and outputs, an unsigned tensor only inside the graph."""
    elem = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    a = np.array([-1, -7, 0, 5, 2**31, 2**32 + 3, -(2**63)], np.int64)
    model = make_model_from_nodes(
        [
            helper.make_node("Cast", ["A"], ["U"], to=elem),
            helper.make_node("Div", ["U", "K"], ["Q"]),
            helper.make_node("Cast", ["Q"], ["Y"], to=TensorProto.INT64),
        ],
        [helper.make_tensor_value_info("A", TensorProto.INT64, a.shape)],
        [helper.make_tensor_value_info("Y", TensorProto.INT64, a.shape)],
        initializers=[numpy_helper.from_array(np.array(3, dtype), "K")],
        opset=18,
    )
    _check_refused(model_runner, model, {"A": a})


@pytest.mark.parametrize("dtype", DTYPES)
def test_bitwise_constant(model_runner, dtype):
    """An initializer above the signed range runs on the GPU and is exact."""
    elem = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    a, _ = _values(dtype)
    top = 1 << (np.iinfo(dtype).bits - 1)
    model = make_model_from_nodes(
        [
            helper.make_node("BitwiseXor", ["A", "K"], ["X"]),
            helper.make_node("BitwiseAnd", ["X", "L"], ["Y"]),
        ],
        [helper.make_tensor_value_info("A", elem, a.shape)],
        [helper.make_tensor_value_info("Y", elem, a.shape)],
        initializers=[
            numpy_helper.from_array(np.full(a.shape, top + 5, dtype), "K"),
            numpy_helper.from_array(np.array(2 * top - 3, dtype), "L"),
        ],
        opset=18,
    )
    actual, expected = model_runner.run_sample(model, [a])
    np.testing.assert_array_equal(actual[0], expected[0], strict=True)


# Ops that move or select whole elements and never read the value. Each case:
# the nodes, the shape of X (the uint tensor), the other inputs, the
# initializers, and whether it also runs with unknown dimensions.
def _i64(*values):
    return np.array(values, np.int64)


_ASYMMETRIC = {
    "mode": "nearest",
    "nearest_mode": "floor",
    "coordinate_transformation_mode": "asymmetric",
}
_MASK = np.arange(24).reshape(4, 6) % 3 == 0
_node = helper.make_node
MOVES = {
    "transpose_20x20": ([_node("Transpose", ["X"], ["Y"], perm=[1, 0])], (20, 20)),
    "transpose_rank4": (
        [_node("Transpose", ["X"], ["Y"], perm=[0, 3, 1, 2])],
        (2, 3, 4, 5),
    ),
    "transpose_rank5": (
        [_node("Transpose", ["X"], ["Y"], perm=[4, 2, 0, 3, 1])],
        (2, 3, 4, 5, 3),
    ),
    "slice_constant": (
        [_node("Slice", ["X", "s", "e", "a"], ["Y"])],
        (20, 20),
        {},
        {"s": _i64(5), "e": _i64(15), "a": _i64(0)},
    ),
    "slice_runtime": (
        [_node("Slice", ["X", "s", "e", "a"], ["Y"])],
        (20, 20),
        {"s": _i64(5), "e": _i64(15)},
        {"a": _i64(1)},
    ),
    "slice_step": (
        [_node("Slice", ["X", "s", "e", "a", "t"], ["Y"])],
        (20, 20),
        {},
        {"s": _i64(-1, 1), "e": _i64(-21, 19), "a": _i64(0, 1), "t": _i64(-1, 3)},
    ),
    "reshape": ([_node("Reshape", ["X", "s"], ["Y"])], (4, 6), {}, {"s": _i64(-1, 3)}),
    "reshape_runtime": (
        [_node("Reshape", ["X", "s"], ["Y"])],
        (4, 6),
        {"s": _i64(3, 8)},
    ),
    "squeeze": ([_node("Squeeze", ["X", "a"], ["Y"])], (4, 1, 6), {}, {"a": _i64(1)}),
    "unsqueeze": (
        [_node("Unsqueeze", ["X", "a"], ["Y"])],
        (4, 6),
        {},
        {"a": _i64(0, 3)},
    ),
    "flatten": ([_node("Flatten", ["X"], ["Y"], axis=1)], (4, 2, 3)),
    "identity": ([_node("Identity", ["X"], ["Y"])], (4, 6)),
    "concat": ([_node("Concat", ["X", "X", "K"], ["Y"], axis=0)], (4, 6)),
    "concat_last": ([_node("Concat", ["X", "K"], ["Y"], axis=1)], (4, 6)),
    "split": (
        [_node("Split", ["X", "p"], ["Y", "Z"], axis=1)],
        (4, 6),
        {},
        {"p": _i64(2, 4)},
    ),
    "gather": (
        [_node("Gather", ["X", "i"], ["Y"], axis=1)],
        (4, 6),
        {"i": _i64(5, 0, -1)},
    ),
    "gather_scalar": (
        [_node("Gather", ["X", "i"], ["Y"])],
        (4, 6),
        {},
        {"i": np.array(2)},
    ),
    "gather_elements": (
        [_node("GatherElements", ["X", "i"], ["Y"], axis=1)],
        (4, 6),
        {"i": np.arange(8).reshape(4, 2) % 6},
    ),
    "gather_nd": (
        [_node("GatherND", ["X", "i"], ["Y"])],
        (4, 6),
        {"i": np.array([[3, 5], [0, 1], [-1, 0]])},
    ),
    "expand": ([_node("Expand", ["X", "s"], ["Y"])], (4, 1), {}, {"s": _i64(3, 1, 6)}),
    "expand_runtime": (
        [_node("Expand", ["X", "s"], ["Y"])],
        (4, 1),
        {"s": _i64(3, 1, 6)},
    ),
    "tile": ([_node("Tile", ["X", "r"], ["Y"])], (4, 6), {}, {"r": _i64(2, 3)}),
    "scatter_elements": (
        [_node("ScatterElements", ["X", "i", "K"], ["Y"], axis=0)],
        (4, 6),
        {"i": np.tile(np.array([3, 0, 2, 1]), (6, 1)).T},
    ),
    "scatter_nd": (
        [
            _node("Slice", ["K", "s", "e"], ["U"]),
            _node("ScatterND", ["X", "i", "U"], ["Y"]),
        ],
        (4, 6),
        {"i": np.array([[3], [1]])},
        {"s": _i64(0), "e": _i64(2)},
    ),
    "where": ([_node("Where", ["m", "X", "K"], ["Y"])], (4, 6), {"m": _MASK}),
    "where_broadcast": (
        [_node("Gather", ["K", "i"], ["k"]), _node("Where", ["m", "X", "k"], ["Y"])],
        (4, 6),
        {"m": _MASK[:, :1]},
        {"i": np.array(1)},
    ),
    "shape": ([_node("Shape", ["X"], ["Y"])], (4, 6)),
    "size": ([_node("Size", ["X"], ["Y"])], (4, 6)),
    "depth_to_space": (
        [_node("DepthToSpace", ["X"], ["Y"], blocksize=2)],
        (1, 8, 3, 5),
    ),
    "space_to_depth": (
        [_node("SpaceToDepth", ["X"], ["Y"], blocksize=2)],
        (1, 2, 4, 6),
    ),
    "compress": (
        [_node("Compress", ["X", "m"], ["Y"], axis=1)],
        (4, 6),
        {"m": _MASK[0]},
    ),
    "trilu_lower": ([_node("Trilu", ["X"], ["Y"], upper=0)], (5, 6)),
    # Row 0, with the special values, is kept.
    "trilu_upper": ([_node("Trilu", ["X"], ["Y"], upper=1)], (5, 6)),
    "trilu_k": (
        [_node("Trilu", ["X", "k"], ["Y"], upper=0)],
        (5, 6),
        {},
        {"k": np.array(4)},
    ),
    "pad_zero": (
        [_node("Pad", ["X", "p"], ["Y"])],
        (4, 6),
        {},
        {"p": _i64(1, 0, 2, 3)},
    ),
    "pad_value": (
        [
            _node("Gather", ["K", "j"], ["r"]),
            _node("Gather", ["r", "j"], ["k"]),
            _node("Pad", ["X", "p", "k"], ["Y"]),
        ],
        (4, 6),
        {},
        {"p": _i64(1, 0, 2, 3), "j": np.array(1)},
    ),
    "pad_reflect": (
        [_node("Pad", ["X", "p"], ["Y"], mode="reflect")],
        (4, 6),
        {},
        {"p": _i64(1, 0, 2, 3)},
    ),
    "pad_edge": (
        [_node("Pad", ["X", "p"], ["Y"], mode="edge")],
        (4, 6),
        {},
        {"p": _i64(1, 0, 2, 3)},
    ),
    "onehot": (
        [
            _node("Slice", ["X", "b", "e"], ["v"]),
            _node("OneHot", ["q", "d", "v"], ["Y"]),
        ],
        (6,),
        {"q": _i64(0, 2, 1)},
        # The bits of a NaN and the largest value: no float type keeps both.
        {"b": _i64(2), "e": _i64(4), "d": np.array(4)},
    ),
    "constant_of_shape": (
        [
            _node("ConstantOfShape", ["s"], ["c"], value="FILL"),
            _node("Concat", ["X", "c"], ["Y"], axis=0),
        ],
        (4, 6),
        {},
        {"s": _i64(2, 6)},
    ),
    "constant_of_shape_runtime": (
        [
            _node("ConstantOfShape", ["s"], ["c"], value="FILL"),
            _node("Concat", ["X", "c"], ["Y"], axis=0),
        ],
        (4, 6),
        {"s": _i64(2, 6)},
    ),
    "resize_nearest_up": (
        [_node("Resize", ["X", "", "f"], ["Y"], **_ASYMMETRIC)],
        (1, 2, 4, 6),
        {},
        {"f": np.array([1, 1, 2, 2], np.float32)},
    ),
    "resize_nearest_down": (
        [_node("Resize", ["X", "", "f"], ["Y"], **_ASYMMETRIC)],
        (1, 2, 4, 6),
        {},
        {"f": np.array([1, 1, 0.5, 0.5], np.float32)},
    ),
    "cast_same_type": ([_node("Cast", ["X"], ["Y"], to="SAME")], (4, 6)),
    "cast_like_same_type": ([_node("CastLike", ["X", "K"], ["Y"])], (4, 6)),
    "equal": ([_node("Equal", ["X", "B"], ["Y"])], (4, 6)),
    "nonzero": ([_node("NonZero", ["X"], ["Y"])], (4, 6)),
    "chain": (
        [
            _node("Transpose", ["X"], ["t"], perm=[1, 0]),
            _node("Reshape", ["t", "s"], ["r"]),
            _node("Concat", ["r", "r"], ["c"], axis=1),
            _node("Slice", ["c", "b", "e", "a"], ["Y"]),
        ],
        (4, 6),
        {},
        {"s": _i64(8, 3), "b": _i64(1), "e": _i64(5), "a": _i64(1)},
    ),
}


def _special(values):
    """X with values that f32 and the signed types read in another way, and a B
    that equals X in half of the places."""
    bits = values.dtype.itemsize * 8
    top = 1 << (bits - 1)
    # A float operation changes a signalling NaN into a quiet one.
    signalling = 0x7F800001 if bits == 32 else 0x7FF0000000000001
    quiet = 0x7FC00001 if bits == 32 else 0x7FF8000000000001
    special = [0, top, signalling, 2 * top - 1, quiet, 1, top + 1]
    x = values.copy()
    x.flat[: len(special)] = np.array(special, x.dtype)[: x.size]
    b = np.where(np.arange(x.size).reshape(x.shape) % 2 == 0, x, values)
    b.flat[1] = 0
    return x, b


def _move_model(name, dtype, dynamic):
    nodes, shape, feeds, inits = (MOVES[name] + ({}, {}))[:4]
    elem = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    rng = np.random.default_rng(3)
    top = np.iinfo(dtype).max
    draw = lambda: rng.integers(0, top, shape, dtype, endpoint=True)  # noqa: E731
    x, b = _special(draw())
    feeds = {"X": x, **{k: np.asarray(v) for k, v in feeds.items()}}
    inits = {k: np.asarray(v) for k, v in inits.items()}
    used = {i for node in nodes for i in node.input}
    if "K" in used:
        inits["K"] = draw()
    if "B" in used:
        feeds["B"] = b
    nodes = [helper.NodeProto.FromString(n.SerializeToString()) for n in nodes]
    for node in nodes:
        for attr in node.attribute:
            if attr.s == b"SAME":
                attr.CopyFrom(helper.make_attribute("to", elem))
            elif attr.s == b"FILL":
                fill = numpy_helper.from_array(np.array([top - 2], dtype))
                attr.CopyFrom(helper.make_attribute("value", fill))

    def info(key, value, unknown):
        dims = [f"{key}{i}" for i in range(value.ndim)] if unknown else value.shape
        elem_type = helper.np_dtype_to_tensor_dtype(value.dtype)
        return helper.make_tensor_value_info(key, elem_type, dims)

    def build(outputs):
        return make_model_from_nodes(
            nodes,
            [info(k, v, dynamic and k in ("X", "B")) for k, v in feeds.items()],
            outputs,
            initializers=[numpy_helper.from_array(v, k) for k, v in inits.items()],
            opset=18,
        )

    names = list(nodes[-1].output)
    draft = build([helper.make_tensor_value_info(n, elem, ()) for n in names])
    if name.startswith("resize"):
        # The reference implementation interpolates in double.
        up = np.repeat(np.repeat(x, 2, axis=2), 2, axis=3)
        expected = [up if name == "resize_nearest_up" else x[:, :, ::2, ::2]]
    else:
        expected = [np.asarray(v) for v in ReferenceEvaluator(draft).run(None, feeds)]
    outputs = [info(n, v, dynamic) for n, v in zip(names, expected)]
    return build(outputs), feeds, expected


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
@pytest.mark.parametrize("name", MOVES)
def test_exact_on_gpu(model_runner, name, dynamic, dtype):
    """Random values of the full range, no CPU fallback, every bit equal."""
    if name == "nonzero" and not dynamic:
        pytest.skip("the number of results is not static")
    backend = model_runner.backend
    if not hasattr(backend, "_ep_device"):
        pytest.skip("requires the ORT EP backend")
    model, feeds, expected = _move_model(name, dtype, dynamic)
    actual = _session(backend, model, fallback=False).run(None, feeds)
    for a, e in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, e, strict=True)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
@pytest.mark.parametrize("opset", [8, 9])
def test_upsample_nearest(model_runner, opset, dynamic, dtype):
    """Opset 8 has the scales in an attribute, opset 9 in an input. The spatial
    dimensions are static, as the lowering needs them."""
    backend = model_runner.backend
    if not hasattr(backend, "_ep_device"):
        pytest.skip("requires the ORT EP backend")
    elem = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    rng = np.random.default_rng(5)
    top = np.iinfo(dtype).max
    x, _ = _special(rng.integers(0, top, (2, 3, 4, 6), dtype, endpoint=True))
    scales = np.array([1, 1, 2, 3], np.float32)
    if opset == 8:
        node, inits = _node("Upsample", ["X"], ["Y"], scales=scales.tolist()), []
    else:
        node = _node("Upsample", ["X", "s"], ["Y"])
        inits = [numpy_helper.from_array(scales, "s")]
    batch = ["n", "c"] if dynamic else [2, 3]
    model = make_model_from_nodes(
        [node],
        [helper.make_tensor_value_info("X", elem, [*batch, 4, 6])],
        [helper.make_tensor_value_info("Y", elem, [*batch, 8, 18])],
        initializers=inits,
        opset=opset,
    )
    actual = _session(backend, model, fallback=False).run(None, {"X": x})
    expected = np.repeat(np.repeat(x, 2, axis=2), 3, axis=3)
    np.testing.assert_array_equal(actual[0], expected, strict=True)


@pytest.mark.parametrize("dtype", DTYPES)
def test_scatter_reduction(model_runner, dtype):
    """With a reduction a scatter computes, so it is refused."""
    elem = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    a = np.array([1, 2, 3, np.iinfo(dtype).max - 1], dtype)
    model = make_model_from_nodes(
        [_node("ScatterElements", ["A", "i", "U"], ["Y"], reduction="max")],
        [helper.make_tensor_value_info("A", elem, [4])],
        [helper.make_tensor_value_info("Y", elem, [4])],
        initializers=[
            numpy_helper.from_array(_i64(3, 0), "i"),
            numpy_helper.from_array(np.array([5, 7], dtype), "U"),
        ],
        opset=18,
    )
    _check_refused(model_runner, model, {"A": a})


@pytest.mark.parametrize("dtype", DTYPES)
def test_onehot_indices(model_runner, capfd, dtype):
    """The kernel would read the largest index as -1 and set the last class."""
    backend = model_runner.backend
    if not hasattr(backend, "_ep_device"):
        pytest.skip("requires the ORT EP backend")
    elem = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    model = make_model_from_nodes(
        [_node("OneHot", ["i", "d", "v"], ["Y"])],
        [helper.make_tensor_value_info("i", elem, [3])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 4])],
        initializers=[
            numpy_helper.from_array(np.array(4, np.int64), "d"),
            numpy_helper.from_array(np.array([0, 1], np.float32), "v"),
        ],
        opset=18,
    )
    # ONNX Runtime CPU may have no kernel either, hence the second text.
    with pytest.raises(Exception, match="fallback|is not set"):
        _session(backend, model, fallback=False)
    # The message that the EP gives to ONNX Runtime names the op.
    assert "failed: no GPU kernel for 'onnx.OneHot'" in capfd.readouterr().err


def _control_flow(kind, dtype):
    """If, Loop and Scan that pass X through moves in their bodies."""
    elem = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    bool_, int64 = TensorProto.BOOL, TensorProto.INT64
    info = helper.make_tensor_value_info
    swap = [_node("Transpose", ["v"], ["a"], perm=[1, 0])]
    back = [
        _node("Gather", ["a", "ix"], ["g"]),
        _node("Transpose", ["g"], ["w"], perm=[1, 0]),
    ]
    inputs = [info("X", elem, [4, 6])]
    out_shape = [4, 6]
    inits = [numpy_helper.from_array(_i64(5, 3, 1, 4, 2, 0), "ix")]
    if kind == "If":
        branches = [
            helper.make_graph(
                [_node("Transpose", [v], [v + "t"], perm=[1, 0])],
                v,
                [],
                [info(v + "t", elem, [6, 4])],
            )
            for v in ("X", "K")
        ]
        node = _node(
            "If", ["c"], ["Y"], then_branch=branches[0], else_branch=branches[1]
        )
        inputs += [info("K", elem, [4, 6]), info("c", bool_, [])]
        out_shape = [6, 4]
        inits = []
    elif kind == "Loop":
        body = helper.make_graph(
            [_node("Identity", ["ci"], ["co"]), *swap, *back],
            "body",
            [info("i", int64, []), info("ci", bool_, []), info("v", elem, [4, 6])],
            [info("co", bool_, []), info("w", elem, [4, 6])],
        )
        node = _node("Loop", ["n", "", "X"], ["Y"], body=body)
        inits.append(numpy_helper.from_array(np.array(3), "n"))
    else:
        body = helper.make_graph(
            [_node("Gather", ["row", "ix"], ["o"])],
            "body",
            [info("row", elem, [6])],
            [info("o", elem, [6])],
        )
        node = _node("Scan", ["X"], ["Y"], body=body, num_scan_inputs=1)
    return make_model_from_nodes(
        [node], inputs, [info("Y", elem, out_shape)], initializers=inits, opset=18
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["If", "Loop", "Scan"])
def test_control_flow(model_runner, kind, dtype):
    rng = np.random.default_rng(4)
    top = np.iinfo(dtype).max
    feeds = [rng.integers(0, top, (4, 6), dtype, endpoint=True)]
    if kind == "If":
        feeds += [feeds[0][::-1].copy(), np.array(True)]
    actual, expected = model_runner.run_sample(_control_flow(kind, dtype), feeds)
    np.testing.assert_array_equal(actual[0], expected[0], strict=True)
