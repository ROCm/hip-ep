#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A model with BFLOAT16 data is refused, never run with wrong values.

The importer takes f32 for BFLOAT16. Data that ONNX Runtime or the model file
holds has 2 bytes for each element, so a graph input, a graph output or a
constant of this type cannot be read. A value that only exists between two ops
is computed in f32 and stays on the GPU.
"""

import ml_dtypes
import numpy as np
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

from framework.onnx_utils import make_model_from_nodes

BF16, F32 = TensorProto.BFLOAT16, TensorProto.FLOAT
SHAPE = [4, 6]
_node = helper.make_node
_info = helper.make_tensor_value_info


def _constant(name, shape):
    values = np.full(shape, 1.5, ml_dtypes.bfloat16)
    return helper.make_tensor(name, BF16, shape, values.tobytes(), raw=True)


def _cast_add(constant, out="y"):
    """y = x + constant, with the constant cast to f32."""
    return [
        _node("Cast", [constant], [f"{out}_c"], to=F32),
        _node("Add", ["x", f"{out}_c"], [out]),
    ]


def _fill():
    """A ConstantOfShape: the one constant that stays an attribute."""
    return _node("ConstantOfShape", ["s"], ["k"], value=_constant("v", [1]))


def _if_body(initializers, before=()):
    return helper.make_graph(
        [*before, *_cast_add("k", "b")],
        "body",
        [],
        [_info("b", F32, SHAPE)],
        initializer=initializers,
    )


def _loop():
    body = helper.make_graph(
        [
            _node("Identity", ["ci"], ["co"]),
            _node("Cast", ["k"], ["c"], to=F32),
            _node("Add", ["v", "c"], ["w"]),
        ],
        "body",
        [
            _info("i", TensorProto.INT64, []),
            _info("ci", TensorProto.BOOL, []),
            _info("v", F32, SHAPE),
        ],
        [_info("co", TensorProto.BOOL, []), _info("w", F32, SHAPE)],
        initializer=[_constant("k", SHAPE)],
    )
    return _node("Loop", ["n", "", "x"], ["y"], body=body)


def _scan():
    body = helper.make_graph(
        [_node("Cast", ["k"], ["c"], to=F32), _node("Add", ["r", "c"], ["o"])],
        "body",
        [_info("r", F32, SHAPE[1:])],
        [_info("o", F32, SHAPE[1:])],
        initializer=[_constant("k", SHAPE[1:])],
    )
    return _node("Scan", ["x"], ["y"], body=body, num_scan_inputs=1)


def _model(case):
    x, y, inits = _info("x", F32, SHAPE), _info("y", F32, SHAPE), []
    inputs = [x]
    if case == "input":
        nodes, inputs = (
            [_node("Cast", ["x"], ["y"], to=F32)],
            [_info("x", BF16, SHAPE)],
        )
    elif case == "output":
        nodes, y = [_node("Cast", ["x"], ["y"], to=BF16)], _info("y", BF16, SHAPE)
    elif case == "constant":
        nodes, inits = _cast_add("k"), [_constant("k", SHAPE)]
    elif case == "constant_one_element":
        nodes, inits = _cast_add("k"), [_constant("k", [1])]
    elif case == "attribute":
        nodes = [_fill(), *_cast_add("k")]
        inits = [helper.make_tensor("s", TensorProto.INT64, [2], SHAPE)]
    elif case in ("if_body", "if_body_attribute"):
        if case == "if_body":
            bodies = [_if_body([_constant("k", SHAPE)]) for _ in range(2)]
        else:
            bodies = [_if_body([], [_fill()]) for _ in range(2)]
            inits = [helper.make_tensor("s", TensorProto.INT64, [2], SHAPE)]
        nodes = [
            _node("If", ["p"], ["y"], then_branch=bodies[0], else_branch=bodies[1])
        ]
        inputs.append(_info("p", TensorProto.BOOL, []))
    elif case == "loop_body":
        nodes, inits = [_loop()], [helper.make_tensor("n", TensorProto.INT64, [], [2])]
    else:
        nodes = [_scan()]
    return make_model_from_nodes(nodes, inputs, [y], initializers=inits, opset=18)


CASES = [
    "input",
    "output",
    "constant",
    "constant_one_element",
    "attribute",
    "if_body",
    "if_body_attribute",
    "loop_body",
    "scan_body",
]


def _session(model_runner, model, fallback=False):
    backend = model_runner.backend
    if not hasattr(backend, "_ep_device"):
        pytest.skip("requires the ORT EP backend")
    options = ort.SessionOptions()
    # Constant folding on the CPU would remove the type from most of the cases.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    if not fallback:
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options.add_provider_for_devices(
        [backend._ep_device], dict(backend._provider_options)
    )
    return ort.InferenceSession(model.SerializeToString(), sess_options=options)


# The last text is from ONNX Runtime when no provider has a kernel.
NO_PROVIDER = "fallback|NOT_IMPLEMENTED|is not set"


@pytest.mark.parametrize("case", CASES)
def test_refused(model_runner, capfd, case):
    with pytest.raises(Exception, match=NO_PROVIDER):
        _session(model_runner, _model(case))
    assert "has the type BFLOAT16, which is not supported" in capfd.readouterr().err


def test_between_ops_stays(model_runner):
    """Casts to and from BFLOAT16 inside the graph: computed in f32, on the GPU."""
    model = make_model_from_nodes(
        [
            _node("Cast", ["x"], ["b"], to=BF16),
            _node("Add", ["b", "b"], ["s"]),
            _node("Cast", ["s"], ["y"], to=F32),
        ],
        [_info("x", F32, SHAPE)],
        [_info("y", F32, SHAPE)],
        opset=18,
    )
    x = np.random.default_rng(0).standard_normal(SHAPE).astype(np.float32)
    # No CPU fallback, so every node is on the GPU.
    (actual,) = _session(model_runner, model).run(None, {"x": x})
    np.testing.assert_allclose(actual, x + x, rtol=2**-7)


def test_no_partial_claim(model_runner):
    """The If reads a BFLOAT16 value, and its bodies hold an op without a GPU
    kernel. The provider takes a graph whole or not at all, so it leaves the
    first Cast too, and no BFLOAT16 value crosses to another provider."""

    def body(name):
        nodes = [
            _node("Cast", ["b"], ["f"], to=F32),
            _node("ReverseSequence", ["f", "n"], [name], batch_axis=0, time_axis=1),
        ]
        return helper.make_graph(nodes, name, [], [_info(name, F32, SHAPE)])

    model = make_model_from_nodes(
        [
            _node("Cast", ["x"], ["b"], to=BF16),
            _node("If", ["p"], ["y"], then_branch=body("t"), else_branch=body("e")),
        ],
        [_info("x", F32, SHAPE), _info("p", TensorProto.BOOL, [])],
        [_info("y", F32, SHAPE)],
        initializers=[helper.make_tensor("n", TensorProto.INT64, [4], [6, 2, 1, 3])],
        opset=18,
    )
    x = np.random.default_rng(0).standard_normal(SHAPE).astype(np.float32)
    feeds = {"x": x, "p": np.array(True)}
    with pytest.raises(Exception, match=NO_PROVIDER):
        _session(model_runner, model)
    (actual,) = _session(model_runner, model, fallback=True).run(None, feeds)
    expected = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, feeds)
    np.testing.assert_array_equal(actual, expected[0])
