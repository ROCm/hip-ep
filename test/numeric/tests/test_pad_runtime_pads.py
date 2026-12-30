#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A Pad whose amounts are a graph input and whose result has no rank at import.

Shape inference for an opset-13 Reshape needs a constant target, so the values
after a Reshape with a computed target arrive unranked. The compiler has to
give the Pad result its rank before lowering it, with the padded axes left to
run time, and size the result from the pads it reads.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_HEIGHT = 4
_WIDTH = 5
_CHANNELS = 3

# begin[0..3] then end[0..3] for the axes batch, height, width, channels.
_PADS = {
    "end_height_width": [0, 0, 0, 0, 0, 2, 3, 0],
    "begin_and_end": [0, 1, 2, 0, 0, 0, 1, 0],
    "every_axis": [1, 2, 0, 1, 0, 1, 2, 1],
    "none": [0, 0, 0, 0, 0, 0, 0, 0],
}


def _pad_after_computed_reshape_model(dtype):
    """``x[batch, rows * 5, 3]`` split into rows of 5, padded, then Sigmoid.

    Two entries of the Reshape target are quotients of ``Shape`` entries, so
    the target is not a constant and ORT cannot type the Reshape result.
    """
    tp = np_to_onnx_type(dtype)
    initializers = [
        numpy_helper.from_array(np.array([0], dtype=np.int64), "zero_vec"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "one_vec"),
        numpy_helper.from_array(np.array([_WIDTH], dtype=np.int64), "width_vec"),
        numpy_helper.from_array(np.array([_WIDTH, _CHANNELS], dtype=np.int64), "tail"),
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
        helper.make_node("Pad", ["grid", "pads"], ["padded"], mode="constant"),
        # Keeps the Pad result interior: a graph output has a declared shape.
        helper.make_node("Sigmoid", ["padded"], ["y"]),
    ]
    x = helper.make_tensor_value_info("x", tp, ["batch", "tokens", _CHANNELS])
    pads = helper.make_tensor_value_info("pads", TensorProto.INT64, [8])
    y = helper.make_tensor_value_info("y", tp, [None, None, None, None])
    # Opset 13: shape inference for this Reshape needs the target's values.
    return make_model_from_nodes(
        nodes, [x, pads], [y], initializers=initializers, opset=13
    )


class TestPadRuntimePads:
    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize("batch", [1, 3])
    @pytest.mark.parametrize("pads", list(_PADS.values()), ids=list(_PADS))
    def test_pad_after_computed_reshape(self, model_runner, dtype, batch, pads):
        model = _pad_after_computed_reshape_model(dtype)
        rng = np.random.default_rng(batch)
        x = rng.uniform(-1, 1, [batch, _HEIGHT * _WIDTH, _CHANNELS]).astype(dtype)
        actual, expected = model_runner.run_sample(
            model, [x, np.array(pads, dtype=np.int64)]
        )
        grid = [batch, _HEIGHT, _WIDTH, _CHANNELS]
        assert actual[0].shape == tuple(
            extent + pads[axis] + pads[axis + 4] for axis, extent in enumerate(grid)
        )
        tol = 1e-5 if dtype == np.float32 else 1e-2
        compare_outputs(actual, expected, atol=tol, rtol=tol)


# Height and width, padded by begin (1, 0) and end (2, 3).
_AXES = [1, 2]
_AXES_PADS = np.array([1, 0, 2, 3], dtype=np.int64)
_AXES_DTYPES = pytest.mark.parametrize(
    "axes_dtype", [np.int32, np.int64], ids=["i32", "i64"]
)


def _constant_axes_model(axes_dtype):
    """``x[2, 20, 4]`` reshaped to ``[2, 4, 5, 4]``, padded, then Sigmoid.

    The Reshape target is sliced to a length that is a quotient of ``Shape``
    entries. ORT does not compute it while loading, so the Pad data has no
    rank there. ORT refuses constant int32 axes on data that has one.
    """
    initializers = [
        numpy_helper.from_array(np.array([0], dtype=np.int64), "zero_vec"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "one_vec"),
        numpy_helper.from_array(np.array([5], dtype=np.int64), "width_vec"),
        numpy_helper.from_array(np.array([5, 4], dtype=np.int64), "tail"),
        numpy_helper.from_array(np.array(_AXES, dtype=axes_dtype), "axes"),
    ]
    nodes = [
        helper.make_node("Shape", ["x"], ["shape"]),
        helper.make_node("Gather", ["shape", "zero_vec"], ["batch_vec"], axis=0),
        helper.make_node("Gather", ["shape", "one_vec"], ["tokens"], axis=0),
        helper.make_node("Div", ["tokens", "width_vec"], ["rows_vec"]),
        helper.make_node("Concat", ["batch_vec", "rows_vec", "tail"], ["full"], axis=0),
        helper.make_node("Slice", ["full", "zero_vec", "rows_vec"], ["target"]),
        helper.make_node("Reshape", ["x", "target"], ["grid"]),
        helper.make_node("Pad", ["grid", "pads", "", "axes"], ["padded"]),
        helper.make_node("Sigmoid", ["padded"], ["y"]),
    ]
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 20, 4])
    pads = helper.make_tensor_value_info("pads", TensorProto.INT64, [4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [None] * 4)
    return make_model_from_nodes(
        nodes, [x, pads], [y], initializers=initializers, opset=18
    )


class TestPadAxesDtype:
    """ONNX allows int32 and int64 ``axes``; the runtime reads int64."""

    @_AXES_DTYPES
    def test_runtime_axes(self, model_runner, axes_dtype):
        shape, padded = [2, 4, 5, 3], [2, 7, 8, 3]
        inputs = [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, shape),
            helper.make_tensor_value_info("pads", TensorProto.INT64, [4]),
            helper.make_tensor_value_info("axes", np_to_onnx_type(axes_dtype), [2]),
        ]
        model = make_model_from_nodes(
            [helper.make_node("Pad", ["x", "pads", "", "axes"], ["y"])],
            inputs,
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, padded)],
            opset=18,
        )
        x = np.random.default_rng(0).uniform(-1, 1, shape).astype(np.float32)
        actual, expected = model_runner.run_sample(
            model, [x, _AXES_PADS, np.array(_AXES, dtype=axes_dtype)]
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    @_AXES_DTYPES
    def test_constant_axes(self, model_runner, axes_dtype):
        import onnxruntime as ort

        backend = model_runner.backend
        if not hasattr(backend, "_ep_device"):
            pytest.skip("needs an ORT session without graph optimizations")
        # Constant folding would give the data a rank, see the model.
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        options.add_provider_for_devices(
            [backend._ep_device], dict(backend._provider_options)
        )
        model = _constant_axes_model(axes_dtype)
        session = ort.InferenceSession(model.SerializeToString(), sess_options=options)
        x = np.random.default_rng(0).uniform(-1, 1, [2, 20, 4]).astype(np.float32)
        actual = session.run(None, {"x": x, "pads": _AXES_PADS})
        padded = np.pad(x.reshape(2, 4, 5, 4), [(0, 0), (1, 2), (0, 3), (0, 0)])
        expected = 1 / (1 + np.exp(-padded))
        compare_outputs(actual, [expected], atol=1e-5, rtol=1e-5)
