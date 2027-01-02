#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Numeric checks for onnx.ConstantOfShape against the ORT CPU reference."""

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type
from framework.ort_ep_backend import OrtEpBackend

_FLT_MIN = float(np.finfo(np.float32).min)


def _fill_node(value, dtype):
    return helper.make_node(
        "ConstantOfShape",
        ["shape"],
        ["fill"],
        value=numpy_helper.from_array(np.array([value], dtype=dtype)),
    )


class TestConstantOfShape:
    @pytest.mark.parametrize("value", [2.5, _FLT_MIN])
    def test_dynamic_shape_add(self, model_runner, value):
        """A runtime-shaped fill consumed by a non-Where op.

        The shape is a graph input, so the result has dynamic dims and the
        full-size buffer must be filled on the device.
        """
        shape = helper.make_tensor_value_info("shape", TensorProto.INT64, [2])
        x = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["M", "N"])
        y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["M", "N"])
        add = helper.make_node("Add", ["fill", "X"], ["Y"])
        model = make_model_from_nodes(
            [_fill_node(value, np.float32), add], [shape, x], [y]
        )
        data = np.arange(12, dtype=np.float32).reshape(3, 4)
        actual, expected = model_runner.run_sample(
            model, [np.array([3, 4], dtype=np.int64), data]
        )
        compare_outputs(actual, expected)

    @pytest.mark.parametrize(
        "dtype,value",
        [
            (np.bool_, True),
            (np.int8, -7),
            (np.int16, -300),
            (np.uint16, 60000),
            (np.float16, float(np.finfo(np.float16).min)),
        ],
    )
    def test_dynamic_shape_element_types(self, model_runner, dtype, value):
        """A runtime-shaped fill of each element width is broadcast on the
        device: the expand kernel copies elements by width, so no element
        type falls back to host loops."""
        shape = helper.make_tensor_value_info("shape", TensorProto.INT64, [2])
        y = helper.make_tensor_value_info("fill", np_to_onnx_type(dtype), ["M", "N"])
        model = make_model_from_nodes([_fill_node(value, dtype)], [shape], [y])
        actual, expected = model_runner.run_sample(
            model, [np.array([3, 5], dtype=np.int64)]
        )
        compare_outputs(actual, expected, atol=0)
        assert actual[0].shape == (3, 5)

    def test_causal_mask_with_shape_consumer(self, model_runner):
        """Whisper decoder causal mask: Where(mask, 0, fill) where the fill is
        also read by Shape, so the rank-0 Where shortcut does not apply."""
        x = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["S", "S"])
        y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["S", "S"])
        zero = numpy_helper.from_array(np.array(0.0, dtype=np.float32), "zero")
        limit = numpy_helper.from_array(np.array(7.0, dtype=np.float32), "limit")
        nodes = [
            helper.make_node("Shape", ["X"], ["shape"]),
            _fill_node(_FLT_MIN, np.float32),
            helper.make_node("Shape", ["fill"], ["fill_shape"]),
            helper.make_node("Less", ["X", "limit"], ["mask"]),
            helper.make_node("Where", ["mask", "zero", "fill"], ["masked"]),
            helper.make_node("Reshape", ["masked", "fill_shape"], ["Y"]),
        ]
        model = make_model_from_nodes(nodes, [x], [y], initializers=[zero, limit])
        data = np.arange(16, dtype=np.float32).reshape(4, 4)
        actual, expected = model_runner.run_sample(model, [data])
        compare_outputs(actual, expected)


class TestConstantOfShapeStatic:
    """A static fill read by a kernel.

    ONNX Runtime folds a constant-shaped fill itself by default, so these tests
    turn its graph optimizations off. Up to 16 elements are host scalars; more
    are a device constant.
    """

    @staticmethod
    def _run(model_runner, tmp_path, model, inputs, expected):
        if not isinstance(model_runner.backend, OrtEpBackend):
            pytest.skip("needs the EP backend: --backend ort_ep")
        path = tmp_path / "model.onnx"
        onnx.save(model, str(path))
        actual = model_runner.backend.run(str(path), inputs, optimize=False)
        compare_outputs(actual, [expected], atol=0)
        return actual[0]

    @pytest.mark.parametrize("dtype", [np.float32, np.float16, np.int32, np.int64])
    @pytest.mark.parametrize("shape", [(4, 4), (17,), (4, 8), (64, 300)])
    def test_add(self, model_runner, tmp_path, shape, dtype):
        elem = np_to_onnx_type(dtype)
        x = helper.make_tensor_value_info("X", elem, shape)
        y = helper.make_tensor_value_info("Y", elem, shape)
        dims = numpy_helper.from_array(np.array(shape, dtype=np.int64), "shape")
        add = helper.make_node("Add", ["X", "fill"], ["Y"])
        model = make_model_from_nodes(
            [_fill_node(3, dtype), add], [x], [y], initializers=[dims]
        )
        data = np.arange(np.prod(shape)).reshape(shape).astype(dtype)
        self._run(model_runner, tmp_path, model, [data], data + dtype(3))

    @pytest.mark.parametrize("value", [True, False])
    @pytest.mark.parametrize("size", [17, 40])
    @pytest.mark.parametrize("reader", ["Cast", "Not", "Xor"])
    def test_bool(self, model_runner, tmp_path, reader, size, value):
        """A true element must be the byte 1: Cast and the logical ops read the
        value of the byte. The result is compared as bytes."""
        fill = np.full(size, value)
        dims = numpy_helper.from_array(np.array([size], dtype=np.int64), "shape")
        if reader == "Cast":
            data = np.arange(size, dtype=np.int32)
            nodes = [
                helper.make_node("Cast", ["fill"], ["cast"], to=TensorProto.INT32),
                helper.make_node("Add", ["X", "cast"], ["Y"]),
            ]
            expected = data + fill
        else:
            data = np.arange(size) % 2 == 0
            nodes = [helper.make_node("Xor", ["X", "fill"], ["Y"])]
            expected = data ^ fill
            if reader == "Not":
                nodes = [
                    helper.make_node("Not", ["fill"], ["not"]),
                    helper.make_node("Or", ["X", "not"], ["Y"]),
                ]
                expected = data | ~fill
        elem = np_to_onnx_type(data.dtype.type)
        x = helper.make_tensor_value_info("X", elem, [size])
        y = helper.make_tensor_value_info("Y", elem, [size])
        model = make_model_from_nodes(
            [_fill_node(value, np.bool_), *nodes], [x], [y], initializers=[dims]
        )
        actual = self._run(model_runner, tmp_path, model, [data], expected)
        assert actual.tobytes() == expected.tobytes()

    def test_shape_input_with_static_result(self, model_runner, tmp_path):
        """The shape is a graph input, but the model declares the result shape."""
        shape = helper.make_tensor_value_info("shape", TensorProto.INT64, [2])
        x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [4, 8])
        y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [4, 8])
        add = helper.make_node("Add", ["X", "fill"], ["Y"])
        model = make_model_from_nodes(
            [_fill_node(2.5, np.float32), add], [shape, x], [y]
        )
        model.graph.value_info.append(
            helper.make_tensor_value_info("fill", TensorProto.FLOAT, [4, 8])
        )
        data = np.arange(32, dtype=np.float32).reshape(4, 8)
        dims = np.array([4, 8], dtype=np.int64)
        self._run(model_runner, tmp_path, model, [dims, data], data + 2.5)

    def test_trilu(self, model_runner, tmp_path):
        x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [8, 8])
        y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [8, 8])
        dims = numpy_helper.from_array(np.array([8, 8], dtype=np.int64), "shape")
        nodes = [
            _fill_node(1, np.float32),
            helper.make_node("Trilu", ["fill"], ["mask"], upper=0),
            helper.make_node("Add", ["X", "mask"], ["Y"]),
        ]
        model = make_model_from_nodes(nodes, [x], [y], initializers=[dims])
        data = np.arange(64, dtype=np.float32).reshape(8, 8)
        expected = data + np.tril(np.ones((8, 8), dtype=np.float32))
        self._run(model_runner, tmp_path, model, [data], expected)

    @pytest.mark.parametrize("flag", [True, False])
    def test_in_if_body(self, model_runner, tmp_path, flag):
        def branch(op):
            out = helper.make_tensor_value_info(op, TensorProto.FLOAT, [4, 8])
            fill = helper.make_node(
                "ConstantOfShape",
                ["shape"],
                [f"{op}_fill"],
                value=numpy_helper.from_array(np.array([2.0], dtype=np.float32)),
            )
            node = helper.make_node(op, ["X", f"{op}_fill"], [op])
            return helper.make_graph([fill, node], op, [], [out])

        cond = helper.make_tensor_value_info("cond", TensorProto.BOOL, [])
        x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [4, 8])
        y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [4, 8])
        dims = numpy_helper.from_array(np.array([4, 8], dtype=np.int64), "shape")
        node = helper.make_node(
            "If", ["cond"], ["Y"], then_branch=branch("Add"), else_branch=branch("Mul")
        )
        model = make_model_from_nodes([node], [cond, x], [y], initializers=[dims])
        data = np.arange(32, dtype=np.float32).reshape(4, 8)
        expected = data + 2 if flag else data * 2
        self._run(model_runner, tmp_path, model, [np.array(flag), data], expected)
