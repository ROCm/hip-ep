#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Small CPU checks for the model recipe; no checkpoints are required."""

import unittest

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from build_variant import rewrite_padding
from requantize import BLOCK, quantize_dense, quantize_expert


class RecipeTests(unittest.TestCase):
    def test_expert_packing(self):
        x = np.zeros((2, BLOCK), np.float32)
        x[0, :3] = [-8, 7, -1]
        packed, scale = quantize_expert(x)
        np.testing.assert_array_equal(scale, [[1], [0]])
        np.testing.assert_array_equal(packed[0, :2], [0xF0, 0x87])
        np.testing.assert_array_equal(packed[1], np.full(BLOCK // 2, 0x88))

    def test_dense_shape(self):
        x = np.ones((3, 2 * BLOCK), np.float32)
        packed, scale = quantize_dense(x)
        self.assertEqual(packed.shape, (3, 2, BLOCK // 2))
        self.assertEqual(packed.dtype, np.uint8)
        self.assertEqual(scale.shape, (3, 2))
        self.assertEqual(scale.dtype, np.float16)

    def test_engram_padding_rewrite(self):
        names = ["mask", "past", "seq"]
        inputs = [
            helper.make_tensor_value_info(
                name, TensorProto.INT64, ["batch", "length"] if name == "mask" else [1]
            )
            for name in names
        ]
        output = helper.make_tensor_value_info(
            "result", TensorProto.INT64, ["batch", "seq"]
        )
        graph = helper.make_graph(
            [
                helper.make_node("Add", ["past", "seq"], ["end"]),
                helper.make_node(
                    "Slice",
                    ["mask", "past", "end", "axis"],
                    ["result"],
                    name="EngramGate/padding/Slice",
                ),
            ],
            "padding",
            inputs,
            [output],
            [numpy_helper.from_array(np.array([1], np.int64), "axis")],
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
        )
        before = ort.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        rewrite_padding(model.graph)
        onnx.checker.check_model(model)
        after = ort.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        for batch, capacity, start, length in [
            (1, 16, 0, 5),
            (2, 16, 4, 3),
            (2, 8, 7, 1),
        ]:
            inputs = {
                "mask": np.arange(batch * capacity, dtype=np.int64).reshape(
                    batch, capacity
                ),
                "past": np.array([start], dtype=np.int64),
                "seq": np.array([length], dtype=np.int64),
            }
            np.testing.assert_array_equal(
                before.run(None, inputs)[0], after.run(None, inputs)[0]
            )


if __name__ == "__main__":
    unittest.main()
