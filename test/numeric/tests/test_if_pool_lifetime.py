#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""GPU counterpart of test/lit/Pipeline/if-pool-lifetime.mlir."""

import numpy as np
from onnx import TensorProto, helper

from framework.onnx_utils import make_model_from_nodes


def _vector(name):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, [64])


def _arm(name, unary, binary):
    return helper.make_graph(
        [
            helper.make_node(unary, ["a"], ["tmp"]),
            helper.make_node(binary, ["tmp", "a"], ["result"]),
        ],
        name,
        [],
        [_vector("result")],
    )


def test_if_preserves_live_capture(model_runner, tmp_path):
    # The temporary must not overwrite a, which both the arm and the
    # final Add need. Reuse the session across alternating arm selections.
    model = make_model_from_nodes(
        [
            helper.make_node("Relu", ["x"], ["a"]),
            helper.make_node(
                "If",
                ["cond"],
                ["branch"],
                then_branch=_arm("then_body", "Neg", "Add"),
                else_branch=_arm("else_body", "Abs", "Mul"),
            ),
            helper.make_node("Add", ["branch", "a"], ["output"]),
        ],
        [helper.make_tensor_value_info("cond", TensorProto.BOOL, []), _vector("x")],
        [_vector("output")],
    )
    path = tmp_path / "if_pool.onnx"
    path.write_bytes(model.SerializeToString())
    session = model_runner.backend.create_session(str(path))
    options = session.get_session_options()
    assert options.get_session_config_entry("session.disable_cpu_ep_fallback") == "1"
    for i, take_then in enumerate((True, False, True, False)):
        x = np.arange(64, dtype=np.float32) - (32 + i)
        a = np.maximum(x, 0)
        expected = a if take_then else a * a + a
        (actual,) = session.run(None, {"cond": np.array(take_then), "x": x})
        np.testing.assert_array_equal(actual, expected)
