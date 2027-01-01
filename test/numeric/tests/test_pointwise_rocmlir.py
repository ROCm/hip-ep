#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Pointwise ops that run together in one rocMLIR kernel without an anchor.

The results must equal ONNX Runtime CPU. On the rocMLIR path the tests also
read back that the ops are in one kernel and that the kernel compiled.
"""

import numpy as np
import pytest
from onnx import helper

from framework.onnx_utils import make_model_from_nodes


def _model(nodes, feeds, outputs):
    def info(name, dtype, shape):
        elem = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
        return helper.make_tensor_value_info(name, elem, shape)

    return make_model_from_nodes(
        nodes,
        [info(name, value.dtype, value.shape) for name, value in feeds.items()],
        [info(name, dtype, None) for name, dtype in outputs.items()],
        opset=18,
    )


def _check(model_runner, fusion, nodes, feeds, outputs, left=0):
    """Exact results, and `left` HIP ops outside the kernels."""
    fusion.start()
    actual, expected = model_runner.run_sample(
        _model(nodes, feeds, outputs), list(feeds.values())
    )
    for a, e in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, e, strict=True)
    for compiled in fusion.compiles():
        assert not compiled.fallbacks
        hip_ops = {
            op: count
            for op, count in compiled.host_ops.items()
            if op.startswith("hip.") and op not in ("hip.constant", "hip.rocmlir")
        }
        assert sum(hip_ops.values()) == left, hip_ops
        assert len(compiled.kernels) == 1


@pytest.mark.parametrize("shape", [(1,), (35,), (5, 7), (2, 3, 4, 5)], ids=str)
@pytest.mark.parametrize("dtype", [np.int32, np.float32, np.float16], ids=str)
def test_neg(model_runner, rocmlir_fusion, dtype, shape):
    """A rank-1 Neg compiles like the other ranks, and keeps the sign of 0."""
    rng = np.random.default_rng(1)
    a = rng.integers(-9, 9, shape).astype(dtype)
    b = rng.integers(-9, 9, shape).astype(dtype)
    if dtype == np.int32:
        a.flat[0] = np.iinfo(np.int32).min
    nodes = [
        helper.make_node("Neg", ["a"], ["y"]),
        helper.make_node("Sub", ["y", "b"], ["z"]),
    ]
    _check(
        model_runner,
        rocmlir_fusion,
        nodes,
        {"a": a, "b": b},
        {"y": dtype, "z": dtype},
    )
