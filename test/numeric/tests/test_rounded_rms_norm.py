#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Check the two distinct f16 roundings of a widened, decomposed RMS norm."""

import numpy as np
import pytest
from onnx import TensorProto as T
from onnx import helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from framework.onnx_utils import make_model_from_nodes


def _sample(shape, eps):
    width = shape[-1]
    gain = np.resize(np.array([1.3, -1.5, 0.7, 2.1], np.float16), width)
    init = [numpy_helper.from_array(gain, "gain")]
    for name, val in [("two", 2), ("eps", eps), ("one", 1)]:
        init.append(numpy_helper.from_array(np.array(val, np.float32), name))
    node = helper.make_node
    nodes = [
        node("Cast", ["x"], ["a"], to=T.FLOAT),
        node("Pow", ["a", "two"], ["sq"]),
        node("ReduceMean", ["sq"], ["mean"], axes=[-1], keepdims=1),
        node("Add", ["mean", "eps"], ["var_eps"]),
        node("Sqrt", ["var_eps"], ["std"]),
        node("Div", ["one", "std"], ["inv"]),
        node("Cast", ["x"], ["b"], to=T.FLOAT),
        node("Mul", ["b", "inv"], ["norm"]),
        node("Cast", ["norm"], ["rounded"], to=T.FLOAT16),
        node("Mul", ["rounded", "gain"], ["y"]),
    ]
    dims = ["batch", *shape[1:]]
    model = make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", T.FLOAT16, dims)],
        [helper.make_tensor_value_info("y", T.FLOAT16, dims)],
        initializers=init,
    )
    x = np.random.default_rng(42).normal(size=shape).astype(np.float16)
    rows = x.reshape(-1, width)
    rows[0] = np.resize([1, 2, -1, -2], width)
    # Squaring these overflows / underflows in f16, but not in f32.
    rows[1] = np.resize([65504, -65504, 512, -512], width)
    rows[2] = np.resize([2**-14, -(2**-14), 2**-24, -(2**-24)], width)
    rows[3] = 0
    wide = x.astype(np.float32)
    mean = np.mean(wide * wide, axis=-1, keepdims=True)
    norm = wide * (np.float32(1) / np.sqrt(mean + np.float32(eps)))
    expected = norm.astype(np.float16) * gain
    late = (norm * gain.astype(np.float32)).astype(np.float16)
    # An approximate comparison alone cannot reject the single-rounding bug.
    # Select a deterministic witness row insensitive to the FP32 sum tree.
    assert np.any(late.reshape(-1, width)[0] != expected.reshape(-1, width)[0])
    return model, x, expected


@pytest.mark.parametrize("shape,eps", [((2, 3, 5, 64), 1e-6), ((2, 4, 65), 0.003)])
def test_rounded_rms_norm(model_runner, tmp_path, shape, eps, monkeypatch):
    model, x, expected = _sample(shape, eps)
    path = tmp_path / "rounded.onnx"
    path.write_bytes(model.SerializeToString())
    # The backend also sets session.disable_cpu_ep_fallback=1.
    monkeypatch.setenv("HIPDNN_EP_STRICT", "1")
    (actual,) = model_runner.backend.run(str(path), [x])
    assert actual.dtype == np.float16
    assert actual.shape == expected.shape
    h = shape[-1]
    # Exact on the witness, large, tiny and all-zero rows. Else the FP32
    # reduction tree / rsqrt may straddle a half rounding midpoint.
    np.testing.assert_array_equal(
        actual.reshape(-1, h)[:4], expected.reshape(-1, h)[:4]
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=6e-8)


def test_rounded_rms_norm_oracle():
    # Validate the independent oracle against the primitive ONNX semantics
    # without ORT's graph optimizations (or a GPU).
    model, x, expected = _sample((2, 3, 5, 64), 1e-6)
    (actual,) = ReferenceEvaluator(model).run(None, {"x": x})
    np.testing.assert_array_equal(actual, expected)
