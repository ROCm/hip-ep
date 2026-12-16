#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Pow with a constant scalar exponent.

The ONNX front end decomposes integer exponents up to 16 in magnitude, 0.5,
-0.5 and -1 into Mul / Sqrt / Reciprocal. Other finite scalar exponents lower
to hip.pow; hip-normalize turns 0 into a fill of ones and the rest run the
hip.pow kernel.
"""

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type


def _make_pow_model(dtype, shape, exponent: float):
    tp = np_to_onnx_type(dtype)
    x = helper.make_tensor_value_info("X", tp, shape)
    y = helper.make_tensor_value_info("Y", tp, shape)
    exp = numpy_helper.from_array(np.array(exponent, dtype=dtype), name="exponent")
    node = helper.make_node("Pow", ["X", "exponent"], ["Y"])
    return make_model_from_nodes([node], [x], [y], initializers=[exp])


def _assert_close_nan_aware(actual, expected, atol):
    """Compare with matching NaN, inf and inf-sign positions, then the finite
    entries with the usual tolerance."""
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    np.testing.assert_array_equal(np.isnan(a), np.isnan(e))
    np.testing.assert_array_equal(np.isinf(a), np.isinf(e))
    inf = np.isinf(e)
    np.testing.assert_array_equal(np.sign(a[inf]), np.sign(e[inf]))
    finite = np.isfinite(e)
    if finite.any():
        compare_outputs([a[finite]], [e[finite]], atol=atol, rtol=1e-3)


class TestPow:
    @pytest.mark.parametrize(
        "dtype,exponent,atol",
        [
            (np.float32, 2.0, 1e-5),
            (np.float32, 2.2, 1e-5),
            (np.float32, 0.45454547, 1e-5),
            (np.float16, 2.2, 1e-2),
            (np.float16, 0.45454547, 1e-2),
        ],
    )
    def test_scalar_exponent(self, model_runner, dtype, exponent, atol):
        shape = [2, 16]
        model = _make_pow_model(dtype, shape, exponent)
        rng = np.random.default_rng(42)
        x = rng.uniform(0.1, 2.0, shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=atol, rtol=1e-3)

    @pytest.mark.parametrize(
        "dtype,exponent,atol",
        [
            (np.float32, e, 1e-5)
            for e in (-1, -2, -3, -0.5, 0.5, 3, -17, 17, 2.5, 0, 5, 16, -16)
        ]
        + [(np.float16, -2.0, 1e-2), (np.float16, 0.5, 1e-2)],
    )
    def test_signed_base(self, model_runner, dtype, exponent, atol):
        shape = [2, 5]
        model = _make_pow_model(dtype, shape, float(exponent))
        x = np.array(
            [[-2, -1, 0, 1, 2], [-1.5, -0.5, 0.25, 0.5, 1.5]], dtype=dtype
        )
        actual, expected = model_runner.run_sample(model, [x])
        for a, e in zip(actual, expected):
            _assert_close_nan_aware(a, e, atol)

    @pytest.mark.parametrize("exponent", [2, 3])
    def test_integer_base(self, model_runner, exponent):
        """x**2 and x**3 multiply in int32."""
        shape = [2, 5]
        model = _make_pow_model(np.int32, shape, exponent)
        x = np.array([[-3, -2, -1, 0, 1], [2, 3, 4, 5, 6]], dtype=np.int32)
        actual, expected = model_runner.run_sample(model, [x])
        for a, e in zip(actual, expected):
            np.testing.assert_array_equal(a, e)
