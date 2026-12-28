#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Pow with a constant scalar exponent.

Integer exponents and 0.5 / -1 stay on the Mul / Sqrt / Reciprocal
decomposition. Other finite scalar exponents use hip.pow.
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


def _make_scalar_base_pow_model(dtype, shape, base: float):
    tp = np_to_onnx_type(dtype)
    x = helper.make_tensor_value_info("X", tp, shape)
    y = helper.make_tensor_value_info("Y", tp, shape)
    b = numpy_helper.from_array(np.array(base, dtype=dtype), name="base")
    node = helper.make_node("Pow", ["base", "X"], ["Y"])
    return make_model_from_nodes([node], [x], [y], initializers=[b])


class TestPowScalarBase:
    """b ** x[i]: a constant scalar base and a tensor exponent."""

    @pytest.mark.parametrize(
        "dtype,base,rtol",
        [
            (np.float32, 10000.0, 1e-5),
            (np.float32, 2.0, 1e-5),
            (np.float32, 0.1, 1e-5),
            (np.float16, 10.0, 1e-2),
            (np.float64, 10000.0, 1e-12),
            # Rounds to 1.0 in FP32, so a base narrowed on the way fails.
            (np.float64, 1.00000001, 1e-12),
        ],
    )
    def test_scalar_base(self, model_runner, dtype, base, rtol):
        # More elements than one 256-thread block of the kernel.
        shape = [3, 100]
        model = _make_scalar_base_pow_model(dtype, shape, base)
        rng = np.random.default_rng(42)
        # Sinusoidal-encoding style exponents: 2i / d in [0, 1).
        x = rng.uniform(0.0, 1.0, shape).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0.0, rtol=rtol)

    def test_finite_result_near_fp32_overflow(self, model_runner):
        # At 38.531837, exp(x * ln 10) overflows FP32 while 10 ** x is still
        # finite (about 3.4028e38).
        model = _make_scalar_base_pow_model(np.float32, [5], 10.0)
        x = np.array([38.0, 38.5, 38.53, 38.531837, -37.0], dtype=np.float32)
        actual, expected = model_runner.run_sample(model, [x])
        assert np.all(np.isfinite(expected[0]))
        # Compare directly: compare_outputs adds a cosine check that is not meant
        # for values at the FP32 limit.
        np.testing.assert_allclose(actual[0], expected[0], rtol=1e-5, atol=0.0)

    def test_special_values(self, model_runner):
        # C pow: pow(1, NaN) = 1, pow(0, -1) = inf, pow(-2, 0.5) = NaN.
        x = np.array([np.nan, -1.0, 0.5, np.inf, -np.inf, 0.0], dtype=np.float32)
        for base in (1.0, 0.0, -2.0):
            model = _make_scalar_base_pow_model(np.float32, [6], base)
            # Each base is a different model; give it its own reference cache.
            actual, expected = model_runner.run_sample(
                model, [x], name=f"pow_scalar_base_special_{base}"
            )
            # compare_outputs does not handle inf and NaN.
            np.testing.assert_allclose(
                actual[0], expected[0], rtol=1e-5, atol=0.0, equal_nan=True
            )
