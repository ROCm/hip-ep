#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""f16 graphs that widen to f32 only around a Resize.

The hip.cast canonicalizer folds Cast(f16->f32) -> Resize(nearest) ->
Cast(f32->f16) to an f16 Resize (nearest only copies elements, so the result
is exact), and folds Cast(f16->f32) -> Resize(linear) -> Cast(f32->f16) to an
f16 linear Resize (the runtime linear kernel blends in f32 and rounds once to
f16, matching the widen/resize/narrow chain).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

_RNG = np.random.default_rng(31)
_C, _H, _W = 8, 12, 14


def _f16_info(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT16, shape)


def _resize_round_trip(src, dst):
    return [
        helper.make_node("Cast", [src], [dst + "_w"], to=TensorProto.FLOAT),
        helper.make_node(
            "Resize",
            [dst + "_w", "", "scales"],
            [dst + "_r"],
            mode="nearest",
            coordinate_transformation_mode="asymmetric",
            nearest_mode="floor",
        ),
        helper.make_node("Cast", [dst + "_r"], [dst], to=TensorProto.FLOAT16),
    ]


_SCALES = numpy_helper.from_array(
    np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), "scales"
)


def _resize_add():
    """Cast -> Resize(nearest, 2x) -> Cast -> Add, all f16 outside the casts."""
    nodes = _resize_round_trip("x", "u") + [
        helper.make_node("Add", ["u", "bias"], ["y"]),
    ]
    bias = numpy_helper.from_array(
        _RNG.uniform(-1.0, 1.0, size=(1, _C, 1, 1)).astype(np.float16), "bias"
    )
    return make_model_from_nodes(
        nodes,
        [_f16_info("x", [1, _C, _H, _W])],
        [_f16_info("y", [1, _C, 2 * _H, 2 * _W])],
        initializers=[_SCALES, bias],
        opset=13,
    )


def _conv_resize_conv():
    """f16 Conv -> the round trip -> f16 Conv. On the rocMLIR path the fold
    runs before the convs' kernels could absorb either cast."""
    nodes = [
        helper.make_node(
            "Conv", ["x", "w1"], ["c1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
        ),
        *_resize_round_trip("c1", "u"),
        helper.make_node(
            "Conv", ["u", "w2"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
        ),
    ]
    weights = [
        numpy_helper.from_array(
            _RNG.uniform(-0.2, 0.2, size=(_C, _C, 3, 3)).astype(np.float16), name
        )
        for name in ("w1", "w2")
    ]
    return make_model_from_nodes(
        nodes,
        [_f16_info("x", [1, _C, _H, _W])],
        [_f16_info("y", [1, _C, 2 * _H, 2 * _W])],
        initializers=[_SCALES, *weights],
        opset=13,
    )


def _input():
    return _RNG.uniform(-2.0, 2.0, size=(1, _C, _H, _W)).astype(np.float16)


class TestCastRoundTrip:
    def test_resize_add(self, model_runner):
        actual, expected = model_runner.run_sample(_resize_add(), [_input()])
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_conv_resize_conv(self, model_runner):
        actual, expected = model_runner.run_sample(_conv_resize_conv(), [_input()])
        # The resize is exact; the f16 convs may round differently from the
        # CPU reference.
        compare_outputs(actual, expected, atol=2e-2, rtol=2e-2)


def _linear_resize_round_trip(
    in_shape: list[int], out_shape: list[int], keep_casts: bool
):
    """Cast(f16->f32) -> Resize(linear) -> Cast(f32->f16).

    When keep_casts is True, the f32 resize output is also exposed as a graph
    output so the resize result has two uses and the cast round-trip fold does
    not fire.
    """
    sizes = numpy_helper.from_array(np.array(out_shape, dtype=np.int64), "sizes")
    nodes = [
        helper.make_node("Cast", ["x"], ["x_f32"], to=TensorProto.FLOAT),
        helper.make_node(
            "Resize",
            ["x_f32", "", "", "sizes"],
            ["r_f32"],
            mode="linear",
            coordinate_transformation_mode="half_pixel",
        ),
        helper.make_node("Cast", ["r_f32"], ["y"], to=TensorProto.FLOAT16),
    ]
    outputs = [_f16_info("y", out_shape)]
    if keep_casts:
        outputs.append(
            helper.make_tensor_value_info("r_f32", TensorProto.FLOAT, out_shape)
        )
    return make_model_from_nodes(
        nodes,
        [_f16_info("x", in_shape)],
        outputs,
        initializers=[sizes],
        opset=13,
    )


def _rounding_boundary_input(shape: list[int]) -> np.ndarray:
    """f16 tensor mixing random values with tie-to-even rounding boundaries."""
    rng = np.random.default_rng(41)
    arr = rng.uniform(-2.0, 2.0, size=shape).astype(np.float16)
    flat = arr.ravel()
    # Adjacent f16 values around 1.0 (ulp = 2^-10) and 2.0 (ulp = 2^-9) so
    # linear blends hit half-ulp tie-to-even boundaries.
    boundary = np.array(
        [
            1.0,
            np.nextafter(np.float16(1.0), np.float16(2.0)),
            2.0,
            np.nextafter(np.float16(2.0), np.float16(4.0)),
            -1.0,
            np.nextafter(np.float16(-1.0), np.float16(-2.0)),
            0.5,
            np.nextafter(np.float16(0.5), np.float16(1.0)),
            np.float16(2.0**-14),
            np.float16(-(2.0**-14)),
        ],
        dtype=np.float16,
    )
    count = min(flat.size, boundary.size * 8)
    flat[:count] = np.resize(boundary, count)
    return arr


def _read_dumped_ir(dump_dir: Path) -> str:
    dumps = sorted(dump_dir.glob("*.mlir"))
    if not dumps:
        pytest.fail("HIPDNN_EP_IR_DUMP_PATH produced no IR")
    return "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in dumps)


@pytest.mark.parametrize(
    "in_shape,out_shape",
    [
        # Fractional upsampling on both spatial axes (resized width).
        ([1, 4, 5, 7], [1, 4, 8, 11]),
        # Downsampling on both spatial axes (resized width).
        ([1, 4, 12, 16], [1, 4, 5, 7]),
        # Height resized, width unchanged (unchanged-width path).
        ([1, 4, 5, 16], [1, 4, 9, 16]),
    ],
    ids=["fractional_upsample", "downsample", "unchanged_width"],
)
def test_linear_resize_cast_roundtrip_gpu_equivalence(
    model_runner, monkeypatch, in_shape, out_shape
):
    """Folded f16 linear resize matches the unfused f16->f32->f16 GPU baseline."""
    x = _rounding_boundary_input(in_shape)

    with tempfile.TemporaryDirectory(prefix="cast-rt-folded-") as folded_dir:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(folded_dir) / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        folded_actual, cpu_expected = model_runner.run_sample(
            _linear_resize_round_trip(in_shape, out_shape, keep_casts=False), [x]
        )
        folded_ir = _read_dumped_ir(Path(folded_dir))

    with tempfile.TemporaryDirectory(prefix="cast-rt-base-") as base_dir:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(base_dir) / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        base_actual, _ = model_runner.run_sample(
            _linear_resize_round_trip(in_shape, out_shape, keep_casts=True), [x]
        )
        base_ir = _read_dumped_ir(Path(base_dir))

    assert "wrap_resize" in folded_ir
    assert "wrap_cast" not in folded_ir
    assert "wrap_resize" in base_ir
    assert "wrap_cast" in base_ir

    compare_outputs([folded_actual[0]], [base_actual[0]], atol=0, rtol=0)
    compare_outputs(folded_actual, cpu_expected, atol=1e-3, rtol=1e-3)
