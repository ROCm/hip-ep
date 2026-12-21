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


def _linear_resize_model(
    in_shape: list[int],
    out_shape: list[int],
    *,
    coord_mode: str,
    scales: list[float] | None,
    keep_casts: bool,
    conv: bool,
):
    """Cast(f16->f32) -> Resize(linear) -> Cast(f32->f16), optionally into a Conv.

    sizes gives the output shape; scales (per-axis floats) feeds a fractional
    scales input instead. keep_casts also exposes the f32 resize output, so the
    resize has two readers and the cast round trip does not fold: that model is
    the unfused baseline.
    """
    nodes = [helper.make_node("Cast", ["x"], ["x_f32"], to=TensorProto.FLOAT)]
    initializers = []
    if scales is None:
        initializers.append(
            numpy_helper.from_array(np.array(out_shape, dtype=np.int64), "sizes")
        )
        resize_inputs = ["x_f32", "", "", "sizes"]
    else:
        initializers.append(
            numpy_helper.from_array(np.array(scales, dtype=np.float32), "scales")
        )
        resize_inputs = ["x_f32", "", "scales"]
    nodes.append(
        helper.make_node(
            "Resize",
            resize_inputs,
            ["r_f32"],
            mode="linear",
            coordinate_transformation_mode=coord_mode,
        )
    )
    nodes.append(helper.make_node("Cast", ["r_f32"], ["y"], to=TensorProto.FLOAT16))

    outputs = []
    if conv:
        # Fixed seed: the folded and baseline models must share their weights.
        weights_rng = np.random.default_rng(53)
        channels = in_shape[1]
        w = weights_rng.uniform(-0.2, 0.2, size=(8, channels, 3, 3)).astype(np.float16)
        b = weights_rng.uniform(-0.2, 0.2, size=(8,)).astype(np.float16)
        initializers += [
            numpy_helper.from_array(w, "W"),
            numpy_helper.from_array(b, "B"),
        ]
        nodes.append(
            helper.make_node(
                "Conv",
                ["y", "W", "B"],
                ["z"],
                kernel_shape=[3, 3],
                pads=[1, 1, 1, 1],
            )
        )
        outputs.append(_f16_info("z", [in_shape[0], 8, out_shape[2], out_shape[3]]))
    else:
        outputs.append(_f16_info("y", out_shape))
    if keep_casts:
        outputs.append(
            helper.make_tensor_value_info("r_f32", TensorProto.FLOAT, out_shape)
        )
    return make_model_from_nodes(
        nodes,
        [_f16_info("x", in_shape)],
        outputs,
        initializers=initializers,
        opset=13,
    )


def _rounding_boundary_input(shape: list[int]) -> np.ndarray:
    """f16 tensor mixing random values with tie-to-even rounding boundaries."""
    rng = np.random.default_rng(41)
    arr = rng.uniform(-2.0, 2.0, size=shape).astype(np.float16)
    flat = arr.ravel()
    # Adjacent f16 values around 1.0 (ulp = 2^-10) and 2.0 (ulp = 2^-9), so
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


def _run_folded_and_baseline(
    model_runner,
    monkeypatch,
    tag: str,
    in_shape,
    out_shape,
    *,
    coord_mode: str,
    scales,
    conv: bool,
):
    x = _rounding_boundary_input(in_shape)
    with tempfile.TemporaryDirectory(prefix=f"cast-rt-{tag}-folded-") as folded_dir:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(folded_dir) / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        folded_actual, cpu_expected = model_runner.run_sample(
            _linear_resize_model(
                in_shape,
                out_shape,
                coord_mode=coord_mode,
                scales=scales,
                keep_casts=False,
                conv=conv,
            ),
            [x],
        )
        folded_ir = _read_dumped_ir(Path(folded_dir))

    with tempfile.TemporaryDirectory(prefix=f"cast-rt-{tag}-base-") as base_dir:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(base_dir) / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        base_actual, _ = model_runner.run_sample(
            _linear_resize_model(
                in_shape,
                out_shape,
                coord_mode=coord_mode,
                scales=scales,
                keep_casts=True,
                conv=conv,
            ),
            [x],
        )
        base_ir = _read_dumped_ir(Path(base_dir))
    return folded_actual, cpu_expected, folded_ir, base_actual, base_ir


@pytest.mark.parametrize(
    "in_shape,out_shape,coord_mode,scales",
    [
        # Fractional upsampling on both spatial axes (resized width).
        ([1, 4, 5, 7], [1, 4, 8, 11], "half_pixel", None),
        # Downsampling on both spatial axes (resized width).
        ([1, 4, 12, 16], [1, 4, 5, 7], "half_pixel", None),
        # Height resized, width unchanged (unchanged-width path).
        ([1, 4, 5, 16], [1, 4, 9, 16], "half_pixel", None),
        # The other coordinate transforms the linear kernel implements.
        ([1, 4, 5, 7], [1, 4, 8, 11], "align_corners", None),
        ([1, 4, 5, 7], [1, 4, 8, 11], "asymmetric", None),
        ([1, 4, 5, 7], [1, 4, 8, 11], "pytorch_half_pixel", None),
        # A non-integer scales input (the scaled runtime path), 1.5x on H and W.
        ([1, 4, 5, 7], [1, 4, 7, 10], "half_pixel", [1.0, 1.0, 1.5, 1.5]),
    ],
    ids=[
        "fractional_upsample",
        "downsample",
        "unchanged_width",
        "align_corners",
        "asymmetric",
        "pytorch_half_pixel",
        "scales_input_1p5",
    ],
)
def test_linear_resize_cast_roundtrip_gpu_equivalence(
    model_runner, monkeypatch, in_shape, out_shape, coord_mode, scales
):
    """Folded f16 linear resize matches the unfused f16->f32->f16 GPU baseline."""
    folded, cpu_expected, folded_ir, base, base_ir = _run_folded_and_baseline(
        model_runner,
        monkeypatch,
        "linear",
        in_shape,
        out_shape,
        coord_mode=coord_mode,
        scales=scales,
        conv=False,
    )
    assert "wrap_resize" in folded_ir
    assert "wrap_cast" not in folded_ir
    assert "wrap_resize" in base_ir
    assert "wrap_cast" in base_ir

    compare_outputs([folded[0]], [base[0]], atol=0, rtol=0)
    compare_outputs(folded, cpu_expected, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("coord_mode", ["half_pixel", "align_corners"])
def test_linear_resize_cast_roundtrip_into_conv_rocmlir(
    model_runner, monkeypatch, rocmlir_flow, coord_mode
):
    """The folded resize feeds a convolution on the rocMLIR path.

    Both the folded and the unfused model are checked against the CPU reference
    with the convolution tolerance. They are not required to match each other
    bit-for-bit: on this path rocMLIR may fuse the baseline's outer cast into
    the convolution, and the two outputs differ by up to one f16 ulp."""
    folded, cpu_expected, folded_ir, base, base_ir = _run_folded_and_baseline(
        model_runner,
        monkeypatch,
        "conv",
        [1, 4, 5, 7],
        [1, 4, 8, 11],
        coord_mode=coord_mode,
        scales=None,
        conv=True,
    )
    assert "hip.rocmlir" in folded_ir or "wrap_rocmlir" in folded_ir
    assert "wrap_resize" in folded_ir
    assert "wrap_cast" not in folded_ir
    assert "wrap_resize" in base_ir
    assert "wrap_cast" in base_ir

    compare_outputs(folded, cpu_expected, atol=2e-2, rtol=2e-2)
    compare_outputs([base[0]], [cpu_expected[0]], atol=2e-2, rtol=2e-2)
