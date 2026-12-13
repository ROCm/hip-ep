#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Static ConvInteger and MatMulInteger on the rocMLIR quantized ops.

With HIPDNN_EP_ROCMLIR=1, convert-onnx-to-hip lowers a static ConvInteger to
hip.quant_conv and a static MatMulInteger to hip.quant_matmul, each followed by
one correction product per zero point that is not the rebase offset. Each test
counts those products in the IR the rocMLIR fusion reads, where a fallback
would still be a hip.conv or hip.matmul, and checks that the compiled IR
dispatches rocMLIR. The tail IR alone cannot tell the two apart: an f32
hip.conv is outlined into a rocMLIR kernel too. The reference is ONNX
Runtime's CPU EP.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

# Present only when LibHipCompiler is built with ENABLE_ROCMLIRTRITON.
# CompilerDriver.cpp emits it from the rocMLIR arm; a build without that
# arm ignores HIPDNN_EP_ROCMLIR and would pass on the ordinary kernels.
_ROCMLIR_BUILD_MARKER = b"rocMLIR kernel compilation failed"


def _dll_contains(path: Path, needle: bytes) -> bool:
    if not path.is_file():
        return False
    overlap = b""
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                return False
            if needle in overlap + chunk:
                return True
            overlap = chunk[1 - len(needle) :]


def _onnx_type(array: np.ndarray) -> int:
    return TensorProto.INT8 if array.dtype == np.int8 else TensorProto.UINT8


def _conv_integer(
    x,
    w,
    *,
    x_zp=None,
    w_zp=None,
    runtime_x_zp=False,
    runtime_w=False,
    strides,
    pads,
    group=1,
    dilations=None,
):
    """ConvInteger with w and the zero points as initializers.

    A zero point of None is omitted. With ``runtime_x_zp`` the x zero point is
    a graph input instead, and with ``runtime_w`` so is the weight, so the
    terms built from them cannot fold to a constant.
    """
    spatial = x.ndim - 2
    dilations = dilations or [1] * spatial
    out = [x.shape[0], w.shape[0]]
    for i in range(spatial):
        padded = x.shape[2 + i] + pads[i] + pads[spatial + i]
        span = dilations[i] * (w.shape[2 + i] - 1) + 1
        out.append((padded - span) // strides[i] + 1)
    inputs = [helper.make_tensor_value_info("x", _onnx_type(x), list(x.shape))]
    inits = []
    if runtime_w:
        inputs.append(helper.make_tensor_value_info("w", _onnx_type(w), list(w.shape)))
    else:
        inits.append(numpy_helper.from_array(w, "w"))
    names = ["x", "w"]
    if x_zp is not None or w_zp is not None:
        names.append("x_zp" if x_zp is not None else "")
        if x_zp is not None:
            if runtime_x_zp:
                inputs.append(helper.make_tensor_value_info("x_zp", _onnx_type(x), []))
            else:
                inits.append(
                    numpy_helper.from_array(np.asarray(x_zp, dtype=x.dtype), "x_zp")
                )
    if w_zp is not None:
        names.append("w_zp")
        inits.append(numpy_helper.from_array(np.asarray(w_zp, dtype=w.dtype), "w_zp"))
    node = helper.make_node(
        "ConvInteger",
        names,
        ["y"],
        kernel_shape=list(w.shape[2:]),
        strides=strides,
        pads=pads,
        dilations=dilations,
        group=group,
    )
    y_info = helper.make_tensor_value_info("y", TensorProto.INT32, out)
    return make_model_from_nodes([node], inputs, [y_info], initializers=inits, opset=13)


def _conv_reference_f32(x, w, x_zp, w_zp, *, strides, pads, group=1):
    """The ConvInteger as an f32 Conv for references the CPU EP lacks.

    ORT's CPU ConvInteger rejects a per-channel w_zero_point. Every partial
    sum of these small tests stays below 2**24, so f32 is exact.
    """
    out_shape = [x.shape[0], w.shape[0]]
    spatial = x.ndim - 2
    for i in range(spatial):
        padded = x.shape[2 + i] + pads[i] + pads[spatial + i]
        out_shape.append((padded - w.shape[2 + i]) // strides[i] + 1)
    w_zp = np.asarray(w_zp, dtype=np.float32).reshape(-1, *([1] * (w.ndim - 1)))
    w_f = w.astype(np.float32) - w_zp
    nodes = [
        helper.make_node("Cast", ["x"], ["xf"], to=TensorProto.FLOAT),
        helper.make_node("Sub", ["xf", "x_zp"], ["xd"]),
        helper.make_node(
            "Conv",
            ["xd", "w"],
            ["yf"],
            kernel_shape=list(w.shape[2:]),
            strides=strides,
            pads=pads,
            group=group,
        ),
        helper.make_node("Cast", ["yf"], ["y"], to=TensorProto.INT32),
    ]
    inits = [
        numpy_helper.from_array(np.asarray(x_zp, dtype=np.float32), "x_zp"),
        numpy_helper.from_array(w_f, "w"),
    ]
    x_info = helper.make_tensor_value_info("x", _onnx_type(x), list(x.shape))
    y_info = helper.make_tensor_value_info("y", TensorProto.INT32, out_shape)
    return make_model_from_nodes(
        nodes, [x_info], [y_info], initializers=inits, opset=13
    )


def _matmul_integer(a, b, *, a_zp=None, b_zp=None, runtime_b=False, runtime_a_zp=False):
    """MatMulInteger with B and the zero points as initializers.

    With ``runtime_b`` B is a graph input, and with ``runtime_a_zp`` so is the
    a zero point, so the terms built from them cannot fold to a constant.
    """
    out = list(a.shape[:-1]) + [b.shape[-1]]
    a_info = helper.make_tensor_value_info("A", _onnx_type(a), list(a.shape))
    y_info = helper.make_tensor_value_info("Y", TensorProto.INT32, out)
    names = ["A", "B"]
    inputs = [a_info]
    inits = []
    if runtime_b:
        inputs.append(helper.make_tensor_value_info("B", _onnx_type(b), list(b.shape)))
    else:
        inits.append(numpy_helper.from_array(b, "B"))
    if a_zp is not None or b_zp is not None:
        names.append("a_zp" if a_zp is not None else "")
        if a_zp is not None:
            if runtime_a_zp:
                inputs.append(helper.make_tensor_value_info("a_zp", _onnx_type(a), []))
            else:
                inits.append(
                    numpy_helper.from_array(np.asarray(a_zp, dtype=a.dtype), "a_zp")
                )
    if b_zp is not None:
        names.append("b_zp")
        inits.append(numpy_helper.from_array(np.asarray(b_zp, dtype=b.dtype), "b_zp"))
    node = helper.make_node("MatMulInteger", names, ["Y"])
    return make_model_from_nodes([node], inputs, [y_info], initializers=inits, opset=13)


def _random(rng, shape, dtype):
    info = np.iinfo(dtype)
    return rng.integers(info.min, info.max + 1, shape, dtype=dtype)


def _read_dumps(directory: Path, env: str) -> str:
    dumps = sorted(directory.glob("*.mlir"))
    if not dumps:
        pytest.fail(f"{env} produced no IR")
    return "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in dumps)


class _RocMlirIR:
    """The IR before the rocMLIR fusion and after the whole pipeline."""

    def __init__(self, root: Path, inline_threshold_bytes: int):
        self.inline_threshold_bytes = inline_threshold_bytes
        self.pre_fusion_dir = root / "pre-fusion"
        self.tail_dir = root / "tail"
        self.pre_fusion_dir.mkdir()
        self.tail_dir.mkdir()

    def inline(self, array: np.ndarray) -> bool:
        """Whether the importer keeps this initializer as an inline constant.

        Larger ones reach the compiler as process-local memory carriers, which
        no pass reads, so any term built from them stays a runtime op.
        """
        return array.nbytes <= self.inline_threshold_bytes

    def _count_before_fusion(self, op: str) -> int:
        pre = _read_dumps(self.pre_fusion_dir, "HIPDNN_EP_ROCMLIR_PRE_FUSION_DUMP")
        return len(re.findall(rf"= {re.escape(op)}\(", pre))

    def assert_quantized(self, quant_op: str, count: int, fallback: str) -> None:
        """Exactly `count` quant products and no fallback op reach the rocMLIR
        fusion, and the compiled IR dispatches rocMLIR."""
        found = self._count_before_fusion(quant_op)
        if found != count:
            pytest.fail(
                f"expected {count} {quant_op} before the rocMLIR fusion, found {found}"
            )
        if self._count_before_fusion(fallback):
            pytest.fail(f"{fallback} before the rocMLIR fusion: the lowering fell back")
        tail = _read_dumps(self.tail_dir, "HIPDNN_EP_IR_DUMP_PATH")
        if "hip.rocmlir" not in tail and "wrap_rocmlir" not in tail:
            pytest.fail("compiled IR never dispatched rocMLIR")

    def assert_fell_back(self, quant_op: str, fallback: str) -> None:
        """The op reached the rocMLIR fusion as `fallback`, not `quant_op`."""
        if self._count_before_fusion(quant_op):
            pytest.fail(f"{quant_op} before the rocMLIR fusion")
        if not self._count_before_fusion(fallback):
            pytest.fail(f"no {fallback} before the rocMLIR fusion")


def _inline_threshold_bytes(config) -> int:
    """The importer's inline-initializer threshold, in bytes (127 by default)."""
    for option in config.getoption("--ep-option"):
        key, _, value = option.partition("=")
        if key == "XLNX_model_clone_external_data_threshold":
            return int(value)
    return int(os.environ.get("XLNX_ABI_2_0_CLONE_EXTERNAL_DATA_THRESHOLD", "127"))


@pytest.fixture
def rocmlir_ir(request, monkeypatch):
    """Force the rocMLIR pipeline and dump its IR before fusion and at the end."""
    dll = request.config.getoption("--ep-dll")
    if not dll or not _dll_contains(Path(dll), _ROCMLIR_BUILD_MARKER):
        pytest.skip(
            "EP was built without ENABLE_ROCMLIRTRITON; "
            "HIPDNN_EP_ROCMLIR would not run the quantized ops"
        )
    monkeypatch.setenv("HIPDNN_EP_ROCMLIR", "1")
    with tempfile.TemporaryDirectory(prefix="integer-quant-rocmlir-") as dump_dir:
        ir = _RocMlirIR(Path(dump_dir), _inline_threshold_bytes(request.config))
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_PRE_FUSION_DUMP", str(ir.pre_fusion_dir))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(ir.tail_dir / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        yield ir


# Every case below has both zero points away from the rebase offset. With
# runtime operands a conv needs conv(x, w) and three corrections; a matmul
# needs the product, a column sum, and a row sum, since the za * zb * K term is
# elementwise.
_CONV_PRODUCTS = 4
_MATMUL_PRODUCTS = 3
# A constant weight and constant zero points fold the terms built from the x
# zero point alone into one constant, so the conv keeps conv(x, w) and
# conv(x, w_zp). A constant B folds its column sums and the za * zb * K term,
# so the matmul keeps the product and the row sum.
_CONV_PRODUCTS_FOLDED = 2
_MATMUL_PRODUCTS_FOLDED = 2


def _conv_products(ir, w):
    """Products for constant zero points: conv(x, w) and conv(x, w_zp), plus
    conv(x_zp, w) unless the weight is an inline constant that can fold.
    conv(x_zp, w_zp) folds as long as both zero points are inline, which
    these small ones are."""
    return _CONV_PRODUCTS_FOLDED if ir.inline(w) else _CONV_PRODUCTS_FOLDED + 1


def _matmul_products(ir, b):
    """Products for constant zero points: the main one and the row sum, plus
    the column sum unless B is an inline constant that can fold."""
    return _MATMUL_PRODUCTS_FOLDED if ir.inline(b) else _MATMUL_PRODUCTS_FOLDED + 1


class TestConvIntegerRocMlir:
    def test_uint8_zero_points_omitted(self, model_runner, rocmlir_ir):
        # Omitted uint8 zero points are 0, which is -128 once rebased, so both
        # correction convolutions and their product term must run.
        rng = np.random.default_rng(1)
        x = _random(rng, (1, 8, 6, 6), np.uint8)
        w = _random(rng, (16, 8, 3, 3), np.uint8)
        model = _conv_integer(x, w, strides=[1, 1], pads=[1, 1, 1, 1])
        actual, expected = model_runner.run_sample(model, [x])
        rocmlir_ir.assert_quantized(
            "hip.quant_conv", _conv_products(rocmlir_ir, w), "hip.conv"
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_mixed_uint8_input_int8_weight(self, model_runner, rocmlir_ir):
        rng = np.random.default_rng(2)
        x = _random(rng, (2, 8, 7, 7), np.uint8)
        w = _random(rng, (8, 8, 3, 3), np.int8)
        model = _conv_integer(
            x, w, x_zp=np.uint8(97), w_zp=np.int8(-5), strides=[1, 1], pads=[0] * 4
        )
        actual, expected = model_runner.run_sample(model, [x])
        rocmlir_ir.assert_quantized(
            "hip.quant_conv", _conv_products(rocmlir_ir, w), "hip.conv"
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_runtime_zero_point_padded_strided(self, model_runner, rocmlir_ir):
        # A graph-input x zero point keeps conv(x_zp, w) as a real correction
        # convolution. Asymmetric pads and stride 2 put padding in its window.
        rng = np.random.default_rng(3)
        x = _random(rng, (1, 8, 9, 8), np.uint8)
        w = _random(rng, (16, 8, 3, 3), np.uint8)
        model = _conv_integer(
            x,
            w,
            x_zp=np.uint8(0),
            w_zp=np.uint8(131),
            runtime_x_zp=True,
            strides=[2, 2],
            pads=[1, 2, 0, 1],
        )
        x_zp = np.asarray(113, dtype=np.uint8)
        actual, expected = model_runner.run_sample(model, [x, x_zp])
        rocmlir_ir.assert_quantized("hip.quant_conv", _CONV_PRODUCTS, "hip.conv")
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_per_channel_weight_zero_point(self, model_runner, rocmlir_ir):
        rng = np.random.default_rng(4)
        x = _random(rng, (1, 8, 6, 6), np.uint8)
        w = _random(rng, (16, 8, 3, 3), np.uint8)
        w_zp = _random(rng, (16,), np.uint8)
        x_zp = np.uint8(101)
        window = {"strides": [1, 1], "pads": [1, 1, 1, 1]}
        model = _conv_integer(x, w, x_zp=x_zp, w_zp=w_zp, **window)
        reference = _conv_reference_f32(x, w, x_zp, w_zp, **window)
        actual, expected = model_runner.run_sample(
            model, [x], reference="cpu", reference_model=reference
        )
        rocmlir_ir.assert_quantized(
            "hip.quant_conv", _conv_products(rocmlir_ir, w), "hip.conv"
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_window_reads_only_padding(self, model_runner, rocmlir_ir):
        # H=1 with pads [2, 0, 0, 0] and stride 3 has one output row whose
        # window is all padding. The TOSA lowering of hip.quant_conv cannot
        # crop the whole input, so this stays on hip.conv and must compile.
        # 259 channels exceed the exact-f32 reduction, so that hip.conv is i32.
        rng = np.random.default_rng(8)
        x = _random(rng, (1, 259, 1, 1), np.uint8)
        w = _random(rng, (4, 259, 1, 1), np.uint8)
        model = _conv_integer(
            x, w, x_zp=np.uint8(3), w_zp=np.uint8(5), strides=[3, 1], pads=[2, 0, 0, 0]
        )
        actual, expected = model_runner.run_sample(model, [x])
        rocmlir_ir.assert_fell_back("hip.quant_conv", "hip.conv")
        compare_outputs(actual, expected, atol=0, rtol=0)


def _extremes(rng, shape, dtype):
    """Values at the top of the type's range, so accumulations run large.

    An unsigned type also gets 0 and 1. A signed type stays positive: values at
    both ends would cancel, and the sums would stay small enough for f32.
    """
    info = np.iinfo(dtype)
    pool = [info.max - 1, info.max]
    if info.min == 0:
        pool += [0, 1]
    pool = np.array(pool, dtype=dtype)
    return pool[rng.integers(0, len(pool), shape)]


class TestConvIntegerCoverage:
    """Shapes the first cases do not reach: grouped, rank-3, and long sums.

    Each runs the quantized lowering with both zero points away from the
    rebase offset, so all four products are needed, and is compared exactly.
    """

    @pytest.mark.parametrize(
        "group,channels",
        [(2, 8), (4, 8), (8, 8)],
        ids=["group2", "group4", "depthwise"],
    )
    def test_grouped_scalar_zero_points(
        self, model_runner, rocmlir_ir, group, channels
    ):
        # Each group reads its own slice of x and w, so a correction built from
        # the whole weight (or a wrong group count on it) shows up here.
        rng = np.random.default_rng(20 + group)
        x = _random(rng, (2, channels, 7, 7), np.uint8)
        w = _random(rng, (16, channels // group, 3, 3), np.int8)
        model = _conv_integer(
            x,
            w,
            x_zp=np.uint8(93),
            w_zp=np.int8(-9),
            strides=[1, 1],
            pads=[1, 1, 1, 1],
            group=group,
        )
        actual, expected = model_runner.run_sample(model, [x])
        rocmlir_ir.assert_quantized(
            "hip.quant_conv", _conv_products(rocmlir_ir, w), "hip.conv"
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("group", [2, 8], ids=["group2", "depthwise"])
    def test_grouped_per_channel_weight_zero_point(
        self, model_runner, rocmlir_ir, group
    ):
        # A per-output-channel zero point lines up with the group that owns
        # the channel, not with channel 0 of every group.
        rng = np.random.default_rng(30 + group)
        x = _random(rng, (1, 8, 6, 6), np.uint8)
        w = _random(rng, (16, 8 // group, 3, 3), np.uint8)
        w_zp = _random(rng, (16,), np.uint8)
        x_zp = np.uint8(77)
        window = {"strides": [1, 1], "pads": [1, 1, 1, 1], "group": group}
        model = _conv_integer(x, w, x_zp=x_zp, w_zp=w_zp, **window)
        reference = _conv_reference_f32(x, w, x_zp, w_zp, **window)
        actual, expected = model_runner.run_sample(
            model, [x], reference="cpu", reference_model=reference
        )
        rocmlir_ir.assert_quantized(
            "hip.quant_conv", _conv_products(rocmlir_ir, w), "hip.conv"
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_rank3_runtime_zero_point_padded_strided(self, model_runner, rocmlir_ir):
        # The rank-3 counterpart of the runtime-zero-point case: a graph-input
        # x zero point, asymmetric pads, stride 2, mixed types. The 1D
        # lowering widens everything to rank 4 and must undo it on the way out.
        rng = np.random.default_rng(40)
        x = _random(rng, (2, 8, 17), np.uint8)
        w = _random(rng, (6, 8, 3), np.int8)
        model = _conv_integer(
            x,
            w,
            x_zp=np.uint8(0),
            w_zp=np.int8(-5),
            runtime_x_zp=True,
            strides=[2],
            pads=[2, 1],
        )
        x_zp = np.asarray(61, dtype=np.uint8)
        actual, expected = model_runner.run_sample(model, [x, x_zp])
        rocmlir_ir.assert_quantized("hip.quant_conv", _CONV_PRODUCTS, "hip.conv")
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_rank3_grouped_per_channel_weight_zero_point(
        self, model_runner, rocmlir_ir
    ):
        rng = np.random.default_rng(41)
        x = _random(rng, (1, 8, 12), np.uint8)
        w = _random(rng, (8, 4, 3), np.uint8)
        w_zp = _random(rng, (8,), np.uint8)
        x_zp = np.uint8(33)
        window = {"strides": [1], "pads": [1, 1], "group": 2}
        model = _conv_integer(x, w, x_zp=x_zp, w_zp=w_zp, **window)
        reference = _conv_reference_f32(x, w, x_zp, w_zp, **window)
        actual, expected = model_runner.run_sample(
            model, [x], reference="cpu", reference_model=reference
        )
        rocmlir_ir.assert_quantized(
            "hip.quant_conv", _conv_products(rocmlir_ir, w), "hip.conv"
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize(
        "x_dtype,w_dtype",
        [(np.uint8, np.int8), (np.uint8, np.uint8)],
        ids=["u8_i8", "u8_u8"],
    )
    def test_long_accumulation(self, model_runner, rocmlir_ir, x_dtype, w_dtype):
        # 1024 channels * 3 * 3 = 9216 terms at the ends of the range sum to
        # about 6e8, far past the 2**24 an f32 accumulator keeps exactly, so
        # this only matches the CPU result if the products accumulate in i32.
        rng = np.random.default_rng(50)
        x = _extremes(rng, (1, 1024, 4, 4), x_dtype)
        w = _extremes(rng, (4, 1024, 3, 3), w_dtype)
        model = _conv_integer(
            x,
            w,
            x_zp=np.uint8(3),
            w_zp=w_dtype(-7 if w_dtype == np.int8 else 11),
            strides=[1, 1],
            pads=[1, 1, 1, 1],
        )
        actual, expected = model_runner.run_sample(model, [x])
        assert np.abs(expected[0]).max() > 2**24, "sums stay f32-exact"
        rocmlir_ir.assert_quantized(
            "hip.quant_conv", _conv_products(rocmlir_ir, w), "hip.conv"
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_batched_runtime_zero_point(self, model_runner, rocmlir_ir):
        # x_zero_point is one value for every image, so the terms built from it
        # alone are computed for a single image and broadcast over the batch.
        # Three different images, a graph-input zero point, and padding in the
        # window catch a correction that reaches only the first image or is
        # computed from the wrong window.
        rng = np.random.default_rng(70)
        x = _random(rng, (3, 8, 7, 7), np.uint8)
        w = _random(rng, (8, 8, 3, 3), np.int8)
        model = _conv_integer(
            x,
            w,
            x_zp=np.uint8(0),
            w_zp=np.int8(-5),
            runtime_x_zp=True,
            strides=[2, 2],
            pads=[1, 2, 0, 1],
        )
        x_zp = np.asarray(113, dtype=np.uint8)
        actual, expected = model_runner.run_sample(model, [x, x_zp])
        rocmlir_ir.assert_quantized("hip.quant_conv", _CONV_PRODUCTS, "hip.conv")
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_batched_grouped_per_channel_zero_point(self, model_runner, rocmlir_ir):
        # Batch above one with a per-channel w zero point: only the x terms are
        # computed per image, the w terms still see the whole batch.
        rng = np.random.default_rng(71)
        x = _random(rng, (3, 8, 6, 6), np.uint8)
        w = _random(rng, (8, 4, 3, 3), np.uint8)
        w_zp = _random(rng, (8,), np.uint8)
        x_zp = np.uint8(59)
        window = {"strides": [1, 1], "pads": [1, 1, 1, 1], "group": 2}
        model = _conv_integer(x, w, x_zp=x_zp, w_zp=w_zp, **window)
        reference = _conv_reference_f32(x, w, x_zp, w_zp, **window)
        actual, expected = model_runner.run_sample(
            model, [x], reference="cpu", reference_model=reference
        )
        rocmlir_ir.assert_quantized(
            "hip.quant_conv", _conv_products(rocmlir_ir, w), "hip.conv"
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize(
        "dilations,pads,strides",
        [
            ([2, 2], [2, 2, 2, 2], [1, 1]),
            ([2, 3], [2, 3, 1, 0], [2, 1]),
            ([3, 1], [0, 0, 0, 0], [1, 1]),
        ],
        ids=["dilation2_same", "dilation_2x3_strided_asymmetric", "dilation3_valid"],
    )
    def test_dilated(self, model_runner, rocmlir_ir, dilations, pads, strides):
        # A dilated window spreads the taps, so the padding-aware correction
        # convolutions of the zero points must use the same dilation.
        rng = np.random.default_rng(72)
        x = _random(rng, (2, 8, 11, 10), np.uint8)
        w = _random(rng, (8, 8, 3, 3), np.int8)
        model = _conv_integer(
            x,
            w,
            x_zp=np.uint8(97),
            w_zp=np.int8(-5),
            strides=strides,
            pads=pads,
            dilations=dilations,
        )
        actual, expected = model_runner.run_sample(model, [x])
        rocmlir_ir.assert_quantized(
            "hip.quant_conv", _conv_products(rocmlir_ir, w), "hip.conv"
        )
        compare_outputs(actual, expected, atol=0, rtol=0)


class TestConvIntegerConstantFolding:
    """Terms built from constant operands are computed at compile time.

    Only an inline constant can be read: the importer keeps an initializer of
    at most 127 bytes inline by default (``XLNX_ABI_2_0_CLONE_EXTERNAL_DATA_
    THRESHOLD``), and a larger one is a process-local memory carrier that no
    pass reads. The constant-operand cases above therefore fold only their zero
    points, unless that threshold is raised. These weights are small enough to
    fold at the default. They also cover what folding must not take over, a
    weight that is a graph input, and the edges of the folded correction,
    where zero padding thins the window.
    """

    @pytest.mark.parametrize(
        "x_dtype,w_dtype,group",
        [(np.uint8, np.uint8, 1), (np.uint8, np.int8, 2), (np.int8, np.uint8, 2)],
        ids=["u8_u8", "u8_i8_group2", "i8_u8_group2"],
    )
    def test_inline_weight_per_channel_zero_point(
        self, model_runner, rocmlir_ir, x_dtype, w_dtype, group
    ):
        # The rebased weight, the per-channel zero point broadcast over it, and
        # the x_zero_point correction are all constants here. A zero point
        # applied to the wrong output channel or group shows up exactly.
        rng = np.random.default_rng(79)
        x = _random(rng, (2, 2 * group, 6, 5), x_dtype)
        w = _random(rng, (4, 2, 3, 3), w_dtype)
        assert rocmlir_ir.inline(w)
        w_zp = _random(rng, (4,), w_dtype)
        x_zp = x_dtype(-23 if x_dtype == np.int8 else 101)
        window = {"strides": [1, 2], "pads": [1, 0, 2, 1], "group": group}
        model = _conv_integer(x, w, x_zp=x_zp, w_zp=w_zp, **window)
        reference = _conv_reference_f32(x, w, x_zp, w_zp, **window)
        actual, expected = model_runner.run_sample(
            model, [x], reference="cpu", reference_model=reference
        )
        rocmlir_ir.assert_quantized("hip.quant_conv", _CONV_PRODUCTS_FOLDED, "hip.conv")
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_runtime_weight_keeps_correction_convolution(
        self, model_runner, rocmlir_ir
    ):
        # With the weight a graph input, conv(x_zp, w) is a real convolution;
        # only the product of the two constant zero points can fold. That
        # leaves conv(x, w), conv(x, w_zp) and conv(x_zp, w).
        rng = np.random.default_rng(80)
        x = _random(rng, (2, 8, 7, 6), np.uint8)
        w = _random(rng, (8, 8, 3, 3), np.uint8)
        model = _conv_integer(
            x,
            w,
            x_zp=np.uint8(91),
            w_zp=np.uint8(140),
            runtime_w=True,
            strides=[2, 1],
            pads=[1, 2, 2, 0],
        )
        actual, expected = model_runner.run_sample(model, [x, w])
        rocmlir_ir.assert_quantized("hip.quant_conv", 3, "hip.conv")
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize(
        "kernel,pads,strides,dilations",
        [
            # Every tap but the centre one lands in padding at a corner.
            (5, [2, 2, 2, 2], [1, 1], [1, 1]),
            # Pad wider than the data on one side, stride past the kernel.
            (3, [3, 0, 0, 3], [2, 3], [1, 1]),
            # Dilation moves the in-bounds taps apart.
            (3, [4, 4, 4, 4], [1, 2], [2, 2]),
        ],
        ids=["corner_taps", "pad_wider_than_data", "dilated_wide_pad"],
    )
    def test_constant_correction_at_padded_edges(
        self, model_runner, rocmlir_ir, kernel, pads, strides, dilations
    ):
        # The folded x_zero_point correction depends on the output position
        # near an edge. Unequal weights per tap and a zero point far from the
        # rebase offset make any tap counted in the wrong window show up.
        # One input channel keeps the weight under the importer's 127-byte
        # inline limit, so the fold runs at the default threshold.
        rng = np.random.default_rng(81)
        x = _random(rng, (2, 1, 6, 6), np.int8)
        w = _random(rng, (3, 1, kernel, kernel), np.int8)
        model = _conv_integer(
            x,
            w,
            x_zp=np.int8(-37),
            w_zp=np.int8(11),
            strides=strides,
            pads=pads,
            dilations=dilations,
        )
        assert rocmlir_ir.inline(w)
        actual, expected = model_runner.run_sample(model, [x])
        rocmlir_ir.assert_quantized("hip.quant_conv", _CONV_PRODUCTS_FOLDED, "hip.conv")
        compare_outputs(actual, expected, atol=0, rtol=0)


class TestConvInteger1DZeroPoints:
    """Rank-3 (NCL) ConvInteger, where the weight zero point is a constant.

    A constant weight zero point at its rebase offset (128 for uint8, 0 for
    int8) adds no correction convolution. One that only looks like an omitted
    zero point must not be dropped early: a uint8 weight whose zero point is
    128 would then be read as an omitted one, which is 0, and every output
    would be off by 128 * sum(x).
    """

    @pytest.mark.parametrize(
        "case",
        [
            # (x dtype, w dtype, x_zp, w_zp, products)
            ("i8_x_u8_w_zp128_scalar", np.int8, np.uint8, None, 128, 1),
            ("i8_x_u8_w_zp128_per_channel", np.int8, np.uint8, None, "128s", 1),
            ("i8_x_i8_w_zp0_per_channel", np.int8, np.int8, None, "0s", 1),
            ("u8_x_u8_w_zp128_with_x_zp", np.uint8, np.uint8, 97, "128s", 1),
            # One channel off the offset: the correction has to run.
            ("u8_x_u8_w_one_channel_off", np.uint8, np.uint8, 97, "127_in_128s", 2),
            ("i8_x_u8_w_zp127_scalar", np.int8, np.uint8, None, 127, 2),
        ],
        ids=lambda case: case[0] if isinstance(case, tuple) else None,
    )
    def test_constant_weight_zero_point(self, model_runner, rocmlir_ir, case):
        name, x_dtype, w_dtype, x_zp, w_zp_spec, products = case
        rng = np.random.default_rng(12)
        out_channels = 6
        x = _random(rng, (1, 4, 10), x_dtype)
        w = _random(rng, (out_channels, 4, 3), w_dtype)
        offset = 128 if w_dtype == np.uint8 else 0
        if w_zp_spec == "128s" or w_zp_spec == "0s":
            w_zp = np.full(out_channels, offset, dtype=w_dtype)
        elif w_zp_spec == "127_in_128s":
            w_zp = np.full(out_channels, offset, dtype=w_dtype)
            w_zp[2] = 127
        else:
            w_zp = np.asarray(w_zp_spec, dtype=w_dtype)
        window = {"strides": [1], "pads": [1, 1]}
        model = _conv_integer(x, w, x_zp=x_zp, w_zp=w_zp, **window)
        reference = _conv_reference_f32(
            x, w, 0 if x_zp is None else x_zp, w_zp, **window
        )
        actual, expected = model_runner.run_sample(
            model, [x], reference="cpu", reference_model=reference
        )
        rocmlir_ir.assert_quantized("hip.quant_conv", products, "hip.conv")
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_one_tap_uint8_weight_zero_point_128(self, model_runner, rocmlir_ir):
        # The review's example: x = 2 (int8), w = 129 (uint8), w_zp = 128 is
        # (2 - 0) * (129 - 128) = 2, not 258.
        x = np.full((1, 1, 4), 2, dtype=np.int8)
        w = np.full((1, 1, 1), 129, dtype=np.uint8)
        model = _conv_integer(x, w, w_zp=np.uint8(128), strides=[1], pads=[0, 0])
        actual, _ = model_runner.run_sample(model, [x])
        assert np.all(actual[0] == 2), actual[0]
        rocmlir_ir.assert_quantized("hip.quant_conv", 1, "hip.conv")


class TestMatMulIntegerRocMlir:
    def test_per_column_zero_point(self, model_runner, rocmlir_ir):
        rng = np.random.default_rng(5)
        a = _random(rng, (16, 64), np.uint8)
        b = _random(rng, (64, 32), np.uint8)
        b_zp = _random(rng, (32,), np.uint8)
        model = _matmul_integer(a, b, a_zp=np.uint8(7), b_zp=b_zp)
        actual, expected = model_runner.run_sample(model, [a])
        rocmlir_ir.assert_quantized(
            "hip.quant_matmul", _matmul_products(rocmlir_ir, b), "hip.matmul"
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_batched_mixed_types(self, model_runner, rocmlir_ir):
        # A's batch folds into M; a uint8 A with an int8 B and both zero
        # points needs the row-sum, column-sum, and constant corrections.
        rng = np.random.default_rng(6)
        a = _random(rng, (2, 8, 64), np.uint8)
        b = _random(rng, (64, 32), np.int8)
        model = _matmul_integer(a, b, a_zp=np.uint8(200), b_zp=np.int8(-3))
        actual, expected = model_runner.run_sample(model, [a])
        rocmlir_ir.assert_quantized(
            "hip.quant_matmul", _matmul_products(rocmlir_ir, b), "hip.matmul"
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_uint8_zero_points_omitted(self, model_runner, rocmlir_ir):
        rng = np.random.default_rng(7)
        a = _random(rng, (16, 64), np.uint8)
        b = _random(rng, (64, 32), np.uint8)
        model = _matmul_integer(a, b)
        actual, expected = model_runner.run_sample(model, [a])
        rocmlir_ir.assert_quantized(
            "hip.quant_matmul", _matmul_products(rocmlir_ir, b), "hip.matmul"
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_long_accumulation(self, model_runner, rocmlir_ir):
        # 16384 terms at the ends of the range sum to about 5e8, past the 2**24
        # an f32 accumulator keeps exactly, so only an i32 accumulation matches.
        rng = np.random.default_rng(60)
        a = _extremes(rng, (4, 16384), np.uint8)
        b = _extremes(rng, (16384, 8), np.int8)
        model = _matmul_integer(a, b, a_zp=np.uint8(200), b_zp=np.int8(-3))
        actual, expected = model_runner.run_sample(model, [a])
        assert np.abs(expected[0]).max() > 2**24, "sums stay f32-exact"
        rocmlir_ir.assert_quantized(
            "hip.quant_matmul", _matmul_products(rocmlir_ir, b), "hip.matmul"
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_per_column_zero_point_long_accumulation(self, model_runner, rocmlir_ir):
        rng = np.random.default_rng(61)
        a = _extremes(rng, (2, 8192), np.uint8)
        b = _extremes(rng, (8192, 16), np.uint8)
        b_zp = _random(rng, (16,), np.uint8)
        model = _matmul_integer(a, b, a_zp=np.uint8(9), b_zp=b_zp)
        actual, expected = model_runner.run_sample(model, [a])
        assert np.abs(expected[0]).max() > 2**24, "sums stay f32-exact"
        rocmlir_ir.assert_quantized(
            "hip.quant_matmul", _matmul_products(rocmlir_ir, b), "hip.matmul"
        )
        compare_outputs(actual, expected, atol=0, rtol=0)


class TestMatMulIntegerConstantFolding:
    """B's rebase and column sums, and the za * zb * K term, fold when known.

    Only an inline constant can be read, so B folds when it is within the
    importer's inline limit (127 bytes by default); a larger B is a
    process-local memory carrier and keeps its column-sum product. The
    constant-B cases above therefore fold only the zero points at the default
    threshold. These Bs are small enough to fold, and the rest cover the
    operands that must stay runtime values.
    """

    @pytest.mark.parametrize(
        "a_dtype,b_dtype",
        [(np.uint8, np.uint8), (np.int8, np.uint8), (np.uint8, np.int8)],
        ids=["u8_u8", "i8_u8", "u8_i8"],
    )
    def test_inline_b_per_column_zero_point(
        self, model_runner, rocmlir_ir, a_dtype, b_dtype
    ):
        # A constant uint8 B is rebased once, its column sums and the
        # za * zb * K row are constants, and only the product and the row sum
        # run. Both zero points are away from the rebase offset.
        rng = np.random.default_rng(85)
        a = _random(rng, (6, 20), a_dtype)
        b = _random(rng, (20, 5), b_dtype)
        assert rocmlir_ir.inline(b)
        b_zp = _random(rng, (5,), b_dtype)
        a_zp = a_dtype(53 if a_dtype == np.uint8 else -17)
        model = _matmul_integer(a, b, a_zp=a_zp, b_zp=b_zp)
        actual, expected = model_runner.run_sample(model, [a])
        rocmlir_ir.assert_quantized(
            "hip.quant_matmul", _MATMUL_PRODUCTS_FOLDED, "hip.matmul"
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_runtime_b_keeps_column_sum(self, model_runner, rocmlir_ir):
        # With B a graph input its column sums are a real product against a
        # ones row; only za * zb * K, which needs just the two constant zero
        # points, folds. That leaves the product, the column sum and the row
        # sum.
        rng = np.random.default_rng(82)
        a = _random(rng, (8, 64), np.uint8)
        b = _random(rng, (64, 16), np.uint8)
        model = _matmul_integer(
            a, b, a_zp=np.uint8(37), b_zp=np.uint8(190), runtime_b=True
        )
        actual, expected = model_runner.run_sample(model, [a, b])
        rocmlir_ir.assert_quantized("hip.quant_matmul", _MATMUL_PRODUCTS, "hip.matmul")
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_runtime_a_zero_point_with_constant_b(self, model_runner, rocmlir_ir):
        # B's column sums are constants, but a_zero_point is a graph input, so
        # the product with it stays at runtime and so does za * zb * K.
        rng = np.random.default_rng(83)
        a = _random(rng, (8, 16), np.uint8)
        b = _random(rng, (16, 6), np.int8)
        model = _matmul_integer(
            a, b, a_zp=np.uint8(0), b_zp=np.int8(-9), runtime_a_zp=True
        )
        a_zp = np.asarray(173, dtype=np.uint8)
        actual, expected = model_runner.run_sample(model, [a, a_zp])
        rocmlir_ir.assert_quantized(
            "hip.quant_matmul", _matmul_products(rocmlir_ir, b), "hip.matmul"
        )
        compare_outputs(actual, expected, atol=0, rtol=0)

    def test_per_column_zero_point_with_constant_b(self, model_runner, rocmlir_ir):
        # A per-column b_zero_point makes za * zb * K a [1, N] row, so a
        # column indexed wrongly in the folded bias shows up.
        rng = np.random.default_rng(84)
        a = _random(rng, (8, 16), np.int8)
        b = _random(rng, (16, 6), np.int8)
        b_zp = _random(rng, (6,), np.int8)
        model = _matmul_integer(a, b, a_zp=np.int8(41), b_zp=b_zp)
        actual, expected = model_runner.run_sample(model, [a])
        rocmlir_ir.assert_quantized(
            "hip.quant_matmul", _matmul_products(rocmlir_ir, b), "hip.matmul"
        )
        compare_outputs(actual, expected, atol=0, rtol=0)
