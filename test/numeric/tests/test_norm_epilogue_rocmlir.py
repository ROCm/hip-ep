#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A Relu or a LeakyRelu after a norm, with rocMLIR forced on.

Relu converts to hip.max(norm, +0). As a HIP kernel that gives +0 for a NaN
norm, which is also what the ReLU fused into hip.group_norm gives. A hip.max
that the rocMLIR fusion outlines into a kernel returns the NaN instead. The
Relu therefore folds into the norm only after the fusion, and only when it is
still a HIP op.

Each graph runs as it is and with the norm as a second graph output, which
keeps the norm and the Relu separate ops. Both must return the same values,
the NaN positions included: folding must not change what the graph returns.

A LeakyRelu folds into the norm before the fusion. The fused LeakyReLU
multiplies by the f32 slope and rounds the product once, as the hip.leaky_relu
kernel and ONNX Runtime's CPU kernel do. A hip.leaky_relu that the fusion
outlines multiplies by the slope rounded to the element type, so in fp16 the
fused graph may differ from the separate one by a unit in the last place; it
is held to the f32-slope result.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes

# Present only when LibHipCompiler is built with ENABLE_ROCMLIRTRITON.
# CompilerDriver.cpp emits it from the rocMLIR arm; a build without that
# arm ignores HIPDNN_EP_ROCMLIR and would only test the library path.
_ROCMLIR_BUILD_MARKER = b"rocMLIR kernel compilation failed"

_ONNX_TYPE = {np.float16: TensorProto.FLOAT16, np.float32: TensorProto.FLOAT}
_TOLERANCE = {np.float16: 4e-3, np.float32: 1e-4}
_SHAPE = [2, 8, 16, 16]
_GROUPS = 4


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


def _require_rocmlir_build(request) -> None:
    dll = request.config.getoption("--ep-dll")
    if not dll or not _dll_contains(Path(dll), _ROCMLIR_BUILD_MARKER):
        pytest.skip(
            "EP was built without ENABLE_ROCMLIRTRITON; "
            "HIPDNN_EP_ROCMLIR would not outline the Relu"
        )


def _model(consumer, dtype, norm_is_output, alpha=None, scale=None):
    """GroupNormalization -> Relu, then nothing ("relu"), Add(a, R)
    ("relu_add") or a 1x1 Conv ("relu_conv"). With `alpha` the activation is
    LeakyRelu(alpha) ("leaky" and "leaky_conv"). `scale` replaces the random
    per-channel scale by one value."""
    tp = _ONNX_TYPE[dtype]
    rng = np.random.default_rng(11)
    channels = _SHAPE[1]
    s = rng.uniform(0.5, 1.5, [channels]).astype(dtype)
    if scale is not None:
        s = np.full([channels], scale, dtype)
    inits = [
        numpy_helper.from_array(s, "s"),
        numpy_helper.from_array(rng.uniform(-0.5, 0.5, [channels]).astype(dtype), "b"),
    ]
    inputs = [helper.make_tensor_value_info("X", tp, _SHAPE)]
    relu_out = "Y" if consumer in ("relu", "leaky") else "a"
    activation = (
        helper.make_node("Relu", ["n"], [relu_out])
        if alpha is None
        else helper.make_node("LeakyRelu", ["n"], [relu_out], alpha=alpha)
    )
    nodes = [
        helper.make_node(
            "GroupNormalization",
            ["X", "s", "b"],
            ["n"],
            num_groups=_GROUPS,
            epsilon=1e-5,
        ),
        activation,
    ]
    if consumer == "relu_add":
        inputs.append(helper.make_tensor_value_info("R", tp, _SHAPE))
        nodes.append(helper.make_node("Add", ["a", "R"], ["Y"]))
    elif consumer in ("relu_conv", "leaky_conv"):
        # Not 3x3: an fp16 3x3 Conv runs as a Winograd kernel, which takes no
        # prologue, so rocMLIR would not see the activation.
        weight = rng.uniform(-0.1, 0.1, [channels, channels, 1, 1]).astype(dtype)
        inits.append(numpy_helper.from_array(weight, "w"))
        nodes.append(helper.make_node("Conv", ["a", "w"], ["Y"]))
    outputs = [helper.make_tensor_value_info("Y", tp, _SHAPE)]
    if norm_is_output:
        outputs.append(helper.make_tensor_value_info("n", tp, _SHAPE))
    return make_model_from_nodes(nodes, inputs, outputs, initializers=inits, opset=21)


def _run_outputs(model_runner, monkeypatch, model, inputs, name):
    """Returns (the graph outputs, the IR of the compile). The tail dump
    starts after the rocMLIR fusion; a kernel's name lists its ops."""
    with tempfile.TemporaryDirectory(prefix="norm-relu-rocmlir-") as work:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(work) / "ir.mlir"))
        path = Path(work) / f"{name}.onnx"
        onnx.save(model, str(path))
        outputs = model_runner.backend.run(str(path), inputs)
        dumps = sorted(Path(work).glob("*.mlir"))
        if not dumps:
            pytest.fail("HIPDNN_EP_IR_DUMP_PATH produced no IR")
        ir = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in dumps)
    return outputs, ir


def _run(model_runner, monkeypatch, model, inputs, name):
    """Returns (Y, the IR of the compile)."""
    outputs, ir = _run_outputs(model_runner, monkeypatch, model, inputs, name)
    return outputs[0], ir


@pytest.mark.parametrize("dtype", [np.float16, np.float32], ids=["f16", "f32"])
@pytest.mark.parametrize("consumer", ["relu_add", "relu_conv", "relu"])
def test_relu_after_norm_rocmlir(model_runner, monkeypatch, request, consumer, dtype):
    _require_rocmlir_build(request)
    monkeypatch.setenv("HIPDNN_EP_ROCMLIR", "1")
    monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
    # The perfConfig a kernel is tuned to does not change its values.
    monkeypatch.setenv("HIP_ROCMLIR_SKIP_BENCHMARKING", "1")

    rng = np.random.default_rng(1593)
    x = rng.uniform(-1, 1, _SHAPE).astype(dtype)
    # The norm of the group that holds a NaN is all NaN.
    x[0, 2, 3, 5] = np.nan
    inputs = [x]
    if consumer == "relu_add":
        inputs.append(rng.uniform(-1, 1, _SHAPE).astype(dtype))

    folded, folded_ir = _run(
        model_runner, monkeypatch, _model(consumer, dtype, False), inputs, "folded"
    )
    separate, _ = _run(
        model_runner, monkeypatch, _model(consumer, dtype, True), inputs, "separate"
    )

    relu_in_kernel = re.search(r"@mlir_[a-z0-9_]*max", folded_ir) is not None
    relu_in_norm = "activation = 2" in folded_ir
    if consumer == "relu":
        # One pointwise op saves no launch: the Relu stays a HIP op and folds.
        assert relu_in_norm and not relu_in_kernel
    else:
        assert relu_in_kernel, "the rocMLIR fusion did not outline the Relu"
        assert not relu_in_norm, "the norm took over a Relu that rocMLIR runs"
        assert np.isnan(separate).any(), "the NaN must reach the output"

    assert np.array_equal(np.isnan(folded), np.isnan(separate))
    tol = _TOLERANCE[dtype]
    np.testing.assert_allclose(folded, separate, rtol=tol, atol=tol, equal_nan=True)


def _f32_slope_leaky_relu(n, alpha):
    """LeakyRelu of the fp16 tensor n as the hip.leaky_relu kernel and ONNX
    Runtime's CPU kernel compute it: the product with the f32 slope, rounded
    once."""
    with np.errstate(under="ignore"):
        negative = (n.astype(np.float32) * np.float32(alpha)).astype(n.dtype)
    return np.where(n < 0, negative, n)


def _fp16_steps(a, b):
    """The number of fp16 values between the elements of a and b, both finite.
    +0 and -0 are 0 steps apart."""

    def ordinal(x):
        bits = x.view(np.uint16).astype(np.int32)
        return np.where(bits & 0x8000, -(bits & 0x7FFF), bits)

    return np.abs(ordinal(a) - ordinal(b))


@pytest.mark.parametrize(
    "consumer,alpha,scale",
    [("leaky", 0.2, None), ("leaky", 1e-8, 32000.0), ("leaky_conv", 0.2, None)],
    ids=["leaky", "leaky-slope-below-f16", "leaky_conv"],
)
def test_leaky_relu_after_norm_rocmlir(
    model_runner, monkeypatch, request, consumer, alpha, scale
):
    """An fp16 LeakyRelu after a norm folds into the norm before the rocMLIR
    fusion, also when a Conv follows that would otherwise take it as its
    prologue, and keeps the f32 slope.

    A slope rounded to fp16 moves about a sixth of the elements by one fp16
    step for 0.2. The slope 1e-8 is below the fp16 range: rounded to fp16 it
    is 0 and every negative value would become -0. A scale of 32000 puts the
    norm where the product with the f32 slope is still an fp16 value.

    The fused kernel computes the norm itself, and a norm on an fp16 rounding
    tie may land one step away from the separate one, so the fused result may
    differ from the product by one step on under 1% of the elements."""
    _require_rocmlir_build(request)
    monkeypatch.setenv("HIPDNN_EP_ROCMLIR", "1")
    monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
    monkeypatch.setenv("HIP_ROCMLIR_SKIP_BENCHMARKING", "1")

    dtype = np.float16
    inputs = [np.random.default_rng(1593).uniform(-1, 1, _SHAPE).astype(dtype)]
    folded, folded_ir = _run_outputs(
        model_runner,
        monkeypatch,
        _model(consumer, dtype, False, alpha, scale),
        inputs,
        "folded",
    )
    separate, _ = _run_outputs(
        model_runner,
        monkeypatch,
        _model(consumer, dtype, True, alpha, scale),
        inputs,
        "separate",
    )

    assert "activation = 3" in folded_ir, "the LeakyRelu did not fold into the norm"
    assert "leaky_relu" not in folded_ir, "a LeakyRelu is left outside the norm"

    if consumer == "leaky":
        norm = separate[1]
        expected = _f32_slope_leaky_relu(norm, alpha)
        assert np.any(expected[norm < 0] != 0), "the slope must not round to 0"
        # One pointwise op saves no launch, so the separate LeakyRelu is the
        # hip.leaky_relu kernel: the product bit for bit.
        assert np.array_equal(separate[0].view(np.uint16), expected.view(np.uint16))
        steps = _fp16_steps(folded[0], expected)
        assert steps.max() <= 1, "the fused LeakyRelu is not the f32-slope product"
        assert np.count_nonzero(steps) < steps.size // 100
    else:
        tol = _TOLERANCE[dtype]
        np.testing.assert_allclose(folded[0], separate[0], rtol=tol, atol=tol)
