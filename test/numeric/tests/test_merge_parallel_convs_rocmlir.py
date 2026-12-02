#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Convolutions that read one input with one geometry, with rocMLIR forced on.

hip-merge-parallel-convs replaces such convolutions by one convolution with
the filters stacked on the output-channel axis and a channel slice for each,
when each result goes to one anchor; the rocMLIR fusion reads the slices
inside the kernels of the readers. The reference is ONNX Runtime's CPU EP
running the convolutions as written.

The merge reads the filters, and every filter here is above the importer's
default 127-byte inline threshold. Run with
`--ep-option XLNX_model_clone_external_data_threshold=1073741824` (or the
`XLNX_ABI_2_0_CLONE_EXTERNAL_DATA_THRESHOLD` environment variable) to exercise
the merge: the tests then also check in the compiled IR that it happened.
Without it the same graphs check the unmerged path.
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
# arm ignores HIPDNN_EP_ROCMLIR and never runs the merge.
_ROCMLIR_BUILD_MARKER = b"rocMLIR kernel compilation failed"

_ONNX_TYPE = {np.float16: TensorProto.FLOAT16, np.float32: TensorProto.FLOAT}


def _conv(x, w, b, y, kernel):
    inputs = [x, w] + ([b] if b else [])
    return helper.make_node(
        "Conv", inputs, [y], kernel_shape=[kernel, kernel], pads=[kernel // 2] * 4
    )


def _activation(kind, x, y):
    if kind == "relu":
        return helper.make_node("Relu", [x], [y])
    if kind == "leaky":
        return helper.make_node("LeakyRelu", [x], [y], alpha=0.1)
    return helper.make_node("Identity", [x], [y])


def _make_model(dtype, cin, hw, reduce_channels, biases, activation, pool_branch):
    """An Inception-style block: one 1x1 Conv per entry of reduce_channels on
    the same input, each followed by the same activation and read by a 3x3
    Conv; the results are concatenated. biases[i] says whether reduction i
    has a bias. With pool_branch a further 1x1 Conv on the input goes
    straight to the Concat, so it is not merged."""
    rng = np.random.default_rng(71)
    onnx_type = _ONNX_TYPE[dtype]
    inits, nodes, outs = [], [], []

    def add_init(name, shape, scale=0.2):
        inits.append(
            numpy_helper.from_array(
                rng.uniform(-scale, scale, shape).astype(dtype), name=name
            )
        )
        return name

    out_channels = 0
    for i, (channels, bias) in enumerate(zip(reduce_channels, biases)):
        w = add_init(f"wr{i}", [channels, cin, 1, 1])
        b = add_init(f"br{i}", [channels]) if bias else None
        nodes.append(_conv("X", w, b, f"r{i}", 1))
        nodes.append(_activation(activation, f"r{i}", f"a{i}"))
        w3 = add_init(f"w3_{i}", [8, channels, 3, 3], 0.1)
        nodes.append(_conv(f"a{i}", w3, None, f"y{i}", 3))
        outs.append(f"y{i}")
        out_channels += 8
    if pool_branch:
        w = add_init("wp", [6, cin, 1, 1])
        nodes.append(_conv("X", w, None, "p", 1))
        nodes.append(_activation(activation, "p", "pa"))
        outs.append("pa")
        out_channels += 6
    nodes.append(helper.make_node("Concat", outs, ["Y"], axis=1))
    x_info = helper.make_tensor_value_info("X", onnx_type, [1, cin, hw, hw])
    y_info = helper.make_tensor_value_info("Y", onnx_type, [1, out_channels, hw, hw])
    return make_model_from_nodes(nodes, [x_info], [y_info], initializers=inits)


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
            "HIPDNN_EP_ROCMLIR would not run the merge"
        )


def _filters_are_inline(request) -> bool:
    """Whether this run makes the importer copy the filters into the IR."""
    values = [os.environ.get("XLNX_ABI_2_0_CLONE_EXTERNAL_DATA_THRESHOLD")]
    for option in request.config.getoption("--ep-option"):
        key, _, value = option.partition("=")
        if key == "XLNX_model_clone_external_data_threshold":
            values.append(value)
    # The largest filter here is a few kilobytes.
    return any(v and v.isdigit() and int(v) >= 1 << 16 for v in values)


def _read_dump(dump_dir: Path) -> str:
    dumps = sorted(dump_dir.glob("*.mlir"))
    if not dumps:
        pytest.fail("HIPDNN_EP_IR_DUMP_PATH produced no IR")
    return "\n".join(
        path.read_text(encoding="utf-8", errors="replace") for path in dumps
    )


@pytest.mark.parametrize("dtype", [np.float16, np.float32], ids=["f16", "f32"])
@pytest.mark.parametrize(
    "reduce_channels,biases,activation,pool_branch",
    [
        # Two reductions with a bias and a Relu, as in an Inception block,
        # next to a 1x1 branch that goes to the Concat and stays.
        ([24, 8], [True, True], "relu", True),
        # One reduction has no bias: it gets zeros in the merged bias.
        ([16, 12], [True, False], "relu", False),
        # Three reductions with a LeakyRelu.
        ([8, 16, 4], [False, False, False], "leaky", False),
        # No activation between the reduction and its reader.
        ([12, 20], [True, True], "none", False),
    ],
    ids=["inception", "one_bias", "three_leaky", "no_activation"],
)
def test_merge_parallel_convs(
    model_runner,
    monkeypatch,
    request,
    dtype,
    reduce_channels,
    biases,
    activation,
    pool_branch,
):
    _require_rocmlir_build(request)
    monkeypatch.setenv("HIPDNN_EP_ROCMLIR", "1")
    with tempfile.TemporaryDirectory(prefix="merge-convs-rocmlir-") as dump_dir:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(dump_dir) / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        model = _make_model(
            dtype, 32, 20, reduce_channels, biases, activation, pool_branch
        )
        x = np.random.default_rng(5).uniform(-1, 1, [1, 32, 20, 20]).astype(dtype)
        actual, expected = model_runner.run_sample(model, [x])
        ir = _read_dump(Path(dump_dir))
    # The tail dump starts after the rocMLIR fusion and holds each kernel as
    # a named binary. Each 3x3 reader takes its slice of the merged
    # convolution, and its kernel name lists the slice. The readers differ in
    # their input channels, so each is a kernel of its own.
    readers = set(re.findall(r"@(mlir_extract_slice_conv_\d+)\b", ir))
    if _filters_are_inline(request) and len(readers) < len(reduce_channels):
        pytest.fail(
            f"{len(readers)} kernels read a slice of a merged convolution, "
            f"expected {len(reduce_channels)}"
        )
    assert np.isfinite(actual[0]).all()
    tol = 3e-2 if dtype == np.float16 else 1e-4
    compare_outputs(actual, expected, atol=tol, rtol=tol)
