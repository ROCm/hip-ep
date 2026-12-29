#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""MatMul -> Softmax -> MatMul with rocMLIR forced on.

rocMLIR's attention matcher recognizes the reduce_max / sub / exp / reduce_sum
/ reciprocal / mul chain that HipToTosa expands a softmax into, but it does not
check the reduction axis, and rock.attention normalizes the last axis. A
softmax over any other axis must therefore never be merged with the gemms
around it. Both gemms take rocMLIR kernels here while the softmax stays a HIP
op, and the result matches ONNX Runtime's CPU EP for every axis.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper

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


def _require_rocmlir_build(request) -> None:
    dll = request.config.getoption("--ep-dll")
    if not dll or not _dll_contains(Path(dll), _ROCMLIR_BUILD_MARKER):
        pytest.skip(
            "EP was built without ENABLE_ROCMLIRTRITON; "
            "HIPDNN_EP_ROCMLIR would not run the rocMLIR fusion"
        )


def _make_attention_model(batch, heads, seq, dim, axis, seed):
    """Q @ K -> Softmax(axis) -> @ V, with K and V as fp16 initializers."""
    rng = np.random.default_rng(seed)
    k = rng.uniform(-0.5, 0.5, [batch, heads, dim, seq]).astype(np.float16)
    v = rng.uniform(-0.5, 0.5, [batch, heads, seq, dim]).astype(np.float16)
    k_init = helper.make_tensor("K", TensorProto.FLOAT16, k.shape, k.ravel())
    v_init = helper.make_tensor("V", TensorProto.FLOAT16, v.shape, v.ravel())
    nodes = [
        helper.make_node("MatMul", ["Q", "K"], ["S"]),
        helper.make_node("Softmax", ["S"], ["P"], axis=axis),
        helper.make_node("MatMul", ["P", "V"], ["Y"]),
    ]
    q_info = helper.make_tensor_value_info(
        "Q", TensorProto.FLOAT16, [batch, heads, seq, dim]
    )
    y_info = helper.make_tensor_value_info(
        "Y", TensorProto.FLOAT16, [batch, heads, seq, dim]
    )
    return make_model_from_nodes(
        nodes, [q_info], [y_info], initializers=[k_init, v_init], opset=17
    )


def _read_ir(dump_dir: Path) -> str:
    dumps = sorted(dump_dir.glob("*.mlir"))
    if not dumps:
        pytest.fail("HIPDNN_EP_IR_DUMP_PATH produced no IR")
    return "\n".join(
        path.read_text(encoding="utf-8", errors="replace") for path in dumps
    )


# Axis 3 is the last axis, the one rock.attention normalizes; it is the
# control. Axes 1 and 2 must not be merged into an attention kernel.
@pytest.mark.parametrize("axis", [1, 2, 3, -1])
def test_matmul_softmax_matmul_rocmlir(model_runner, monkeypatch, request, axis):
    _require_rocmlir_build(request)
    monkeypatch.setenv("HIPDNN_EP_ROCMLIR", "1")
    batch, heads, seq, dim = 2, 4, 64, 32
    with tempfile.TemporaryDirectory(prefix="softmax-rocmlir-") as dump_dir:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(dump_dir) / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        model = _make_attention_model(batch, heads, seq, dim, axis, seed=7)
        q = (
            np.random.default_rng(3)
            .uniform(-1, 1, [batch, heads, seq, dim])
            .astype(np.float16)
        )
        actual, expected = model_runner.run_sample(model, [q])
        ir = _read_ir(Path(dump_dir))
    if "hip.rocmlir" not in ir and "wrap_rocmlir" not in ir:
        pytest.fail("compiled IR never dispatched rocMLIR, so the gemms ran as HIP ops")
    if axis not in (3, -1):
        assert "hip.miopen.softmax" in ir and f"axis = {axis} : i64" in ir, (
            "the non-last-axis softmax is no longer a HIP op"
        )
        assert "softmax_matmul" not in ir, (
            "a non-last-axis softmax was merged into a rocMLIR attention kernel"
        )
    assert np.isfinite(actual[0]).all()
    compare_outputs(actual, expected, atol=2e-2, rtol=2e-2)
