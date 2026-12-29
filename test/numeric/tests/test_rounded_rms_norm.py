#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A written-out RMSNormalization of an fp16 tensor: normalized in fp32,
rounded to fp16, then multiplied by a per-channel gain.

hip-fold-layer-norm turns a fully static one into hip.rms_norm. The gain runs
in fp16, or in fp32 between two more casts, which the kernel takes as an fp32
scale. The kernel rounds once, after the gain, where the separate ops round
the normalized value too, so the comparison allows two units in the last
place of fp16.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes

_F16, _F32 = TensorProto.FLOAT16, TensorProto.FLOAT


def _model(shape, gain, gain_type):
    width = shape[-1]
    dtype = np.float16 if gain_type == _F16 else np.float32
    nodes = [
        helper.make_node("Cast", ["x"], ["w"], to=_F32),
        helper.make_node("Pow", ["w", "two"], ["sq"]),
        helper.make_node("ReduceMean", ["sq", "axes"], ["m"], keepdims=1),
        helper.make_node("Add", ["m", "eps"], ["a"]),
        helper.make_node("Sqrt", ["a"], ["r"]),
        helper.make_node("Div", ["w", "r"], ["d"]),
        helper.make_node("Cast", ["d"], ["n"], to=_F16),
    ]
    if gain_type == _F16:
        nodes.append(helper.make_node("Mul", ["n", "gain"], ["y"]))
    else:
        nodes += [
            helper.make_node("Cast", ["n"], ["nw"], to=_F32),
            helper.make_node("Mul", ["nw", "gain"], ["yw"]),
            helper.make_node("Cast", ["yw"], ["y"], to=_F16),
        ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", _F16, shape)],
        [helper.make_tensor_value_info("y", _F16, shape)],
        initializers=[
            numpy_helper.from_array(np.array(2.0, np.float32), "two"),
            numpy_helper.from_array(np.array([-1], np.int64), "axes"),
            numpy_helper.from_array(np.array(1e-6, np.float32), "eps"),
            numpy_helper.from_array(gain.reshape(width).astype(dtype), "gain"),
        ],
        opset=18,
    )


@pytest.mark.parametrize("gain_type", [_F16, _F32], ids=["gain_f16", "gain_f32"])
# 128 and 256 take the one-wave-per-row kernel from 128 rows on.
@pytest.mark.parametrize(
    "shape",
    [[1, 100, 6, 128], [2, 40, 4, 256], [1, 50, 8, 64], [1, 5, 4, 128], [1, 60, 4, 97]],
    ids=lambda s: "x".join(map(str, s)),
)
def test_matches_separate_ops(model_runner, monkeypatch, shape, gain_type):
    rng = np.random.default_rng(29)
    # Rows of very different magnitude: the sum has to run in fp32.
    x = rng.normal(0, 1, shape) * 10.0 ** rng.uniform(-2, 2, [*shape[:-1], 1])
    gain = rng.uniform(0.5, 1.5, shape[-1])
    with tempfile.TemporaryDirectory(prefix="rounded-rms-") as dump_dir:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(dump_dir) / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        actual, expected = model_runner.run_sample(
            _model(shape, gain, gain_type), [x.astype(np.float16)]
        )
        dumps = list(Path(dump_dir).glob("*.mlir"))
        assert dumps, "no IR was dumped, so the fold was not checked"
        ir = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in dumps)
    assert "hip.rms_norm" in ir, "the chain was not folded"
    # Adjacent fp16 values of one sign are adjacent integers.
    got, ref = (
        np.asarray(a[0]).view(np.int16).astype(np.int32) for a in (actual, expected)
    )
    assert np.array_equal(got < 0, ref < 0)
    ulps = np.abs(got - ref)
    print(f"identical {np.mean(ulps == 0):.2%}, largest difference {ulps.max()} ulp")
    assert ulps.max() <= 2
