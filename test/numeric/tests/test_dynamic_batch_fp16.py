#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Dynamic batch with opt-in fp16 compute: a run-time compile of a batch
between the buckets reads the precision from the recorded metadata
(specialization_precision), not from the session's environment. The first
cases pin the recorded behavior; the last checks a numeric tail of ops the
fp16 pass keeps in f32 (a LayerNorm chain), whose activations the run-time
compile must keep in f16 too — earlier a session without the env variable
made run-time compiles fall back to fp32 there."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes
from framework.ort_ep_backend import _parse_ep_options

# Same child as test_dynamic_batch.py.
_CHILD = r"""
import json, sys
import numpy as np
import onnxruntime as ort
model, ref, dll, name, options, config, shapes = json.loads(sys.argv[1])
ort.register_execution_provider_library(name, dll)
device = [d for d in ort.get_ep_devices() if d.ep_name == name]
so = ort.SessionOptions()
so.log_severity_level = 2
so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
for key, value in config.items():
    so.add_session_config_entry(key, value)
so.add_provider_for_devices(device, options)
sess = ort.InferenceSession(model, sess_options=so)
cpu = ort.InferenceSession(ref, providers=["CPUExecutionProvider"])
names = [i.name for i in sess.get_inputs()]
diffs = []
for i, shape in enumerate(shapes):
    per_input = shape if isinstance(shape[0], list) else [shape] * len(names)
    feed = {
        n: np.random.default_rng(i * 10 + k).standard_normal(sh).astype(np.float32)
        for k, (n, sh) in enumerate(zip(names, per_input))
    }
    got = sess.run(None, feed)
    want = cpu.run(None, feed)
    diffs.append(max(
        (float(np.abs(g - w).max()) if g.size else 0.0)
        if g.shape == w.shape
        else float("inf")
        for g, w in zip(got, want)))
print("RESULT " + json.dumps(diffs), flush=True)
"""

_COMPILED = re.compile(r"\[dynamic-batch\] compiled batch (\d+):")


def _pure_float_conv():
    """Plain f32 Conv without Q/DQ, as the fp16 pass converts it."""
    rng = np.random.default_rng(3)
    w = numpy_helper.from_array(
        rng.integers(-8, 8, [8, 8, 3, 3]).astype(np.float32), "w"
    )
    nodes = [
        helper.make_node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c"], ["y"]),
    ]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 8, 16, 16])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 8, 16, 16])],
        [w],
        opset=17,
    )


def _run(request, model_runner, model, shapes, env, config=None):
    dll = request.config.getoption("--ep-dll")
    if not dll:
        pytest.skip("--ep-dll not given")
    path = model_runner._next_subdir() / "model.onnx"
    path.write_bytes(model.SerializeToString())
    args = [
        str(path),
        str(path),
        dll,
        request.config.getoption("--ep-name"),
        _parse_ep_options(request.config.getoption("--ep-option")),
        config or {},
        shapes,
    ]
    child_env = dict(os.environ, HIPDNN_EP_TIMING="1", HIPDNN_EP_STRICT="1", **env)
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, json.dumps(args)],
        env=child_env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-2000:] + proc.stderr[-4000:]
    compiled = [int(b) for b in _COMPILED.findall(proc.stderr)]
    return json.loads(lines[0][7:]), compiled


@pytest.mark.usefixtures("rocmlir_flow")
def test_fp16_run_time_compile_of_unseen_batch(request, model_runner):
    """fp16 via the session env; buckets 1 and 4 at session creation, batch 3
    pads to 4. Batch 6 is compiled on first use: with the env still set the
    precision matches anyway, and without the env the compile keeps the
    recorded fp16 (the buckets were built with it)."""
    shapes = [[b, 8, 16, 16] for b in (1, 4, 3, 6, 6)]
    # With the env set at session creation AND compile time.
    diffs, compiled = _run(
        request,
        model_runner,
        _pure_float_conv(),
        shapes,
        {"HIPDNN_EP_COMPILE_BATCHES": "1,4", "HIPDNN_EP_ROCMLIR_PRECISION": "fp16"},
    )
    assert compiled == [1, 4, 6]
    assert max(diffs) <= 0.05 + 1e-6, diffs
