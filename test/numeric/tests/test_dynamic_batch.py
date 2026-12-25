#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Dynamic batch: max_dynamic_batch / compile_batches (rocMLIR flow).

A model with a dynamic batch normally compiles once with the batch unknown,
which keeps every convolution off rocMLIR. With the options set, the EP also
compiles one static copy per batch bucket. A batch between buckets runs padded
up to the next bucket when no op mixes samples, and gets its own compile
otherwise; a batch above the largest bucket is compiled on first use and kept.
A model with any other symbolic input dim (a sequence length) is left alone.

Each case runs in a child process with HIPDNN_EP_TIMING=1, which prints one
"[dynamic-batch] compiled batch N" line per compile, and checks every output
against ONNX Runtime's CPU EP.
"""

from __future__ import annotations

import hashlib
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

# Child: one session, the given input shapes in order, each compared with the
# CPU EP. Prints one JSON line with the max abs difference per run.
_CHILD = r"""
import json, sys
import numpy as np
import onnxruntime as ort
model, ref, dll, name, options, config, shapes = json.loads(sys.argv[1])
ort.register_execution_provider_library(name, dll)
device = [d for d in ort.get_ep_devices() if d.ep_name == name]
so = ort.SessionOptions()
so.log_severity_level = 2  # warnings: the tests read the EP's
so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
for key, value in config.items():
    so.add_session_config_entry(key, value)
so.add_provider_for_devices(device, options)
sess = ort.InferenceSession(model, sess_options=so)
cpu = ort.InferenceSession(ref, providers=["CPUExecutionProvider"])
names = [i.name for i in sess.get_inputs()]
diffs = []
for i, shape in enumerate(shapes):
    # One shape for every input, or one shape per input.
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
_THRESHOLD = re.compile(r"IRConverter external_data_threshold: (\d+)")


def _qdq_conv(tail: list | None = None, int4: bool = False, second: str | None = None):
    """[batch, 8, 16, 16] -> Q/DQ -> Conv 3x3 -> Relu -> Q/DQ (-> tail).
    `int4` stores the weights as INT4, which the IR converter always hands to
    the compiler by address of ORT memory. `second` adds an input x2, with that
    batch dim name, that is added to x first (named x2)."""
    s = numpy_helper.from_array(np.array(0.05, np.float32), "s")
    z = numpy_helper.from_array(np.array(0, np.int8), "z")
    rng = np.random.default_rng(3)
    wq = rng.integers(-8, 8, [8, 8, 3, 3]).astype(np.int8)
    w = numpy_helper.from_array(wq, "w")
    ws = numpy_helper.from_array(np.array(0.02, np.float32), "ws")
    if int4:
        w = helper.make_tensor("w", TensorProto.INT4, [8, 8, 3, 3], wq.ravel().tolist())
    nodes = [
        helper.make_node("QuantizeLinear", ["xa" if second else "x", "s", "z"], ["xq"]),
        helper.make_node("DequantizeLinear", ["xq", "s", "z"], ["xd"]),
        helper.make_node(
            "DequantizeLinear", ["w", "ws"] + ([] if int4 else ["z"]), ["wd"]
        ),
        helper.make_node("Conv", ["xd", "wd"], ["c"], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c"], ["r"]),
        helper.make_node("QuantizeLinear", ["r", "s", "z"], ["rq"]),
        helper.make_node(
            "DequantizeLinear", ["rq", "s", "z"], ["y" if not tail else "t"]
        ),
    ] + (tail or [])
    inputs = [
        helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 8, 16, 16])
    ]
    if second:
        nodes.insert(0, helper.make_node("Add", ["x", "x2"], ["xa"]))
        inputs.append(
            helper.make_tensor_value_info("x2", TensorProto.FLOAT, [second, 8, 16, 16])
        )
    return make_model_from_nodes(
        nodes,
        inputs,
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 8, 16, 16])],
        [s, z, w, ws],
        opset=21 if int4 else 17,
    )


def _run(
    request, model_runner, model, shapes, env, config=None, session_model=None, log=None
):
    """Run `shapes` through one EP session of `model` (or of `session_model`,
    an EPContext model made from it) in a child process. Returns the max abs
    difference from the CPU EP per run and the batches compiled; the child's
    stderr is appended to `log` when given."""
    dll = request.config.getoption("--ep-dll")
    if not dll:
        pytest.skip("--ep-dll not given")
    path = model_runner._next_subdir() / "model.onnx"
    path.write_bytes(model.SerializeToString())
    args = [
        str(session_model or path),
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
    if log is not None:
        log.append(proc.stderr)
    return json.loads(lines[0][7:]), compiled


@pytest.mark.usefixtures("rocmlir_flow")
def test_buckets_pad_and_compile_above_max(request, model_runner):
    """Buckets 1 and 4 at session creation; 3 and 2 pad to 4; 6 is compiled
    on its first run and reused on its second."""
    shapes = [[b, 8, 16, 16] for b in (1, 4, 3, 2, 6, 6, 1)]
    diffs, compiled = _run(
        request,
        model_runner,
        _qdq_conv(),
        shapes,
        {"HIPDNN_EP_COMPILE_BATCHES": "1,4"},
    )
    assert compiled == [1, 4, 6]
    assert max(diffs) <= 0.05 + 1e-6, diffs  # at most one quantization step


@pytest.mark.usefixtures("rocmlir_flow")
def test_max_dynamic_batch_power_of_two(request, model_runner):
    """max_dynamic_batch=3 compiles 1, 2 and 4; batch 3 pads to 4."""
    shapes = [[b, 8, 16, 16] for b in (3, 1, 2, 4)]
    log: list[str] = []
    diffs, compiled = _run(
        request,
        model_runner,
        _qdq_conv(),
        shapes,
        {"HIPDNN_EP_MAX_DYNAMIC_BATCH": "3", "MORPHIZEN_DEBUG_MORPHIZEN_EP": "2"},
        log=log,
    )
    assert compiled == [1, 2, 4]
    assert max(diffs) <= 0.05 + 1e-6, diffs
    # The weights are copied into the IR (the run-time compiles read them).
    assert _THRESHOLD.findall(log[0]) == [str(2**64 - 1)], log[0][-2000:]


@pytest.mark.usefixtures("rocmlir_flow")
@pytest.mark.parametrize("value", ["abc", "0", "-4", str(2**62)])
def test_unusable_max_dynamic_batch_changes_nothing(request, model_runner, value):
    """One parse rule for the weight copy and the compiles: a max_dynamic_batch
    that is not an integer in [0, 65536] (or is 0) is ignored by both, so
    nothing is compiled and the weights are not copied (it used to copy them
    and compile nothing, and 2**62 doubled a counter to 0 forever)."""
    log: list[str] = []
    diffs, compiled = _run(
        request,
        model_runner,
        _qdq_conv(),
        [[3, 8, 16, 16]],
        {"HIPDNN_EP_MAX_DYNAMIC_BATCH": value, "MORPHIZEN_DEBUG_MORPHIZEN_EP": "2"},
        log=log,
    )
    assert compiled == []
    assert _THRESHOLD.findall(log[0]) == ["127"], log[0][-2000:]
    assert max(diffs) <= 0.05 + 1e-6, diffs


@pytest.mark.usefixtures("rocmlir_flow")
def test_int4_weights_are_not_compiled_at_run_time(request, model_runner):
    """INT4 initializers reach the compiler by address of ORT memory, which ORT
    frees once the session is built: a run-time compile of batch 6 would read
    freed memory (it did: results off by up to 32). The model keeps its
    buckets, pads 3 to 4, and runs 6 on the generic artifact."""
    shapes = [[b, 8, 16, 16] for b in (3, 1, 4, 6)]
    diffs, compiled = _run(
        request,
        model_runner,
        _qdq_conv(int4=True),
        shapes,
        {"HIPDNN_EP_COMPILE_BATCHES": "1,4"},
    )
    assert compiled == [1, 4]
    assert max(diffs) <= 0.05 + 1e-6, diffs


@pytest.mark.usefixtures("rocmlir_flow")
def test_batch_mixing_model_is_not_padded(request, model_runner):
    """Subtracting the mean over the batch mixes samples, so padding batch 3
    to 4 would change every row: batch 3 gets its own compile instead."""
    tail = [
        helper.make_node("ReduceMean", ["t"], ["m"], axes=[0], keepdims=1),
        helper.make_node("Sub", ["t", "m"], ["y"]),
    ]
    shapes = [[b, 8, 16, 16] for b in (3, 4)]
    diffs, compiled = _run(
        request,
        model_runner,
        _qdq_conv(tail),
        shapes,
        {"HIPDNN_EP_COMPILE_BATCHES": "1,4"},
    )
    assert compiled == [1, 4, 3]
    assert max(diffs) <= 0.05 + 1e-6, diffs  # one quantization step


@pytest.mark.usefixtures("rocmlir_flow")
def test_runtime_compiles_are_capped(request, model_runner):
    """Every batch of a model that cannot be padded is compiled when it first
    runs, taking seconds with the session locked and keeping a copy of the
    weights. After 4 of them the next new batches run the generic artifact,
    still correct, with one warning each."""
    tail = [
        helper.make_node("ReduceMean", ["t"], ["m"], axes=[0], keepdims=1),
        helper.make_node("Sub", ["t", "m"], ["y"]),
    ]
    log: list[str] = []
    diffs, compiled = _run(
        request,
        model_runner,
        _qdq_conv(tail),
        [[b, 8, 16, 16] for b in (3, 5, 6, 7, 8, 9, 3, 8)],
        {"HIPDNN_EP_COMPILE_BATCHES": "1,4"},
        log=log,
    )
    assert compiled == [1, 4, 3, 5, 6, 7]
    notes = "\n".join(ln for ln in log[0].splitlines() if "dynamic batch" in ln)
    assert notes.count("compiles at run time is reached") == 2, notes  # 8, 9
    assert max(diffs) <= 0.05 + 1e-6, diffs


@pytest.mark.usefixtures("rocmlir_flow")
def test_sequence_dim_is_not_specialized(request, model_runner):
    """Batch plus a symbolic sequence length, as an LLM has: the options must
    change nothing, so no batch is ever compiled."""
    w = numpy_helper.from_array(
        np.random.default_rng(5).standard_normal([16, 16]).astype(np.float32), "w"
    )
    model = make_model_from_nodes(
        [
            helper.make_node("MatMul", ["x", "w"], ["m"]),
            helper.make_node("Relu", ["m"], ["y"]),
        ],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", "seq", 16])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", "seq", 16])],
        [w],
    )
    log: list[str] = []
    diffs, compiled = _run(
        request,
        model_runner,
        model,
        [[2, 5, 16], [3, 7, 16]],
        {"HIPDNN_EP_MAX_DYNAMIC_BATCH": "4", "MORPHIZEN_DEBUG_MORPHIZEN_EP": "2"},
        log=log,
    )
    assert compiled == []
    assert max(diffs) <= 1e-3, diffs
    # A refused model must not get the weight copy (an LLM would inline GBs of
    # weights): the converter keeps its default threshold.
    assert _THRESHOLD.findall(log[0]) == ["127"], log[0][-2000:]


@pytest.mark.usefixtures("rocmlir_flow")
def test_off_by_default(request, model_runner):
    """Without the options the model compiles once for its dynamic shapes."""
    env = {k: "" for k in ("HIPDNN_EP_MAX_DYNAMIC_BATCH", "HIPDNN_EP_COMPILE_BATCHES")}
    diffs, compiled = _run(request, model_runner, _qdq_conv(), [[2, 8, 16, 16]], env)
    assert compiled == []
    assert max(diffs) <= 0.05 + 1e-6, diffs


@pytest.mark.usefixtures("rocmlir_flow")
def test_epcontext_keeps_buckets(request, model_runner, tmp_path):
    """An EPContext model carries every bucket: a fresh process loads it
    without compiling, and still pads batch 3 to the stored bucket 4."""
    ctx = tmp_path / "model_ctx.onnx"
    _, compiled = _run(
        request,
        model_runner,
        _qdq_conv(),
        [[1, 8, 16, 16]],
        {"HIPDNN_EP_COMPILE_BATCHES": "1,4"},
        config={"ep.context_enable": "1", "ep.context_file_path": str(ctx)},
    )
    assert compiled == [1, 4]
    assert ctx.exists()
    diffs, compiled = _run(
        request,
        model_runner,
        _qdq_conv(),
        [[b, 8, 16, 16] for b in (1, 3, 4)],
        {},
        session_model=ctx,
    )
    assert compiled == []
    assert max(diffs) <= 0.05 + 1e-6, diffs


@pytest.mark.usefixtures("rocmlir_flow")
def test_two_batch_inputs(request, model_runner):
    """Both inputs carry the batch. Agreeing batches use the buckets (each
    bucket compile fixes dim 0 of both inputs) and pad both; inputs that
    disagree (batch 1 broadcast against 4) run the generic artifact, correct,
    and the warning lists each input's batch rather than "batch -1"."""
    diffs, compiled = _run(
        request,
        model_runner,
        _qdq_conv(second="batch"),
        [[b, 8, 16, 16] for b in (1, 3, 4)],
        {"HIPDNN_EP_COMPILE_BATCHES": "1,4"},
    )
    assert compiled == [1, 4]
    assert max(diffs) <= 0.05 + 1e-6, diffs

    log: list[str] = []
    diffs, compiled = _run(
        request,
        model_runner,
        _qdq_conv(second="other"),
        [[[1, 8, 16, 16], [4, 8, 16, 16]], [[4, 8, 16, 16], [4, 8, 16, 16]]],
        {"HIPDNN_EP_COMPILE_BATCHES": "1,4"},
        log=log,
    )
    assert compiled == [1, 4]
    assert "disagree on the batch (x=1, x2=4)" in log[0], log[0][-2000:]
    assert "batch -1" not in log[0]
    assert max(diffs) <= 0.05 + 1e-6, diffs


@pytest.mark.usefixtures("rocmlir_flow")
def test_batch_zero_gives_empty_outputs(request, model_runner):
    """Batch 0 is never specialized or padded and has nothing to compute (the
    generic kernels reject an empty buffer): a model whose ops keep samples
    apart and whose output dims are otherwise static returns the empty output
    ONNX Runtime's CPU EP returns, without compiling a batch for it."""
    log: list[str] = []
    diffs, compiled = _run(
        request,
        model_runner,
        _qdq_conv(),
        [[0, 8, 16, 16], [2, 8, 16, 16], [0, 8, 16, 16]],
        {"HIPDNN_EP_COMPILE_BATCHES": "1,4"},
        log=log,
    )
    assert compiled == [1, 4]
    assert "batch 0" not in log[0]
    assert diffs[0] == diffs[2] == 0.0
    assert max(diffs) <= 0.05 + 1e-6, diffs


@pytest.mark.usefixtures("rocmlir_flow")
def test_epcontext_reload_then_batch_above_max(request, model_runner, tmp_path):
    """A model reloaded from EPContext still compiles a batch above its
    largest bucket on first use (the kept bytecode and the recorded rocMLIR
    settings travel with it), and a session that asks for other buckets than
    the model holds is told."""
    ctx = tmp_path / "model_ctx.onnx"
    _run(
        request,
        model_runner,
        _qdq_conv(),
        [[1, 8, 16, 16]],
        {"HIPDNN_EP_COMPILE_BATCHES": "1,4"},
        config={"ep.context_enable": "1", "ep.context_file_path": str(ctx)},
    )
    log: list[str] = []
    diffs, compiled = _run(
        request,
        model_runner,
        _qdq_conv(),
        [[b, 8, 16, 16] for b in (6, 3, 6)],
        {"HIPDNN_EP_COMPILE_BATCHES": "1,8"},
        session_model=ctx,
        log=log,
    )
    assert compiled == [6]
    assert "asks for buckets 1,8 but the compiled model holds 1,4" in log[0]
    assert max(diffs) <= 0.05 + 1e-6, diffs


@pytest.mark.usefixtures("rocmlir_flow")
def test_epcontext_generic_reloaded_with_buckets_warns(request, model_runner, tmp_path):
    """An EPContext exported with dynamic batching disabled has no buckets:
    reloading it with compile_batches warns clearly and runs the generic
    artifact with correct results."""
    ctx = tmp_path / "model_generic_ctx.onnx"
    off = {
        "HIPDNN_EP_MAX_DYNAMIC_BATCH": "",
        "HIPDNN_EP_COMPILE_BATCHES": "",
    }
    _, compiled = _run(
        request,
        model_runner,
        _qdq_conv(),
        [[1, 8, 16, 16]],
        off,
        config={"ep.context_enable": "1", "ep.context_file_path": str(ctx)},
    )
    assert compiled == []
    assert ctx.exists()
    log: list[str] = []
    diffs, compiled = _run(
        request,
        model_runner,
        _qdq_conv(),
        [[b, 8, 16, 16] for b in (1, 3, 4)],
        {
            "HIPDNN_EP_MAX_DYNAMIC_BATCH": "",
            "HIPDNN_EP_COMPILE_BATCHES": "1,4",
        },
        session_model=ctx,
        log=log,
    )
    assert compiled == []
    assert (
        "asks for buckets 1,4 but the compiled model holds none; "
        "running the generic artifact" in log[0]
    ), log[0][-2000:]
    assert max(diffs) <= 0.05 + 1e-6, diffs


@pytest.mark.usefixtures("rocmlir_flow")
def test_epcontext_external_archive_uncached_batch(request, model_runner, tmp_path):
    """Exporting with ep.context_embed_mode=0 keeps the external archive intact
    and allows compiling uncached batches both before and after reloading the
    EPContext against a read-only archive."""
    ctx = tmp_path / "model_ext_ctx.onnx"
    diffs_before, compiled_before = _run(
        request,
        model_runner,
        _qdq_conv(),
        [[1, 8, 16, 16], [6, 8, 16, 16]],
        {"HIPDNN_EP_COMPILE_BATCHES": "1,4"},
        config={
            "ep.context_enable": "1",
            "ep.context_embed_mode": "0",
            "ep.context_file_path": str(ctx),
        },
    )
    assert compiled_before == [1, 4, 6]
    assert max(diffs_before) <= 0.05 + 1e-6, diffs_before
    assert ctx.exists()

    archives = [p for p in tmp_path.iterdir() if p != ctx and p.is_file()]
    assert archives, f"expected external archive next to {ctx}"
    before_hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in archives}
    for p in archives:
        p.chmod(0o444)
    try:
        diffs_after, compiled_after = _run(
            request,
            model_runner,
            _qdq_conv(),
            [[6, 8, 16, 16]],
            {"HIPDNN_EP_COMPILE_BATCHES": "1,4"},
            session_model=ctx,
        )
        assert compiled_after == [6]
        assert max(diffs_after) <= 0.05 + 1e-6, diffs_after
        for p, digest in before_hashes.items():
            assert hashlib.sha256(p.read_bytes()).hexdigest() == digest
    finally:
        for p in archives:
            p.chmod(0o644)
