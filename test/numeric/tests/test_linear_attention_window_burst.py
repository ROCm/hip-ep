#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Windowed LinearAttention bursts.

A windowed call of up to HIPDNN_EP_LA_BURST_MAX_TOKENS tokens runs one
register-resident launch that stores the state after every retained token in
its window slot and rounds the carried state to the element type after every
token. Each case runs twice in separate processes, because the runtime latches
its environment flags on first use:

* burst: the default path, with HIPDNN_EP_DEBUG=1 to confirm from the runtime
  log that the windowed burst kernel served the call (or that it declined);
* per-token: HIPDNN_EP_LA_BURST_MAX_TOKENS=0, the copy plus single-token
  decode loop that windowed calls used before.

Outputs and the whole present window must be bit-identical between the two,
and both must match a NumPy reference of the update rules that rounds the
state after every token. Past windows carry noise in every slot except the
last, and bound present windows start as noise, so stale reads or missing
writes show up in the comparison.
"""

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from framework.onnx_utils import make_model_from_nodes

NUMERIC_ROOT = Path(__file__).resolve().parents[1]
BURST_LOG = "[linear_attention] windowed burst kernel"
RULES = ("linear", "gated", "delta", "gated_delta")


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    seq_len: int
    window: int
    q_heads: int
    kv_heads: int
    k_heads: int
    d_k: int
    d_v: int
    batch: int = 1
    rule: str = "gated_delta"
    decay_per_key_dim: bool = False
    beta_per_head: bool = True
    past: bool = True
    dtype: str = "float16"
    scale: float = 1.0
    # plain: session.run; separate: past and a noise-filled present bound to
    # distinct device buffers; shared: past and present bound to one buffer.
    binding: str = "plain"
    burst: bool = True


def _qwen27b(name, seq_len, **kwargs):
    return Case(name, seq_len, 8, 16, 48, 16, 128, 128, **kwargs)


def _qwen35b(name, seq_len, **kwargs):
    return Case(name, seq_len, 8, 16, 32, 16, 128, 128, **kwargs)


def _small(name, seq_len, window=8, **kwargs):
    return Case(name, seq_len, window, 2, 4, 2, 32, 32, **kwargs)


CASES = [
    *[_qwen27b(f"qwen27b_t{t}", t) for t in (1, 2, 5, 7, 8, 12, 16)],
    _qwen27b("qwen27b_t7_separate", 7, binding="separate"),
    _qwen27b("qwen27b_t7_shared", 7, binding="shared"),
    _qwen27b("qwen27b_t12_shared", 12, binding="shared"),
    _qwen35b("qwen35b_t1", 1),
    _qwen35b("qwen35b_t7", 7),
    _qwen35b("qwen35b_t7_shared", 7, binding="shared"),
    *[_small(f"rule_{rule}_t3", 3, window=4, batch=2, rule=rule) for rule in RULES],
    *[
        _small(
            f"rule_{rule}_t6_shared", 6, window=4, batch=2, rule=rule, binding="shared"
        )
        for rule in RULES
    ],
    Case("decay_per_key_dim_t7", 7, 8, 2, 4, 2, 64, 64, decay_per_key_dim=True),
    Case("beta_shared_t7", 7, 8, 2, 4, 2, 64, 64, beta_per_head=False),
    Case("grouped_query_t7_default_scale", 7, 8, 8, 2, 2, 64, 32, scale=0.0),
    _small("no_past_t7", 7, past=False),
    _small("no_past_t7_separate", 7, past=False, binding="separate"),
    Case("float32_t5", 5, 8, 2, 4, 2, 32, 64, dtype="float32"),
    Case("float32_t5_shared", 5, 8, 2, 4, 2, 32, 64, dtype="float32", binding="shared"),
    # Declined by the burst kernel: d_v is not a multiple of its column tile,
    # and 17 tokens exceed the default burst limit.
    Case("narrow_heads_t3", 3, 4, 1, 1, 1, 8, 8, burst=False),
    _small("long_t17", 17, burst=False),
]
CASES_BY_NAME = {case.name: case for case in CASES}


def _tensor_type(case):
    return TensorProto.FLOAT16 if case.dtype == "float16" else TensorProto.FLOAT


def _out_heads(case):
    return max(case.q_heads, case.kv_heads)


def _decay_dim(case):
    return case.kv_heads * case.d_k if case.decay_per_key_dim else case.kv_heads


def _beta_dim(case):
    return case.kv_heads if case.beta_per_head else 1


def _window_shape(case):
    return [case.window, case.batch, case.kv_heads, case.d_k, case.d_v]


def _make_model(case):
    tp = _tensor_type(case)
    b, t = case.batch, case.seq_len

    def value(name, shape):
        return helper.make_tensor_value_info(name, tp, shape)

    inputs = [
        value("query", [b, t, case.q_heads * case.d_k]),
        value("key", [b, t, case.k_heads * case.d_k]),
        value("value", [b, t, case.kv_heads * case.d_v]),
        value("past_state", _window_shape(case)),
        value("decay", [b, t, _decay_dim(case)]),
        value("beta", [b, t, _beta_dim(case)]),
    ]
    node_inputs = ["query", "key", "value", "past_state", "decay", "beta"]
    if not case.past:
        node_inputs[3] = ""
        del inputs[3]
    node = helper.make_node(
        "LinearAttention",
        node_inputs,
        ["output", "present_state"],
        domain="com.microsoft",
        q_num_heads=case.q_heads,
        kv_num_heads=case.kv_heads,
        scale=case.scale,
        state_window=case.window,
        update_rule=case.rule,
    )
    model = make_model_from_nodes(
        [node],
        inputs,
        [
            value("output", [b, t, _out_heads(case) * case.d_v]),
            value("present_state", _window_shape(case)),
        ],
        opset=17,
        extra_opsets=[helper.make_opsetid("com.microsoft", 1)],
    )
    model.ir_version = min(model.ir_version, 13)
    return model


def _unit_heads(rng, b, t, heads, dim):
    x = rng.standard_normal((b, t, heads, dim))
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _make_inputs(case, seed):
    """Inputs at the magnitudes of an L2-normalized gated-delta layer."""
    rng = np.random.default_rng(seed)
    dt = np.dtype(case.dtype)
    b, t = case.batch, case.seq_len
    feeds = {
        "query": _unit_heads(rng, b, t, case.q_heads, case.d_k).reshape(b, t, -1),
        "key": _unit_heads(rng, b, t, case.k_heads, case.d_k).reshape(b, t, -1),
        "value": rng.standard_normal((b, t, case.kv_heads * case.d_v)) * 0.5,
        "decay": rng.uniform(-1.0, 0.0, (b, t, _decay_dim(case))),
        "beta": rng.uniform(0.0, 1.0, (b, t, _beta_dim(case))),
    }
    if case.past:
        # Only the last past slot is a valid state; the others must never be read.
        past = rng.standard_normal(_window_shape(case))
        past[-1] *= 0.2
        feeds["past_state"] = past
    feeds = {name: array.astype(dt) for name, array in feeds.items()}
    present_noise = rng.standard_normal(_window_shape(case)).astype(dt)
    return feeds, present_noise


def _reference(case, feeds):
    """Update rules in float64, rounding the state to the element type per token."""
    dt = np.dtype(case.dtype)
    b, t, w = case.batch, case.seq_len, case.window
    hq, hkv, nk, dk, dv = case.q_heads, case.kv_heads, case.k_heads, case.d_k, case.d_v
    scale = case.scale if case.scale != 0.0 else 1.0 / np.sqrt(dk)
    f = {name: array.astype(np.float64) for name, array in feeds.items()}

    state = np.zeros((b, hkv, dk, dv))
    if case.past:
        state = f["past_state"][-1].copy()
    k_head = np.arange(hkv) * nk // hkv
    if hq >= hkv:
        group = hq // hkv
        out_state_head = np.arange(hq) // group
        out_q_head = np.arange(hq)
    else:
        out_state_head = np.arange(hkv)
        out_q_head = np.arange(hkv) * hq // hkv

    output = np.zeros((b, t, _out_heads(case), dv))
    window = np.zeros((w, b, hkv, dk, dv))
    gated = case.rule in ("gated", "gated_delta")
    delta = case.rule in ("delta", "gated_delta")
    for step in range(t):
        k = f["key"][:, step].reshape(b, nk, dk)[:, k_head]
        v = f["value"][:, step].reshape(b, hkv, dv)
        q = f["query"][:, step].reshape(b, hq, dk)
        decay = f["decay"][:, step]
        if case.decay_per_key_dim:
            a = np.exp(decay.reshape(b, hkv, dk))[..., None]
        else:
            a = np.exp(decay.reshape(b, hkv))[..., None, None]
        decayed = a * state if gated else state
        update = v[:, :, None, :]
        if delta:
            beta = f["beta"][:, step]
            beta = beta if case.beta_per_head else np.repeat(beta, hkv, axis=1)
            predicted = np.einsum("bgi,bgij->bgj", k, decayed)
            update = beta[:, :, None, None] * (v - predicted)[:, :, None, :]
        new_state = decayed + k[..., None] * update
        output[:, step] = scale * np.einsum(
            "bhi,bhij->bhj", q[:, out_q_head], new_state[:, out_state_head]
        )
        state = new_state.astype(dt).astype(np.float64)
        slot = w - t + step
        if slot >= 0:
            window[slot] = state
    return output.reshape(b, t, -1).astype(dt), window.astype(dt)


def _bits(array):
    return array.view(np.uint16 if array.dtype == np.float16 else np.uint32)


# --------------------------------------------------------------------------
# Worker: runs every case in one process and saves the results.
# --------------------------------------------------------------------------


def _worker(work_dir, ep_name, ep_dll, options):
    import onnxruntime as ort

    from framework.ort_ep_backend import OrtEpBackend

    backend = OrtEpBackend(ep_name, ep_dll, options)

    def gpu(array):
        return ort.OrtValue.ortvalue_from_numpy(
            array, device_type="gpu", vendor_id=0x1002
        )

    for case in CASES:
        case_dir = work_dir / case.name
        data = np.load(case_dir / "inputs.npz")
        feeds = {name: data[name] for name in data.files if name != "present_noise"}
        print(f"=== case {case.name}", file=sys.stderr, flush=True)
        session = backend.create_session(str(case_dir / "model.onnx"))
        if case.binding == "plain":
            output, present = session.run(None, feeds)
        else:
            binding = session.io_binding()
            for name, array in feeds.items():
                if name != "past_state":
                    binding.bind_cpu_input(name, array)
            if case.binding == "shared":
                buffer = gpu(feeds["past_state"])
                binding.bind_ortvalue_input("past_state", buffer)
            else:
                if case.past:
                    binding.bind_ortvalue_input("past_state", gpu(feeds["past_state"]))
                buffer = gpu(data["present_noise"])
            binding.bind_output("output", "cpu")
            binding.bind_ortvalue_output("present_state", buffer)
            session.run_with_iobinding(binding)
            binding.synchronize_outputs()
            output, present = binding.copy_outputs_to_cpu()
        print(f"=== done {case.name}", file=sys.stderr, flush=True)
        np.savez(
            case_dir / f"{os.environ['LA_WINDOW_WORKER_MODE']}.npz",
            output=output,
            present=present,
        )
        del session


def _run_worker(work_dir, backend, mode):
    env = dict(os.environ)
    env.pop("HIPDNN_EP_LA_BURST_MAX_TOKENS", None)
    env.pop("HIPDNN_EP_LA_COLS", None)
    env.pop("HIPDNN_EP_LA_COLS_ISLICE", None)
    env["LA_WINDOW_WORKER_MODE"] = mode
    if mode == "burst":
        env["HIPDNN_EP_DEBUG"] = "1"
    else:
        env.pop("HIPDNN_EP_DEBUG", None)
        env["HIPDNN_EP_LA_BURST_MAX_TOKENS"] = "0"
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(NUMERIC_ROOT), env.get("PYTHONPATH")])
    )
    config = {
        "work_dir": str(work_dir),
        "ep_name": backend._ep_name,
        "ep_dll": str(backend._ep_dll),
        "options": backend._provider_options,
    }
    result = subprocess.run(
        [sys.executable, __file__, json.dumps(config)],
        cwd=NUMERIC_ROOT,
        env=env,
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    (work_dir / f"{mode}.log").write_text(result.stdout + result.stderr)
    if result.returncode != 0:
        tail = "\n".join((result.stdout + result.stderr).splitlines()[-40:])
        pytest.fail(f"{mode} worker failed ({result.returncode}):\n{tail}")
    return result.stderr


def _burst_calls(log):
    calls, current = {}, None
    for line in log.splitlines():
        if line.startswith("=== case "):
            current = line[len("=== case ") :].strip()
            calls[current] = 0
        elif line.startswith("=== done "):
            current = None
        elif current is not None and BURST_LOG in line:
            calls[current] += 1
    return calls


@pytest.fixture(scope="module")
def window_runs(_model_runner_session, tmp_path_factory):
    backend = _model_runner_session.backend
    if not hasattr(backend, "create_session"):
        pytest.skip("requires the ORT EP backend")
    work_dir = tmp_path_factory.mktemp("la_window_burst")
    for seed, case in enumerate(CASES):
        case_dir = work_dir / case.name
        case_dir.mkdir()
        onnx.save_model(_make_model(case), case_dir / "model.onnx")
        feeds, present_noise = _make_inputs(case, 0xB0057 + seed)
        np.savez(case_dir / "inputs.npz", present_noise=present_noise, **feeds)
    burst_log = _run_worker(work_dir, backend, "burst")
    _run_worker(work_dir, backend, "per_token")
    return work_dir, _burst_calls(burst_log)


def _load(work_dir, case, mode):
    data = np.load(work_dir / case.name / f"{mode}.npz")
    return data["output"], data["present"]


@pytest.mark.parametrize("name", list(CASES_BY_NAME))
class TestLinearAttentionWindowBurst:
    def test_burst_path_selection(self, window_runs, name):
        """The runtime log shows the kernel each case is meant to exercise."""
        case = CASES_BY_NAME[name]
        _, calls = window_runs
        assert name in calls, f"{name} did not run"
        assert calls[name] == (1 if case.burst else 0), (
            f"expected {'one' if case.burst else 'no'} windowed burst launch, "
            f"saw {calls[name]}"
        )

    def test_bit_identical_to_per_token_path(self, window_runs, name):
        case = CASES_BY_NAME[name]
        work_dir, _ = window_runs
        burst_output, burst_window = _load(work_dir, case, "burst")
        token_output, token_window = _load(work_dir, case, "per_token")
        np.testing.assert_array_equal(_bits(burst_output), _bits(token_output))
        for slot in range(case.window):
            np.testing.assert_array_equal(
                _bits(burst_window[slot]),
                _bits(token_window[slot]),
                err_msg=f"window slot {slot}",
            )

    def test_matches_reference(self, window_runs, name):
        case = CASES_BY_NAME[name]
        work_dir, _ = window_runs
        data = np.load(work_dir / case.name / "inputs.npz")
        feeds = {n: data[n] for n in data.files if n != "present_noise"}
        expected_output, expected_window = _reference(case, feeds)
        output, window = _load(work_dir, case, "burst")
        tol = (
            {"atol": 4e-3, "rtol": 4e-3}
            if case.dtype == "float16"
            else {"atol": 1e-5, "rtol": 1e-5}
        )
        np.testing.assert_allclose(output, expected_output, **tol, err_msg="output")
        unwritten = max(case.window - case.seq_len, 0)
        assert not np.any(_bits(window[:unwritten])), "unwritten slots must be zero"
        for slot in range(unwritten, case.window):
            np.testing.assert_allclose(
                window[slot],
                expected_window[slot],
                **tol,
                err_msg=f"window slot {slot}",
            )


if __name__ == "__main__":
    _config = json.loads(sys.argv[1])
    _worker(
        Path(_config["work_dir"]),
        _config["ep_name"],
        _config["ep_dll"],
        _config["options"],
    )
