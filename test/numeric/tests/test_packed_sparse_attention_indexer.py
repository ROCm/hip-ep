#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Tests for com.microsoft PackedSparseAttentionIndexer (policy_mode=qsa).

ORT CPU has no PackedSparseAttentionIndexer kernel, so the reference is a NumPy
port of the documented semantics. Every step of a multi-step case feeds the
state the GPU produced into both the GPU and the reference, so each step is
checked on its own and the state accumulation is exercised end to end.

Prepared block keys are rounded to the tensor dtype once, so new state rows
may differ from the reference by one rounding step; rows carried over from the
past state, the pending raw keys and the lengths must match exactly. Selection
follows the dense indexer test: blocks whose reference scores differ by at
most _TIE_RTOL may come out in either order, everything else must match.
"""

import numpy as np
import pytest
from onnx import TensorProto as TP
from onnx import helper

from framework.onnx_utils import make_model_from_nodes

_OPSETS = dict(opset=22, extra_opsets=[helper.make_opsetid("com.microsoft", 1)])
_D = 128
_TIE_RTOL = 1e-5


def _make_model(N, R, rank3, packed_key, dtype, ratio, budget, C, epsilon, scale):
    elem = TP.FLOAT16 if dtype == np.float16 else TP.FLOAT
    attrs = dict(
        policy_mode="qsa", compress_ratio=ratio, token_budget=budget, state_capacity=C
    )
    if epsilon is not None:
        attrs["epsilon"] = epsilon
    if scale is not None:
        attrs["scale"] = scale
    node = helper.make_node(
        "PackedSparseAttentionIndexer",
        [
            "query",
            "" if packed_key else "key",
            "query_norm_weight",
            "key_norm_weight",
            "cos_cache",
            "sin_cache",
            "cumulative_sequence_lengths",
            "past_sequence_lengths",
            "",
            "",
            "",
            "",
            "past_key_state",
            "past_kv_buffer",
            "",
            "past_state_lengths",
        ],
        [
            "selected_indices",
            "selected_counts",
            "present_key_state",
            "present_kv_buffer",
            "",
            "present_state_lengths",
        ],
        domain="com.microsoft",
        **attrs,
    )
    width = (N + 1) * _D if packed_key else N * _D
    cache = ["B", "X", R] if rank3 else ["X", R]
    inputs = [helper.make_tensor_value_info("query", elem, ["T", width])]
    if not packed_key:
        inputs.append(helper.make_tensor_value_info("key", elem, ["T", _D]))
    inputs += [
        helper.make_tensor_value_info("query_norm_weight", elem, [_D]),
        helper.make_tensor_value_info("key_norm_weight", elem, [_D]),
        helper.make_tensor_value_info("cos_cache", elem, cache),
        helper.make_tensor_value_info("sin_cache", elem, cache),
        helper.make_tensor_value_info("cumulative_sequence_lengths", TP.INT32, ["B1"]),
        helper.make_tensor_value_info("past_sequence_lengths", TP.INT32, ["B"]),
        helper.make_tensor_value_info("past_key_state", elem, ["B", C, _D]),
        helper.make_tensor_value_info("past_kv_buffer", elem, ["B", 2 * ratio - 1, _D]),
        helper.make_tensor_value_info("past_state_lengths", TP.INT32, ["B", 2]),
    ]
    outputs = [
        helper.make_tensor_value_info(
            "selected_indices", TP.INT32, ["T", budget + ratio - 1]
        ),
        helper.make_tensor_value_info("selected_counts", TP.INT32, ["T"]),
        helper.make_tensor_value_info("present_key_state", elem, ["B", C, _D]),
        helper.make_tensor_value_info(
            "present_kv_buffer", elem, ["B", 2 * ratio - 1, _D]
        ),
        helper.make_tensor_value_info("present_state_lengths", TP.INT32, ["B", 2]),
    ]
    model = make_model_from_nodes([node], inputs, outputs, **_OPSETS)
    model.ir_version = 10
    return model


def _rms_norm(x, w, eps):
    ss = np.sum(x * x, axis=-1, keepdims=True, dtype=np.float32)
    inv = np.float32(1.0) / np.sqrt(
        ss / np.float32(x.shape[-1]) + np.float32(eps), dtype=np.float32
    )
    return (x * inv * w).astype(np.float32)


def _leading_rope(x, cos_row, sin_row):
    r = cos_row.shape[-1]
    h = r // 2
    out = x.copy()
    xr = x[..., :r]
    paired = np.concatenate([-xr[..., h:], xr[..., :h]], axis=-1)
    out[..., :r] = xr * cos_row + paired * sin_row
    return out.astype(np.float32)


def _rope_tables(rng, rows, R, dtype, batch=None):
    inv_freq = 1.0 / (10000.0 ** (np.arange(R // 2) / (R // 2)))
    shape = (rows,) if batch is None else (batch, rows)
    pos = np.arange(rows, dtype=np.float64)
    if batch is not None:
        pos = pos[None, :] + rng.integers(0, 64, size=(batch, 1))
    ang = pos[..., None] * inv_freq
    ang = np.concatenate([ang, ang], axis=-1).reshape(shape + (R,))
    return np.cos(ang).astype(dtype), np.sin(ang).astype(dtype)


def _request_valid(p, nb0, pend, n, ratio, C):
    return (
        p >= 0
        and nb0 >= 0
        and 0 <= pend < ratio
        and nb0 * ratio + pend == p
        and nb0 + (pend + n) // ratio <= C
    )


def _reference(
    query, key, qw, kw, cos, sin, cu, past, state, buf, lens, ratio, budget, eps, scale
):
    """Returns (selected, counts, state, buf, lens, valid, row_info).

    row_info(t) is (block scores, visible tokens) for token row t."""
    B = len(past)
    C = state.shape[1]
    N = query.shape[1] // _D
    K = budget // ratio
    cap = budget + ratio - 1
    T = query.shape[0]
    dtype = state.dtype
    if cos.ndim == 2:
        cos = np.broadcast_to(cos, (B,) + cos.shape)
        sin = np.broadcast_to(sin, (B,) + sin.shape)
    maxpos = cos.shape[1]
    cos32, sin32 = cos.astype(np.float32), sin.astype(np.float32)
    qw32, kw32 = qw.astype(np.float32), kw.astype(np.float32)
    sc = np.float32(scale)

    selected = np.full((T, cap), -1, np.int32)
    counts = np.zeros(T, np.int32)
    out_state, out_buf, out_lens = state.copy(), buf.copy(), lens.copy()
    valid = [False] * B
    rows = {}

    for b in range(B):
        beg, end = int(cu[b]), int(cu[b + 1])
        n = end - beg
        p = int(past[b])
        nb0, pend = int(lens[b, 0]), int(lens[b, 1])
        valid[b] = _request_valid(p, nb0, pend, n, ratio, C)
        if not valid[b]:
            continue
        raw = np.concatenate(
            [buf[b, :pend].astype(np.float32), key[beg:end].astype(np.float32)]
        )
        groups = (pend + n) // ratio
        for g in range(groups):
            pooled = raw[g * ratio].copy()
            for t in range(1, ratio):
                pooled = pooled + raw[g * ratio + t]
            pooled = (pooled / np.float32(ratio)).astype(np.float32)
            pooled = _rms_norm(pooled, kw32, eps)
            pos = int(np.clip((nb0 + g) * ratio, 0, maxpos - 1))
            out_state[b, nb0 + g] = _leading_rope(
                pooled, cos32[b, pos], sin32[b, pos]
            ).astype(dtype)
        rem = (pend + n) - groups * ratio
        out_buf[b, :rem] = raw[groups * ratio :].astype(dtype)
        out_lens[b] = (nb0 + groups, rem)

        blocks = out_state[b, : nb0 + groups].astype(np.float32)
        for i in range(n):
            pos = p + i
            qpos = int(np.clip(pos, 0, maxpos - 1))
            q = _rms_norm(query[beg + i].astype(np.float32).reshape(N, _D), qw32, eps)
            q = _leading_rope(q, cos32[b, qpos], sin32[b, qpos])
            nb = (pos + 1) // ratio
            dots = np.matmul(q, blocks[:nb].T).astype(np.float32)
            score = np.zeros(nb, np.float32)
            for h in range(N):
                score = score + np.fmax(dots[h], np.float32(0.0))
            score = (score * sc).astype(np.float32) + np.float32(0.0)
            k = min(K, nb)
            order = np.argsort(-score, kind="stable")[:k]
            row = selected[beg + i]
            for slot, blk in enumerate(order):
                row[slot * ratio : (slot + 1) * ratio] = np.arange(ratio) + blk * ratio
            tail = pos + 1 - nb * ratio
            row[k * ratio : k * ratio + tail] = nb * ratio + np.arange(tail)
            counts[beg + i] = k * ratio + tail
            rows[beg + i] = (score, nb)
    return selected, counts, out_state, out_buf, out_lens, valid, rows.__getitem__


def _check_row(actual, expected, score, ratio, K, label):
    if np.array_equal(actual, expected):
        return
    nb = len(score)
    k = min(K, nb)
    np.testing.assert_array_equal(actual[k * ratio :], expected[k * ratio :])
    groups = actual[: k * ratio].reshape(k, ratio)
    blocks = groups[:, 0] // ratio
    assert np.all(blocks >= 0) and np.all(blocks < nb), label
    np.testing.assert_array_equal(groups, blocks[:, None] * ratio + np.arange(ratio))
    assert len(set(blocks.tolist())) == k, label
    tol = _TIE_RTOL * max(1.0, float(np.abs(score).max()))
    picked = score[blocks]
    assert np.all(np.diff(picked) <= tol), (label, "rank order")
    zero = blocks[picked == 0]
    assert np.all(np.diff(zero) > 0), (label, "zero tie order")
    rest = np.setdiff1d(np.arange(nb), blocks)
    if rest.size:
        assert score[rest].max() <= picked.min() + tol, (label, "selected set")
        if zero.size:
            assert np.all(rest[score[rest] == 0] > zero.max()), (label, "zero ties")


class _Case:
    """Static configuration plus the arrays that do not change between steps."""

    def __init__(
        self,
        *,
        B,
        N=4,
        R=64,
        C=256,
        X=None,
        rank3=True,
        packed_key=False,
        dtype=np.float16,
        ratio=4,
        budget=64,
        epsilon=1e-6,
        scale=0.0883883461,
        seed=0,
    ):
        self.B, self.N, self.R, self.C = B, N, R, C
        self.packed_key, self.dtype = packed_key, dtype
        self.ratio, self.budget = ratio, budget
        self.epsilon, self.scale = epsilon, scale
        self.rank3 = rank3
        self.rng = np.random.default_rng(seed)
        rows = (C * ratio + 64) if X is None else X
        self.cos, self.sin = _rope_tables(
            self.rng, rows, R, dtype, B if rank3 else None
        )
        self.qw = self.rng.uniform(0.5, 1.5, _D).astype(dtype)
        self.kw = self.rng.uniform(0.5, 1.5, _D).astype(dtype)

    def empty_state(self):
        r = self.ratio
        state = np.full((self.B, self.C, _D), np.nan, self.dtype)
        buf = np.full((self.B, 2 * r - 1, _D), np.nan, self.dtype)
        return state, buf, np.zeros((self.B, 2), np.int32), np.zeros(self.B, np.int32)

    def model(self):
        return _make_model(
            self.N,
            self.R,
            self.rank3,
            self.packed_key,
            self.dtype,
            self.ratio,
            self.budget,
            self.C,
            self.epsilon,
            self.scale,
        )

    def tokens(self, lengths):
        """Random query / key rows for the given per-request token counts."""
        T = int(sum(lengths))
        width = _D * (self.N + (1 if self.packed_key else 0))
        full = self.rng.uniform(-1, 1, (T, width)).astype(self.dtype)
        cu = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
        if self.packed_key:
            return full[:, : self.N * _D], full[:, self.N * _D :], full, cu
        key = self.rng.uniform(-1, 1, (T, _D)).astype(self.dtype)
        return full, key, full, cu

    def feeds(self, query_in, key, cu, past, state, buf, lens):
        feeds = [query_in]
        if not self.packed_key:
            feeds.append(key)
        feeds += [self.qw, self.kw, self.cos, self.sin, cu, past, state, buf, lens]
        return feeds

    def reference(self, query, key, cu, past, state, buf, lens):
        eps = 1e-6 if self.epsilon is None else self.epsilon
        scale = 1.0 / np.sqrt(_D) if self.scale is None else self.scale
        return _reference(
            query,
            key,
            self.qw,
            self.kw,
            self.cos,
            self.sin,
            cu,
            past,
            state,
            buf,
            lens,
            self.ratio,
            self.budget,
            eps,
            scale,
        )

    def check(self, got, query, key, cu, past, state, buf, lens):
        """Compares GPU outputs against the reference for one step."""
        r = self.ratio
        K = self.budget // r
        sel, counts, new_state, new_buf, new_lens, valid, row_info = self.reference(
            query, key, cu, past, state, buf, lens
        )
        g_sel, g_counts, g_state, g_buf, g_lens = got
        assert g_sel.dtype == np.int32 and g_sel.shape == sel.shape
        tol = (
            dict(rtol=3e-3, atol=3e-3)
            if self.dtype == np.float16
            else dict(rtol=1e-4, atol=1e-5)
        )
        for b in range(self.B):
            beg, end = int(cu[b]), int(cu[b + 1])
            nb0 = int(lens[b, 0])
            if not valid[b]:
                np.testing.assert_array_equal(g_sel[beg:end], sel[beg:end])
                np.testing.assert_array_equal(g_counts[beg:end], 0)
                if 0 <= nb0 <= self.C and 0 <= lens[b, 1] < r:
                    # In-range lengths stay as they are; others are clamped.
                    np.testing.assert_array_equal(g_lens[b], lens[b])
                    np.testing.assert_array_equal(g_state[b, :nb0], state[b, :nb0])
                continue
            np.testing.assert_array_equal(g_lens[b], new_lens[b])
            nb1, rem = int(new_lens[b, 0]), int(new_lens[b, 1])
            np.testing.assert_array_equal(g_state[b, :nb0], state[b, :nb0])
            np.testing.assert_allclose(
                g_state[b, nb0:nb1].astype(np.float32),
                new_state[b, nb0:nb1].astype(np.float32),
                **tol,
            )
            np.testing.assert_array_equal(g_buf[b, :rem], new_buf[b, :rem])
            for t in range(beg, end):
                score, _ = row_info(t)
                _check_row(g_sel[t], sel[t], score, r, K, (b, t - beg))
                assert g_counts[t] == counts[t], (b, t - beg)
        return new_lens


def _run_step(model_runner, case, model_path, lengths, past, state, buf, lens):
    query, key, query_in, cu = case.tokens(lengths)
    feeds = case.feeds(query_in, key, cu, past, state, buf, lens)
    got = model_runner.backend.run(model_path, feeds)
    case.check(got, query, key, cu, past, state, buf, lens)
    return got, cu


def _persist(model_runner, model):
    sub = model_runner._next_subdir()
    path = sub / "model.onnx"
    path.write_bytes(model.SerializeToString())
    return str(path)


def _advance(past, cu, got):
    """Next step's inputs from the GPU outputs; invalid requests keep p."""
    new_past = past + np.diff(cu).astype(np.int32)
    return new_past, got[2], got[3], got[4]


def _carry(model_runner, case, steps):
    path = _persist(model_runner, case.model())
    state, buf, lens, past = case.empty_state()
    for lengths in steps:
        got, cu = _run_step(model_runner, case, path, lengths, past, state, buf, lens)
        past, state, buf, lens = _advance(past, cu, got)
        past, state, buf, lens = (
            past.copy(),
            state.copy(),
            buf.copy(),
            lens.copy(),
        )


def test_prefill_then_decode(model_runner):
    """Whole prompts of ragged lengths, then single-token decode steps."""
    case = _Case(B=3, seed=1)
    _carry(
        model_runner, case, [[37, 8, 90], [1, 1, 1], [1, 1, 1], [5, 3, 2], [1, 1, 1]]
    )


def test_zero_token_request(model_runner):
    """A request without tokens keeps its state and emits no rows."""
    case = _Case(B=3, seed=2)
    _carry(
        model_runner, case, [[20, 11, 7], [0, 9, 0], [3, 0, 1], [0, 0, 0], [1, 1, 1]]
    )


@pytest.mark.parametrize("ratio, budget", [(1, 8), (2, 16), (8, 64), (32, 128)])
def test_compress_ratios(model_runner, ratio, budget):
    case = _Case(B=2, ratio=ratio, budget=budget, C=64, seed=3 + ratio)
    _carry(model_runner, case, [[45, 90], [1, 1], [3, 17], [1, 1]])


def test_budget_larger_than_history(model_runner):
    """Rows with fewer blocks than the budget list everything visible."""
    case = _Case(B=2, budget=2048, C=64, seed=4)
    _carry(model_runner, case, [[10, 40], [1, 1]])


@pytest.mark.parametrize("packed_key", [False, True])
@pytest.mark.parametrize("rank3", [True, False])
def test_key_layout_and_rotary_rank(model_runner, packed_key, rank3):
    case = _Case(B=2, packed_key=packed_key, rank3=rank3, seed=5)
    _carry(model_runner, case, [[33, 14], [1, 1], [2, 6]])


def test_rotary_rows_clamped(model_runner):
    """Positions past the end of the table use its last row."""
    case = _Case(B=2, X=40, seed=6)
    _carry(model_runner, case, [[60, 30], [1, 1], [1, 1]])


@pytest.mark.parametrize("R", [8, 48, 128])
def test_rotary_widths(model_runner, R):
    case = _Case(B=2, R=R, seed=7 + R)
    _carry(model_runner, case, [[30, 21], [1, 1], [4, 4]])


def test_f32_small_config(model_runner):
    case = _Case(
        B=2,
        N=2,
        R=32,
        C=64,
        rank3=False,
        dtype=np.float32,
        ratio=4,
        budget=32,
        epsilon=None,
        scale=None,
        seed=8,
    )
    _carry(model_runner, case, [[30, 17], [1, 1], [3, 9]])


def test_full_state_capacity(model_runner):
    """A request that fills the state exactly keeps all of its blocks."""
    case = _Case(B=1, C=16, budget=32, seed=9)
    _carry(model_runner, case, [[40], [24]])


def test_exact_ties_keep_block_order(model_runner):
    """Identical keys score every block alike and keys opposite to the queries
    score every block 0; both rank by block index ascending."""
    ratio, budget = 4, 32
    case = _Case(B=2, N=4, C=64, ratio=ratio, budget=budget, seed=10)
    case.cos = np.ones_like(case.cos)
    case.sin = np.zeros_like(case.sin)
    path = _persist(model_runner, case.model())
    state, buf, lens, past = case.empty_state()
    rng = np.random.default_rng(11)
    T = 128
    cu = np.array([0, 64, 128], np.int32)
    for positive in (True, False):
        key_row = rng.uniform(0.1, 1, _D) * (1.0 if positive else -1.0)
        key = np.broadcast_to(key_row, (T, _D)).astype(case.dtype)
        if positive:
            query = rng.uniform(-1, 1, (T, case.N * _D)).astype(case.dtype)
        else:
            query = rng.uniform(0.1, 1, (T, case.N * _D)).astype(case.dtype)
        feeds = case.feeds(query, key, cu, past, state, buf, lens)
        got = model_runner.backend.run(path, feeds)
        case.check(got, query, key, cu, past, state, buf, lens)


def test_inconsistent_requests_are_skipped(model_runner):
    """A request whose lengths disagree with past_sequence_lengths, one with a
    pending count out of range and one that overflows the state select nothing
    and keep their state; the healthy request is unaffected."""
    case = _Case(B=4, C=16, budget=32, seed=12)
    path = _persist(model_runner, case.model())
    state, buf, lens, past = case.empty_state()
    got, cu = _run_step(
        model_runner, case, path, [30, 30, 30, 30], past, state, buf, lens
    )
    past, state, buf, lens = (a.copy() for a in _advance(past, cu, got))
    bad_past = past.copy()
    bad_past[1] += 1  # lengths no longer add up
    bad_lens = lens.copy()
    bad_lens[2, 1] = 9  # pending count >= ratio
    lengths = [3, 3, 3, 60]  # the last request needs more than C blocks
    _run_step(model_runner, case, path, lengths, bad_past, state, buf, bad_lens)


@pytest.mark.parametrize("alias", [True, False])
def test_device_state_io_binding(model_runner, alias):
    """With alias the present state is bound to the past buffers, so the update
    must happen in place and the rows past the valid ones stay untouched."""
    import onnxruntime as ort

    backend = model_runner.backend
    if not hasattr(backend, "create_session"):
        pytest.skip("backend does not expose an ORT session for IO binding")
    case = _Case(B=2, C=128, budget=32, seed=13 + alias)
    sess = backend.create_session(_persist(model_runner, case.model()))
    state, buf, lens, past = case.empty_state()
    dev = {
        name: ort.OrtValue.ortvalue_from_numpy(arr, device_type="gpu", vendor_id=0x1002)
        for name, arr in (
            ("past_key_state", state),
            ("past_kv_buffer", buf),
            ("past_state_lengths", lens),
        )
    }
    out_names = {
        "past_key_state": "present_key_state",
        "past_kv_buffer": "present_kv_buffer",
        "past_state_lengths": "present_state_lengths",
    }
    dev_out = (
        dev
        if alias
        else {
            name: ort.OrtValue.ortvalue_from_numpy(
                np.zeros_like(arr), device_type="gpu", vendor_id=0x1002
            )
            for name, arr in (
                ("past_key_state", state),
                ("past_kv_buffer", buf),
                ("past_state_lengths", lens),
            )
        }
    )
    for lengths in ([21, 40], [1, 1], [7, 2], [1, 1]):
        query, key, query_in, cu = case.tokens(lengths)
        cur_state = dev["past_key_state"].numpy().copy()
        cur_buf = dev["past_kv_buffer"].numpy().copy()
        cur_lens = dev["past_state_lengths"].numpy().copy()
        io = sess.io_binding()
        names = ["query"] + ([] if case.packed_key else ["key"])
        names += ["query_norm_weight", "key_norm_weight", "cos_cache", "sin_cache"]
        names += ["cumulative_sequence_lengths", "past_sequence_lengths"]
        arrays = [query_in] + ([] if case.packed_key else [key])
        arrays += [case.qw, case.kw, case.cos, case.sin, cu, past]
        for name, arr in zip(names, arrays):
            io.bind_cpu_input(name, arr)
        io.bind_output("selected_indices")
        io.bind_output("selected_counts")
        for name, ov in dev.items():
            io.bind_ortvalue_input(name, ov)
            io.bind_ortvalue_output(out_names[name], dev_out[name])
        sess.run_with_iobinding(io)
        outputs = io.copy_outputs_to_cpu()
        got = [
            outputs[0],
            outputs[1],
            dev_out["past_key_state"].numpy(),
            dev_out["past_kv_buffer"].numpy(),
            dev_out["past_state_lengths"].numpy(),
        ]
        case.check(got, query, key, cu, past, cur_state, cur_buf, cur_lens)
        if alias:
            # Rows past the valid prefix of the state keep their old contents.
            blocks = int(got[4][:, 0].max())
            assert np.isnan(got[2][:, blocks:].astype(np.float32)).all()
        else:
            for name in dev:
                dev[name], dev_out[name] = dev_out[name], dev[name]
        past = past + np.diff(cu).astype(np.int32)
