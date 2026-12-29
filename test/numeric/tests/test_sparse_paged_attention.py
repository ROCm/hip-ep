#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Tests for com.microsoft SparsePagedAttention (selected_only, main KV).

The query tokens of all requests are packed back to back. Every token's key and
value go into the paged cache at the slot its position maps to through the
block table, then the token attends to the cache positions its selected_indices
row lists (first selected_counts entries). Positions above the token's own,
negative entries, and positions whose block is unmapped are skipped; a row
without a valid candidate outputs zeros.

ORT CPU has no SparsePagedAttention kernel, so the reference is a NumPy port of
that definition. The caches are compared in full: the written slots must match
and every other slot must keep its old value, both when the present cache is a
separate buffer (the input is copied first) and when it aliases the past one.
"""

import math

import numpy as np
import pytest
from onnx import TensorProto as TP
from onnx import helper

from framework.onnx_utils import make_model_from_nodes

_OPSETS = dict(opset=22, extra_opsets=[helper.make_opsetid("com.microsoft", 1)])
_ATOL, _RTOL = 5e-3, 1e-2


class _Case:
    """Random packed batch with a scattered block table and selections."""

    def __init__(
        self,
        lengths,
        pasts,
        N=4,
        kvN=2,
        D=128,
        block_size=16,
        max_selected=64,
        seed=0,
        scale=None,
        metadata=False,
        short_table=(),
        unmapped=(),
    ):
        self.lengths, self.pasts = list(lengths), list(pasts)
        self.N, self.kvN, self.D = N, kvN, D
        self.block_size, self.max_selected = block_size, max_selected
        self.scale, self.metadata = scale, metadata
        self.B = len(self.lengths)
        self.T = sum(self.lengths)
        rng = self.rng = np.random.default_rng(seed)

        # Blocks per request, with room for the new tokens. Requests listed in
        # short_table get a table too small for their tokens (invalid).
        needed = [-(-(p + n) // block_size) for n, p in zip(self.lengths, self.pasts)]
        for b in short_table:
            needed[b] = max(needed[b] - 2, 0)
        self.max_blocks = max(max(needed), 1) + 1
        self.num_blocks = sum(needed) + 4
        ids = rng.permutation(self.num_blocks)
        table = np.full((self.B, self.max_blocks), -1, dtype=np.int32)
        used = 0
        for b, count in enumerate(needed):
            table[b, :count] = ids[used : used + count]
            used += count
        for b, blk in unmapped:
            table[b, blk] = -1
        self.table = table
        self.cu = np.concatenate([[0], np.cumsum(self.lengths)]).astype(np.int32)
        self.past = np.array(self.pasts, dtype=np.int32)

        f16 = np.float16
        self.query = (rng.standard_normal((self.T, N * D)) * 0.5).astype(f16)
        self.key = (rng.standard_normal((self.T, kvN * D)) * 0.5).astype(f16)
        self.value = (rng.standard_normal((self.T, kvN * D)) * 0.5).astype(f16)
        cache_shape = (self.num_blocks, block_size, kvN, D)
        self.key_cache = (rng.standard_normal(cache_shape) * 0.5).astype(f16)
        self.value_cache = (rng.standard_normal(cache_shape) * 0.5).astype(f16)
        self.selected, self.counts = self._selection()

    def _selection(self):
        rng = self.rng
        sel = np.zeros((self.T, self.max_selected), dtype=np.int32)
        counts = np.zeros(self.T, dtype=np.int32)
        for b in range(self.B):
            for s in range(self.lengths[b]):
                t = int(self.cu[b]) + s
                qpos = self.pasts[b] + s
                count = int(rng.integers(0, self.max_selected + 1))
                # Positions of the row itself, some above it (skipped), and a
                # few negative entries (skipped).
                pool = np.arange(0, qpos + 1 + max(2, qpos // 8))
                take = min(count, len(pool))
                row = rng.choice(pool, size=take, replace=False).astype(np.int32)
                neg = rng.random(take) < 0.05
                row[neg] = -1
                counts[t] = take
                sel[t, :take] = row
                # Entries past the count must be ignored.
                sel[t, take:] = rng.integers(0, qpos + 1, self.max_selected - take)
        return sel, counts

    def use_full_selection(self):
        """Every row selects all of its positions (dense attention)."""
        for b in range(self.B):
            for s in range(self.lengths[b]):
                t = int(self.cu[b]) + s
                n = min(self.pasts[b] + s + 1, self.max_selected)
                self.selected[t, :n] = np.arange(n, dtype=np.int32)
                self.counts[t] = n

    def model(self):
        attrs = dict(
            num_heads=self.N,
            kv_num_heads=self.kvN,
            attention_mode="selected_only",
            selected_kv_source="main",
        )
        if self.scale is not None:
            attrs["scale"] = self.scale
        inputs = [
            "query",
            "key",
            "value",
            "key_cache",
            "value_cache",
            "cumulative_sequence_length",
            "past_seqlens",
            "block_table",
            "",
            "selected_indices",
            "selected_counts",
        ]
        if self.metadata:
            inputs += [""] * 10 + ["attention_metadata"]
        node = helper.make_node(
            "SparsePagedAttention",
            inputs,
            ["output", "key_cache_out", "value_cache_out"],
            domain="com.microsoft",
            **attrs,
        )
        f16, i32 = TP.FLOAT16, TP.INT32
        cache = [self.num_blocks, self.block_size, self.kvN, self.D]
        graph_inputs = [
            helper.make_tensor_value_info("query", f16, ["T", self.N * self.D]),
            helper.make_tensor_value_info("key", f16, ["T", self.kvN * self.D]),
            helper.make_tensor_value_info("value", f16, ["T", self.kvN * self.D]),
            helper.make_tensor_value_info("key_cache", f16, cache),
            helper.make_tensor_value_info("value_cache", f16, cache),
            helper.make_tensor_value_info("cumulative_sequence_length", i32, ["B1"]),
            helper.make_tensor_value_info("past_seqlens", i32, ["B"]),
            helper.make_tensor_value_info("block_table", i32, ["B", self.max_blocks]),
            helper.make_tensor_value_info(
                "selected_indices", i32, ["T", self.max_selected]
            ),
            helper.make_tensor_value_info("selected_counts", i32, ["T"]),
        ]
        if self.metadata:
            graph_inputs.append(
                helper.make_tensor_value_info("attention_metadata", i32, [5])
            )
        outputs = [
            helper.make_tensor_value_info("output", f16, ["T", self.N * self.D]),
            helper.make_tensor_value_info("key_cache_out", f16, cache),
            helper.make_tensor_value_info("value_cache_out", f16, cache),
        ]
        model = make_model_from_nodes([node], graph_inputs, outputs, **_OPSETS)
        model.ir_version = 10
        return model

    def feeds(self):
        feeds = {
            "query": self.query,
            "key": self.key,
            "value": self.value,
            "key_cache": self.key_cache,
            "value_cache": self.value_cache,
            "cumulative_sequence_length": self.cu,
            "past_seqlens": self.past,
            "block_table": self.table,
            "selected_indices": self.selected,
            "selected_counts": self.counts,
        }
        if self.metadata:
            # [max_query_len, max_local_main_len, max_selected_entries,
            #  max_auxiliary_len, max_combined_attention_len]; a host hint.
            feeds["attention_metadata"] = np.array(
                [max(self.lengths), int(self.past.max()), self.max_selected, 0, 0],
                dtype=np.int32,
            )
        return feeds

    def _slot(self, b, pos):
        blk = pos // self.block_size
        if blk >= self.max_blocks:
            return -1
        phys = int(self.table[b, blk])
        if phys < 0 or phys >= self.num_blocks:
            return -1
        return phys * self.block_size + pos % self.block_size

    def reference(self):
        """Returns (output, key_cache, value_cache) of the definition."""
        N, kvN, D = self.N, self.kvN, self.D
        ratio = N // kvN
        scale = self.scale if self.scale else 1.0 / math.sqrt(D)
        kc = self.key_cache.copy().reshape(-1, kvN, D)
        vc = self.value_cache.copy().reshape(-1, kvN, D)
        valid = [
            self.pasts[b] >= 0
            and self.pasts[b] + self.lengths[b] <= self.max_blocks * self.block_size
            for b in range(self.B)
        ]
        for b in range(self.B):
            if not valid[b]:
                continue
            for s in range(self.lengths[b]):
                slot = self._slot(b, self.pasts[b] + s)
                if slot < 0:
                    continue
                t = int(self.cu[b]) + s
                kc[slot] = self.key[t].reshape(kvN, D)
                vc[slot] = self.value[t].reshape(kvN, D)
        kf = kc.astype(np.float32)
        vf = vc.astype(np.float32)
        out = np.zeros((self.T, N * D), dtype=np.float32)
        for b in range(self.B):
            if not valid[b]:
                continue
            for s in range(self.lengths[b]):
                t = int(self.cu[b]) + s
                qpos = self.pasts[b] + s
                slots = []
                for idx in self.selected[t, : self.counts[t]]:
                    if 0 <= idx <= qpos:
                        slot = self._slot(b, int(idx))
                        if slot >= 0:
                            slots.append(slot)
                if not slots:
                    continue
                q = self.query[t].astype(np.float32).reshape(N, D)
                for h in range(N):
                    g = h // ratio
                    scores = scale * (kf[slots, g, :] @ q[h])
                    p = np.exp(scores - scores.max())
                    p /= p.sum()
                    out[t, h * D : (h + 1) * D] = p @ vf[slots, g, :]
        return out, kc.reshape(self.key_cache.shape), vc.reshape(self.value_cache.shape)

    def check(self, got):
        out, kc, vc = self.reference()
        g_out, g_kc, g_vc = got
        assert g_out.shape == out.shape and g_out.dtype == np.float16
        np.testing.assert_allclose(
            g_out.astype(np.float32), out, rtol=_RTOL, atol=_ATOL
        )
        # The caches hold copies of f16 inputs, so they match exactly.
        np.testing.assert_array_equal(g_kc, kc)
        np.testing.assert_array_equal(g_vc, vc)


def _persist(model_runner, model):
    sub = model_runner._next_subdir()
    path = sub / "model.onnx"
    path.write_bytes(model.SerializeToString())
    return str(path)


def _run(model_runner, case):
    path = _persist(model_runner, case.model())
    # The backend takes the inputs positionally, in graph-input order.
    case.check(model_runner.backend.run(path, list(case.feeds().values())))


@pytest.mark.parametrize(
    "N,kvN,D",
    [(4, 2, 128), (8, 1, 128), (4, 1, 256), (16, 1, 128), (2, 2, 256)],
)
def test_prefill_and_decode_rows(model_runner, N, kvN, D):
    """Ragged requests with past context; rows of a prefill and decode steps."""
    _run(
        model_runner,
        _Case([23, 1, 9], [5, 70, 0], N=N, kvN=kvN, D=D, seed=1),
    )


def test_decode_only(model_runner):
    _run(model_runner, _Case([1, 1, 1, 1], [40, 3, 100, 17], seed=2))


def test_dense_selection_matches_causal_attention(model_runner):
    case = _Case([30, 12], [10, 0], max_selected=64, seed=3)
    case.use_full_selection()
    _run(model_runner, case)


def test_many_selected_split_path(model_runner):
    """A single decode row with a long list exercises the split-K combine."""
    case = _Case([1], [3000], max_selected=2048, block_size=64, seed=4)
    _run(model_runner, case)


def test_explicit_scale(model_runner):
    _run(model_runner, _Case([7, 5], [20, 33], scale=0.05, seed=5))


def test_attention_metadata_is_ignored(model_runner):
    _run(model_runner, _Case([6, 2], [10, 0], metadata=True, seed=6))


def test_empty_selection_rows(model_runner):
    case = _Case([5, 4], [8, 2], seed=7)
    case.counts[::2] = 0
    _run(model_runner, case)


def test_zero_token_request(model_runner):
    """A request without tokens in the middle of the batch."""
    _run(model_runner, _Case([4, 0, 3], [6, 9, 2], seed=8))


def test_unmapped_block_is_skipped(model_runner):
    """Positions in an unmapped block are neither written nor attended."""
    _run(model_runner, _Case([20], [40], block_size=16, unmapped=[(0, 1)], seed=9))


def test_request_without_enough_blocks(model_runner):
    """An invalid request outputs zeros and writes nothing; others are fine."""
    case = _Case([10, 6], [4, 4], block_size=8, short_table=[0], seed=10)
    _run(model_runner, case)


@pytest.mark.parametrize("alias", [True, False])
def test_device_cache_io_binding(model_runner, alias):
    """With alias the present caches are bound to the past buffers, so the
    update happens in place and untouched slots keep their contents."""
    import onnxruntime as ort

    backend = model_runner.backend
    if not hasattr(backend, "create_session"):
        pytest.skip("backend does not expose an ORT session for IO binding")
    case = _Case([12, 1], [30, 50], seed=11 + alias)
    sess = backend.create_session(_persist(model_runner, case.model()))

    def dev(arr):
        return ort.OrtValue.ortvalue_from_numpy(
            arr, device_type="gpu", vendor_id=0x1002
        )

    d_kc, d_vc = dev(case.key_cache), dev(case.value_cache)
    o_kc, o_vc = (d_kc, d_vc) if alias else (dev(case.key_cache), dev(case.value_cache))
    io = sess.io_binding()
    for name, arr in case.feeds().items():
        if name not in ("key_cache", "value_cache"):
            io.bind_cpu_input(name, arr)
    io.bind_ortvalue_input("key_cache", d_kc)
    io.bind_ortvalue_input("value_cache", d_vc)
    io.bind_output("output")  # first, so it is copied_outputs[0]
    io.bind_ortvalue_output("key_cache_out", o_kc)
    io.bind_ortvalue_output("value_cache_out", o_vc)
    io.bind_output("output")
    sess.run_with_iobinding(io)
    out = io.copy_outputs_to_cpu()[0]
    case.check([out, o_kc.numpy(), o_vc.numpy()])
