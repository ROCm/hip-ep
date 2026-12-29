#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Tests for causal onnx.Attention bounded by nonpad_kv_seqlen.

K/V are a fixed buffer of `rows` rows whose first nonpad = ReduceSum(mask)
rows are valid; the query is the last S of them. hip-ep lowers this to
hip.gqa_cached, which reads the buffer in place. Rows past the valid prefix
hold large noise, so reading any of them shows up in the output. The cases
cover a first prefill, a chunked prefill over a past, and decode steps, for
BNSH (rank-4) and BSD (rank-3) Q/K/V with 8 query heads over 2 KV heads, plus
a batch of two sequences with different valid lengths, geometries without a
fused kernel, two Attention nodes with different masks in one run, and valid
lengths outside [S, rows] or V shorter than K, which fail the run.
"""

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

H = 8
G = 2


def _make_model(d, bnsh, batch=1, h=H, g=G, masks=1, v_rows="P"):
    """(q, k, v, mask_0 ..) -> (o_0 ..): one Attention per mask, each with
    nonpad = ReduceSum(mask_i). v_rows names V's row dim (K's is "P")."""
    inits = [numpy_helper.from_array(np.array([1], np.int64), "axis1")]
    f16 = TensorProto.FLOAT16
    B = batch
    q_shape = [B, h, "S", d] if bnsh else [B, "S", h * d]

    def kv_shape(rows):
        return [B, g, rows, d] if bnsh else [B, rows, g * d]

    inputs = [
        helper.make_tensor_value_info("q", f16, q_shape),
        helper.make_tensor_value_info("k", f16, kv_shape("P")),
        helper.make_tensor_value_info("v", f16, kv_shape(v_rows)),
    ]
    nodes, outputs = [], []
    for i in range(masks):
        nodes += [
            helper.make_node(
                "ReduceSum", [f"mask_{i}", "axis1"], [f"nonpad_{i}"], keepdims=0
            ),
            helper.make_node(
                "Attention",
                ["q", "k", "v", "", "", "", f"nonpad_{i}"],
                [f"o_{i}"],
                q_num_heads=h,
                kv_num_heads=g,
                is_causal=1,
            ),
        ]
        inputs.append(
            helper.make_tensor_value_info(f"mask_{i}", TensorProto.INT64, [B, f"T{i}"])
        )
        outputs.append(helper.make_tensor_value_info(f"o_{i}", f16, q_shape))
    model = make_model_from_nodes(nodes, inputs, outputs, initializers=inits, opset=24)
    # Opset 24 needs IR 11; newer onnx packages stamp a version ORT may not
    # load yet.
    model.ir_version = 11
    return model


def _ep_session(model_runner, model, path):
    """A session on the HIP EP alone, for runs that must fail on the EP."""
    import onnx
    import onnxruntime as ort

    backend = model_runner.backend
    if not hasattr(backend, "_ep_device"):
        pytest.skip("requires the ORT EP backend")
    onnx.save(model, path)
    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options.add_provider_for_devices(
        [backend._ep_device], dict(backend._provider_options)
    )
    return ort.InferenceSession(str(path), sess_options=options)


class TestAttentionNonpad:
    @pytest.mark.parametrize("bnsh", [True, False], ids=["bnsh", "bsd"])
    @pytest.mark.parametrize("d", [64, 128])
    @pytest.mark.parametrize(
        "past,seq,rows",
        [(0, 128, 128), (0, 128, 256), (100, 37, 200), (511, 1, 700), (2047, 1, 2200)],
        ids=["prefill_full", "prefill", "chunk", "decode", "decode_long"],
    )
    def test_nonpad_attention(self, model_runner, bnsh, d, past, seq, rows):
        rng = np.random.default_rng(4121)
        model = _make_model(d, bnsh)
        q = rng.standard_normal((1, H, seq, d)) * 0.5
        if not bnsh:
            q = q.transpose(0, 2, 1, 3).reshape(1, seq, H * d)
        q = q.astype(np.float16)
        kv = []
        for _ in range(2):
            x = rng.standard_normal((1, G, rows, d))
            x[:, :, past + seq :] *= 8
            if not bnsh:
                x = x.transpose(0, 2, 1, 3).reshape(1, rows, G * d)
            kv.append(x.astype(np.float16))
        mask = np.ones((1, past + seq), np.int64)
        actual, expected = model_runner.run_sample(model, [q, *kv, mask])
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize(
        "pasts,seq,rows",
        [((0, 96), 128, 384), ((200, 64), 37, 400), ((300, 511), 1, 700)],
        ids=["prefill", "chunk", "decode"],
    )
    def test_ragged_batch(self, model_runner, pasts, seq, rows):
        """Two sequences with their own valid lengths (BNSH, d 128)."""
        d = 128
        rng = np.random.default_rng(5519)
        model = _make_model(d, bnsh=True, batch=2)
        q = (rng.standard_normal((2, H, seq, d)) * 0.5).astype(np.float16)
        kv = []
        for _ in range(2):
            x = rng.standard_normal((2, G, rows, d))
            for b, past in enumerate(pasts):
                x[b, :, past + seq :] *= 8
            kv.append(x.astype(np.float16))
        mask = np.zeros((2, max(pasts) + seq), np.int64)
        for b, past in enumerate(pasts):
            mask[b, : past + seq] = 1
        actual, expected = model_runner.run_sample(model, [q, *kv, mask])
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("d,h,g", [(32, 8, 2), (64, 12, 1)], ids=["d32", "hpg12"])
    @pytest.mark.parametrize(
        "past,seq,rows", [(100, 37, 200), (511, 1, 700)], ids=["chunk", "decode"]
    )
    def test_fallback_geometry(self, model_runner, d, h, g, past, seq, rows):
        """Head dims and head ratios without a fused kernel (BNSH)."""
        rng = np.random.default_rng(6011)
        model = _make_model(d, bnsh=True, h=h, g=g)
        q = (rng.standard_normal((1, h, seq, d)) * 0.5).astype(np.float16)
        kv = []
        for _ in range(2):
            x = rng.standard_normal((1, g, rows, d))
            x[:, :, past + seq :] *= 8
            kv.append(x.astype(np.float16))
        mask = np.ones((1, past + seq), np.int64)
        actual, expected = model_runner.run_sample(model, [q, *kv, mask])
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize(
        "pasts,seq,rows",
        [((0, 96), 128, 384), ((200, 64), 37, 400), ((300, 511), 1, 700)],
        ids=["prefill", "chunk", "decode"],
    )
    def test_two_masks(self, model_runner, pasts, seq, rows):
        """Two Attention nodes over one buffer with different valid lengths in
        the same run (batch 1, BNSH, d 128)."""
        d = 128
        rng = np.random.default_rng(6917)
        model = _make_model(d, bnsh=True, masks=2)
        q = (rng.standard_normal((1, H, seq, d)) * 0.5).astype(np.float16)
        kv = []
        for _ in range(2):
            x = rng.standard_normal((1, G, rows, d))
            x[:, :, max(pasts) + seq :] *= 8
            kv.append(x.astype(np.float16))
        masks = [np.ones((1, past + seq), np.int64) for past in pasts]
        actual, expected = model_runner.run_sample(model, [q, *kv, *masks])
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)

    @pytest.mark.parametrize("seq,rows", [(37, 200), (1, 700)], ids=["chunk", "decode"])
    def test_length_out_of_range(self, model_runner, tmp_path, seq, rows):
        """A valid length above the buffer rows, or below the query rows (0
        for decode), fails the run instead of reading past K/V or attending
        over padding; an in-range run on the same session still succeeds."""
        d = 128
        session = _ep_session(
            model_runner,
            _make_model(d, bnsh=True),
            tmp_path / f"nonpad_range_{seq}.onnx",
        )
        rng = np.random.default_rng(7243)
        feeds = {
            "q": (rng.standard_normal((1, H, seq, d)) * 0.5).astype(np.float16),
            "k": rng.standard_normal((1, G, rows, d)).astype(np.float16),
            "v": rng.standard_normal((1, G, rows, d)).astype(np.float16),
        }

        def mask(length):
            m = np.zeros((1, max(length, 1)), np.int64)
            m[:, :length] = 1
            return m

        for length in (rows + 1, seq - 1):
            with pytest.raises(Exception):
                session.run(None, {**feeds, "mask_0": mask(length)})
        session.run(None, {**feeds, "mask_0": mask(rows)})

    @pytest.mark.parametrize("seq,rows", [(37, 200), (1, 700)], ids=["chunk", "decode"])
    def test_value_rows_mismatch(self, model_runner, tmp_path, seq, rows):
        """K and V rows are separate dynamic dims, so only the runtime can tell
        them apart: V with fewer rows than K fails the run instead of reading
        past V; equal rows on the same session still succeed."""
        d = 128
        session = _ep_session(
            model_runner,
            _make_model(d, bnsh=True, v_rows="PV"),
            tmp_path / f"nonpad_vrows_{seq}.onnx",
        )
        rng = np.random.default_rng(7307)
        q = (rng.standard_normal((1, H, seq, d)) * 0.5).astype(np.float16)
        k = rng.standard_normal((1, G, rows, d)).astype(np.float16)
        mask = np.ones((1, rows), np.int64)
        with pytest.raises(Exception):
            session.run(
                None, {"q": q, "k": k, "v": k[:, :, : rows // 2], "mask_0": mask}
            )
        session.run(None, {"q": q, "k": k, "v": k, "mask_0": mask})
