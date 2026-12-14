#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Tests for the LinearAttention custom op (com.microsoft).

Unified linear-attention operator for autoregressive decoding (T = 1)
and prefill (T > 1).  All inputs use 3D packed format
[B, T, H * D]; the recurrent state is always 4D [B, H_kv, d_k, d_v].

Update rule observed in chunk_opt / Qwen3.5:

  S_t = exp(g_t) * S_{t-1}
        + beta_t * k_t (x) (v_t - exp(g_t) * S_{t-1}^T k_t)
  o_t = scale * q_t^T S_t

(``gated_delta`` rule).  ``g_t`` is the decay in log-space, ``beta_t``
is the per-token update rate (sigmoid output, in [0, 1]), and ``(x)``
denotes outer product over the (d_k, d_v) plane.

Shape footprint observed in the chunk_opt prefill / decode models
(30 occurrences per graph each):

  prefill -- S = 128 (sweep cap):
    Q     fp16 [1,   S, 2048]
    K     fp16 [1,   S, 2048]
    V     fp16 [1,   S, 4096]
    state fp16 [1,  32,  128, 128]
    decay fp16 [1,   S,   32]
    beta  fp16 [1,   S,   32]
    output fp16[1,   S, 4096]
    attrs : kv_num_heads=32, q_num_heads=16, scale=1.0,
            update_rule='gated_delta'

  decode -- S = 1: same shapes with the time axis collapsed.

Note on the inputs' head-dim asymmetry:
  Q's hidden = 2048 with q_num_heads=16   -> d_k_q = 128 per Q head.
  K's hidden = 2048 with kv_num_heads=32  -> d_k_k = 64 per spec
  V's hidden = 4096 with kv_num_heads=32  -> d_v   = 128 per V head.
  state shape [B, 32, 128, 128]           -> internal d_k = 128, d_v = 128.
ORT accepts this layout as-is (the runtime resolves the broadcast /
head-grouping internally), so the test mirrors the model contract
exactly rather than forcing a strictly self-consistent breakdown.
"""

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

# 2..16 run the one-launch burst kernel (speculative verify), 128 the chunked scan.
SEQ_LENS = [1, 2, 5, 16, 128]

# Chunk-opt model footprint (Qwen3.5 GatedDeltaNet)
CHUNK_OPT_Q_DIM = 2048
CHUNK_OPT_K_DIM = 2048
CHUNK_OPT_V_DIM = 4096
CHUNK_OPT_Q_HEADS = 16
CHUNK_OPT_KV_HEADS = 32
CHUNK_OPT_STATE_DK = 128
CHUNK_OPT_STATE_DV = 128


def _make_linear_attention_model(
    batch: int,
    seq_len: int,
    q_num_heads: int,
    kv_num_heads: int,
    q_dim: int,
    k_dim: int,
    v_dim: int,
    state_dk: int,
    state_dv: int,
    scale: float = 1.0,
    update_rule: str = "gated_delta",
    include_past_state: bool = True,
    state_window: int = 0,
):
    """Build a LinearAttention ONNX model with up to six runtime inputs.

    The output ``Y`` has shape [B, T, H_q * d_v_out].  When the model
    follows the 'aligned' contract, that equals [B, T, V dim].  In the
    chunk_opt layout (q_num_heads != kv_num_heads with V's hidden
    derived from kv_num_heads * d_v), the ORT runtime broadcasts the
    KV side per H_q / H_kv group, so the output dim equals V's hidden
    dim.  The reference (CPU EP) and the test backend agree on this
    convention; we just declare the output shape that ORT actually
    produces.
    """
    tp = TensorProto.FLOAT16

    # Output hidden-dim follows the V tensor's hidden in the layouts we
    # exercise (chunk_opt and the consistent breakdown).
    out_dim = v_dim

    Q = helper.make_tensor_value_info("query", tp, [batch, seq_len, q_dim])
    K = helper.make_tensor_value_info("key", tp, [batch, seq_len, k_dim])
    V = helper.make_tensor_value_info("value", tp, [batch, seq_len, v_dim])
    state_shape = [batch, kv_num_heads, state_dk, state_dv]
    if state_window > 0:
        state_shape = [state_window, *state_shape]
    State = helper.make_tensor_value_info("past_state", tp, state_shape)
    Decay = helper.make_tensor_value_info(
        "decay",
        tp,
        [batch, seq_len, kv_num_heads],
    )
    Beta = helper.make_tensor_value_info(
        "beta",
        tp,
        [batch, seq_len, kv_num_heads],
    )

    Y = helper.make_tensor_value_info(
        "output",
        tp,
        [batch, seq_len, out_dim],
    )
    Present = helper.make_tensor_value_info("present_state", tp, state_shape)

    node_inputs = ["query", "key", "value", "past_state", "decay", "beta"]
    graph_inputs = [Q, K, V, State, Decay, Beta]
    if not include_past_state:
        node_inputs[3] = ""
        graph_inputs = [Q, K, V, Decay, Beta]

    node = helper.make_node(
        "LinearAttention",
        node_inputs,
        ["output", "present_state"],
        domain="com.microsoft",
        kv_num_heads=kv_num_heads,
        q_num_heads=q_num_heads,
        scale=scale,
        state_window=state_window,
        update_rule=update_rule,
    )

    ms_opset = helper.make_opsetid("com.microsoft", 1)
    model = make_model_from_nodes(
        [node],
        graph_inputs,
        [Y, Present],
        opset=17,
        extra_opsets=[ms_opset],
    )
    # ORT 1.30 (used by the HIP EP test package) supports through IR 13.
    model.ir_version = min(model.ir_version, 13)
    return model


def _run_backend(model_runner, model, feeds, name):
    """Run only HIP EP for custom-op contracts unavailable on ORT CPU."""
    subdir = model_runner._last_subdir or model_runner._next_subdir(name)
    model_path = subdir / f"{name}.onnx"
    onnx.save_model(model, model_path)
    return model_runner.backend.run(str(model_path), feeds)


def _make_inputs(
    rng: np.random.Generator,
    batch: int,
    seq_len: int,
    kv_num_heads: int,
    q_dim: int,
    k_dim: int,
    v_dim: int,
    state_dk: int,
    state_dv: int,
    *,
    state_scale: float = 0.1,
    qkv_scale: float = 0.5,
):
    """Build a coherent input set whose magnitudes won't blow up fp16.

    - Q/K are typically L2-normalised in the runtime -- we approximate
      that by drawing N(0, qkv_scale^2).
    - Decay is read in log-space; ORT applies exp(g) so we keep it in
      [-1, 0] to stay <= 1 multiplicatively per token.
    - Beta is the sigmoid output of a separate gate -- in (0, 1).
    """
    q = (rng.standard_normal((batch, seq_len, q_dim)) * qkv_scale).astype(np.float16)
    k = (rng.standard_normal((batch, seq_len, k_dim)) * qkv_scale).astype(np.float16)
    v = (rng.standard_normal((batch, seq_len, v_dim)) * qkv_scale).astype(np.float16)
    state = (
        rng.standard_normal((batch, kv_num_heads, state_dk, state_dv)) * state_scale
    ).astype(np.float16)
    decay = rng.uniform(-1.0, 0.0, (batch, seq_len, kv_num_heads)).astype(np.float16)
    beta = rng.uniform(0.0, 1.0, (batch, seq_len, kv_num_heads)).astype(np.float16)
    return [q, k, v, state, decay, beta]


class TestLinearAttention:
    """A tiny 'consistent breakdown' case (q_num_heads == kv_num_heads,
    Q/K/V hidden derived from a single d_k/d_v) gives clean coverage of
    the gated_delta math; the chunk_opt cases then verify the asymmetric
    layout the actual model uses."""

    @pytest.mark.parametrize("seq_len", [3, 5])
    @pytest.mark.parametrize("update_rule", ["linear", "gated_delta"])
    def test_la_state_window(self, model_runner, update_rule, seq_len):
        """Window slots match independent legacy runs at every token boundary."""
        batch, qh, kvh, d_k, d_v, state_window = 2, 1, 1, 8, 8, 4
        q_dim, k_dim, v_dim = qh * d_k, kvh * d_k, kvh * d_v
        window_model = _make_linear_attention_model(
            batch,
            seq_len,
            qh,
            kvh,
            q_dim,
            k_dim,
            v_dim,
            d_k,
            d_v,
            scale=1.0,
            update_rule=update_rule,
            state_window=state_window,
        )

        inputs = _make_inputs(
            np.random.default_rng(0x51A7E),
            batch,
            seq_len,
            kvh,
            q_dim,
            k_dim,
            v_dim,
            d_k,
            d_v,
        )
        initial_state = inputs[3]
        window_state = np.zeros((state_window, *initial_state.shape), dtype=np.float16)
        window_state[-1] = initial_state
        window_inputs = inputs[:3] + [window_state] + inputs[4:]
        window_output, window_states = _run_backend(
            model_runner,
            window_model,
            window_inputs,
            f"la_state_window_{update_rule}",
        )

        expected_states = np.zeros_like(window_states)
        legacy_output = None
        first_retained_prefix = max(1, seq_len - state_window + 1)
        for prefix in range(first_retained_prefix, seq_len + 1):
            legacy_model = _make_linear_attention_model(
                batch,
                prefix,
                qh,
                kvh,
                q_dim,
                k_dim,
                v_dim,
                d_k,
                d_v,
                scale=1.0,
                update_rule=update_rule,
            )
            prefix_inputs = [
                inputs[0][:, :prefix],
                inputs[1][:, :prefix],
                inputs[2][:, :prefix],
                initial_state,
                inputs[4][:, :prefix],
                inputs[5][:, :prefix],
            ]
            prefix_output, prefix_state = _run_backend(
                model_runner,
                legacy_model,
                prefix_inputs,
                f"la_state_window_{update_rule}_prefix_{prefix}",
            )
            expected_states[state_window - seq_len + prefix - 1] = prefix_state
            if prefix == seq_len:
                legacy_output = prefix_output

        np.testing.assert_allclose(window_output, legacy_output, atol=1e-2, rtol=1e-2)
        np.testing.assert_allclose(window_states, expected_states, atol=1e-2, rtol=1e-2)

    @pytest.mark.parametrize("seq_len", [1, 4])
    @pytest.mark.parametrize("update_rule", ["linear", "gated", "delta", "gated_delta"])
    def test_la_state_initialization_all_update_rules(
        self,
        model_runner,
        seq_len,
        update_rule,
    ):
        """Non-zero past state reaches every update rule in decode and prefill.

        This guards the shared runtime state-initialization path that runs
        before both the per-token kernel loop and the chunked prefill. dk=8 is
        below the WMMA tile, so the delta rules stay on the per-token loop at
        these dims and only gated enters the chunked path.
        """
        batch, qh, kvh, d_k, d_v = 1, 2, 2, 8, 8
        q_dim = qh * d_k
        k_dim = kvh * d_k
        v_dim = kvh * d_v
        model = _make_linear_attention_model(
            batch,
            seq_len,
            qh,
            kvh,
            q_dim,
            k_dim,
            v_dim,
            d_k,
            d_v,
            scale=1.0,
            update_rule=update_rule,
        )

        inputs = _make_inputs(
            np.random.default_rng(29),
            batch,
            seq_len,
            kvh,
            q_dim,
            k_dim,
            v_dim,
            d_k,
            d_v,
        )
        actual, expected = model_runner.run_sample(model, inputs)
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2)

    @pytest.mark.parametrize("seq_len", [1, 4])
    def test_la_zero_initializes_missing_past_state(self, model_runner, seq_len):
        """A missing optional past state initializes present state to zero."""
        batch, qh, kvh, d_k, d_v = 1, 2, 2, 8, 8
        q_dim = qh * d_k
        k_dim = kvh * d_k
        v_dim = kvh * d_v
        model = _make_linear_attention_model(
            batch,
            seq_len,
            qh,
            kvh,
            q_dim,
            k_dim,
            v_dim,
            d_k,
            d_v,
            update_rule="linear",
            include_past_state=False,
        )

        inputs_with_state = _make_inputs(
            np.random.default_rng(30),
            batch,
            seq_len,
            kvh,
            q_dim,
            k_dim,
            v_dim,
            d_k,
            d_v,
        )
        inputs = inputs_with_state[:3] + inputs_with_state[4:]
        actual, expected = model_runner.run_sample(model, inputs)
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2)

    @pytest.mark.parametrize(
        "batch,seq_len,qh,kvh,d_k,d_v",
        [
            (1, 8, 4, 4, 16, 16),
            (1, 1, 4, 4, 16, 16),
            (1, 48, 4, 4, 16, 16),
            (1, 48, 2, 2, 32, 48),
            (1, 48, 2, 2, 16, 96),
            (1, 600, 2, 2, 32, 16),
        ],
    )
    @pytest.mark.parametrize("update_rule", ["gated", "gated_delta"])
    def test_la_tiny_chunked_rules(
        self,
        model_runner,
        batch,
        seq_len,
        qh,
        kvh,
        d_k,
        d_v,
        update_rule,
    ):
        """Small-shape coverage of gated/gated_delta decode and chunked prefill.

        The seq_len points are decode (1), a single partial chunk (8) and
        several whole chunks (48), so the cross-chunk state recurrence is
        covered rather than only the degenerate one-chunk case.

        Restricted to ``q_num_heads == kv_num_heads`` (no GQA-style head
        sharing) so the output-dim convention is unambiguous.  Asymmetric
        head-grouping is exercised separately by ``test_la_chunk_opt_shape``
        with the 16/32 q/kv layout used by the real Qwen3.5 chunk_opt
        model, and by ``test_la_gated_grouped_query_key``."""
        q_dim = qh * d_k
        k_dim = kvh * d_k
        v_dim = kvh * d_v
        model = _make_linear_attention_model(
            batch,
            seq_len,
            qh,
            kvh,
            q_dim,
            k_dim,
            v_dim,
            d_k,
            d_v,
            scale=1.0,
            update_rule=update_rule,
        )

        rng = np.random.default_rng(31)
        inputs = _make_inputs(
            rng,
            batch,
            seq_len,
            kvh,
            q_dim,
            k_dim,
            v_dim,
            d_k,
            d_v,
        )

        actual, expected = model_runner.run_sample(model, inputs)
        # Both rules accumulate outer-product updates over T tokens in fp32
        # internally; fp16 round-trip on the I/O still leaves a tight tolerance.
        compare_outputs(actual, expected, atol=5e-3, rtol=1e-2)

    @pytest.mark.parametrize("seq_len", [1, 48])
    def test_la_gated_grouped_query_key(self, model_runner, seq_len):
        """Gated rule with query and key holding fewer heads than the state
        (q_num_heads = n_k = 2, kv_num_heads = 8), each shared by 4
        consecutive state heads."""
        batch, groups, kvh, d_k, d_v = 1, 2, 8, 32, 16
        q_dim = groups * d_k
        k_dim = groups * d_k
        v_dim = kvh * d_v
        model = _make_linear_attention_model(
            batch,
            seq_len,
            groups,
            kvh,
            q_dim,
            k_dim,
            v_dim,
            d_k,
            d_v,
            scale=1.0,
            update_rule="gated",
        )
        inputs = _make_inputs(
            np.random.default_rng(41),
            batch,
            seq_len,
            kvh,
            q_dim,
            k_dim,
            v_dim,
            d_k,
            d_v,
        )
        actual, expected = model_runner.run_sample(model, inputs)
        compare_outputs(actual, expected, atol=5e-3, rtol=1e-2)

    @pytest.mark.parametrize("seq_len", SEQ_LENS)
    def test_la_chunk_opt_shape(self, model_runner, seq_len):
        """LinearAttention with the chunk_opt prefill/decode footprint:

        Q     fp16 [1, S, 2048]   K     fp16 [1, S, 2048]
        V     fp16 [1, S, 4096]   state fp16 [1, 32, 128, 128]
        decay fp16 [1, S, 32]     beta  fp16 [1, S, 32]
        kv_num_heads=32, q_num_heads=16, scale=1.0,
        update_rule='gated_delta'.

        S = 1   -> decode regime (matches chunk_opt decode model)
        S = 128 -> moderate-prefill regime within the project-wide sweep cap.
        """
        model = _make_linear_attention_model(
            1,
            seq_len,
            CHUNK_OPT_Q_HEADS,
            CHUNK_OPT_KV_HEADS,
            CHUNK_OPT_Q_DIM,
            CHUNK_OPT_K_DIM,
            CHUNK_OPT_V_DIM,
            CHUNK_OPT_STATE_DK,
            CHUNK_OPT_STATE_DV,
            scale=1.0,
            update_rule="gated_delta",
        )

        rng = np.random.default_rng(37)
        inputs = _make_inputs(
            rng,
            1,
            seq_len,
            CHUNK_OPT_KV_HEADS,
            CHUNK_OPT_Q_DIM,
            CHUNK_OPT_K_DIM,
            CHUNK_OPT_V_DIM,
            CHUNK_OPT_STATE_DK,
            CHUNK_OPT_STATE_DV,
            # Long-T runs let the recurrent state accumulate; bring the
            # initial-state magnitude down a touch so fp16 doesn't
            # saturate at S=128.
            state_scale=0.05,
            qkv_scale=0.4,
        )

        actual, expected = model_runner.run_sample(model, inputs)
        # Two outputs: attention output (B, S, 4096) and updated state
        # (B, 32, 128, 128).  Both accumulate in fp32 inside the kernel
        # but are stored in fp16; long-S gated_delta drift means we keep
        # atol relaxed and rely on rtol + cosine for correctness.
        compare_outputs(
            actual,
            expected,
            atol=2e-1,
            rtol=1e-2,
            cos_threshold=0.999,
        )
