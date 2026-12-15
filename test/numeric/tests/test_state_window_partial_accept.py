#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Repeated speculative partial acceptance with windowed recurrent state.

The model mirrors one hybrid layer: a CausalConvWithState and a
LinearAttention node, each with ``state_window = WINDOW``. A verify call runs
BLOCK tokens and leaves the state after every block token right-aligned in
its present window. After k of the BLOCK tokens are accepted, window slot
``WINDOW - BLOCK + k - 1`` of both states is promoted to slot ``WINDOW - 1``
with one batched ``hipdnn_ep_copy_state_slots`` call, and the next verify call
continues from that slot.

Every accepted output and every retained state must match a token-by-token
run of the unwindowed operators over only the accepted tokens. The schedule
mixes partial and full acceptances and ends with a full acceptance so the last
promotion is consumed. Past and present are bound either to separate device
buffers or to one shared device buffer. A head size of 8 runs LinearAttention
through the per-token windowed loop, 32 through the windowed burst kernel.
"""

import ctypes

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes

WINDOW = 8
BLOCK = 7
ACCEPTS = [3, 7, 1, 5, 2, 7]

BATCH = 1
CHANNELS = 16
KERNEL = 4
Q_HEADS = 2
KV_HEADS = 4
K_HEADS = 2
HEAD_DIMS = [8, 32]

CONV_STATE = [BATCH, CHANNELS, KERNEL - 1]
TOLERANCE = {"atol": 1e-2, "rtol": 1e-2}


def _la_state(head_dim):
    return [BATCH, KV_HEADS, head_dim, head_dim]


class SlotDescriptor(ctypes.Structure):
    _fields_ = [("base", ctypes.c_void_p), ("slot_bytes", ctypes.c_uint64)]


def _make_hybrid_model(seq_len, state_window, weight, bias, head_dim):
    tp = TensorProto.FLOAT16
    window = [state_window] if state_window > 0 else []

    def value(name, shape):
        return helper.make_tensor_value_info(name, tp, shape)

    inputs = [
        value("conv_input", [BATCH, CHANNELS, seq_len]),
        value("conv_past", window + CONV_STATE),
        value("query", [BATCH, seq_len, Q_HEADS * head_dim]),
        value("key", [BATCH, seq_len, K_HEADS * head_dim]),
        value("value", [BATCH, seq_len, KV_HEADS * head_dim]),
        value("la_past", window + _la_state(head_dim)),
        value("decay", [BATCH, seq_len, KV_HEADS]),
        value("beta", [BATCH, seq_len, KV_HEADS]),
    ]
    outputs = [
        value("conv_output", [BATCH, CHANNELS, seq_len]),
        value("conv_present", window + CONV_STATE),
        value("la_output", [BATCH, seq_len, KV_HEADS * head_dim]),
        value("la_present", window + _la_state(head_dim)),
    ]
    conv = helper.make_node(
        "CausalConvWithState",
        ["conv_input", "weight", "bias", "conv_past"],
        ["conv_output", "conv_present"],
        domain="com.microsoft",
        activation="silu",
        ndim=1,
        state_window=state_window,
    )
    attention = helper.make_node(
        "LinearAttention",
        ["query", "key", "value", "la_past", "decay", "beta"],
        ["la_output", "la_present"],
        domain="com.microsoft",
        q_num_heads=Q_HEADS,
        kv_num_heads=KV_HEADS,
        scale=1.0,
        state_window=state_window,
        update_rule="gated_delta",
    )
    model = make_model_from_nodes(
        [conv, attention],
        inputs,
        outputs,
        initializers=[
            numpy_helper.from_array(weight, name="weight"),
            numpy_helper.from_array(bias, name="bias"),
        ],
        opset=17,
        extra_opsets=[helper.make_opsetid("com.microsoft", 1)],
    )
    model.ir_version = min(model.ir_version, 13)
    return model


def _session(model_runner, model, name):
    subdir = model_runner._last_subdir or model_runner._next_subdir(name)
    path = subdir / f"{name}.onnx"
    onnx.save_model(model, path)
    return model_runner.backend.create_session(str(path))


def _block_inputs(rng, head_dim):
    def normal(shape, scale=0.5):
        return (rng.standard_normal(shape) * scale).astype(np.float16)

    # Scale Q and K so their per-head dot products stay O(1) at any head size.
    qk_scale = 0.5 * (8 / head_dim) ** 0.5
    return {
        "conv_input": normal([BATCH, CHANNELS, BLOCK]),
        "query": normal([BATCH, BLOCK, Q_HEADS * head_dim], qk_scale),
        "key": normal([BATCH, BLOCK, K_HEADS * head_dim], qk_scale),
        "value": normal([BATCH, BLOCK, KV_HEADS * head_dim]),
        "decay": rng.uniform(-1.0, 0.0, [BATCH, BLOCK, KV_HEADS]).astype(np.float16),
        "beta": rng.uniform(0.0, 1.0, [BATCH, BLOCK, KV_HEADS]).astype(np.float16),
    }


def _token(block, index):
    token = {"conv_input": block["conv_input"][:, :, index : index + 1]}
    for name in ["query", "key", "value", "decay", "beta"]:
        token[name] = block[name][:, index : index + 1]
    return token


def _gpu(array):
    return ort.OrtValue.ortvalue_from_numpy(array, device_type="gpu", vendor_id=0x1002)


def _copy_state_slots(model_runner):
    library_path = getattr(model_runner.backend, "_ep_dll", None)
    if library_path is None:
        pytest.skip("requires the ORT EP backend")
    copy = getattr(ctypes.CDLL(str(library_path)), "hipdnn_ep_copy_state_slots", None)
    if copy is None:
        pytest.skip("the EP does not export hipdnn_ep_copy_state_slots")
    copy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    copy.restype = ctypes.c_int
    return copy


class TestStateWindowPartialAccept:
    @pytest.mark.parametrize("head_dim", HEAD_DIMS, ids=lambda d: f"head_dim{d}")
    @pytest.mark.parametrize("shared_buffer", [False, True], ids=["separate", "shared"])
    def test_repeated_partial_accept(self, model_runner, shared_buffer, head_dim):
        if not hasattr(model_runner.backend, "create_session"):
            pytest.skip("backend does not expose an ORT session for IO binding")
        copy_state_slots = _copy_state_slots(model_runner)

        rng = np.random.default_rng(0x5107)
        weight = (rng.standard_normal([CHANNELS, 1, KERNEL]) * 0.5).astype(np.float16)
        bias = (rng.standard_normal([CHANNELS]) * 0.1).astype(np.float16)
        windowed = _session(
            model_runner,
            _make_hybrid_model(BLOCK, WINDOW, weight, bias, head_dim),
            f"partial_accept_windowed_d{head_dim}",
        )
        reference = _session(
            model_runner,
            _make_hybrid_model(1, 0, weight, bias, head_dim),
            f"partial_accept_reference_d{head_dim}",
        )

        conv_state = (rng.standard_normal(CONV_STATE) * 0.5).astype(np.float16)
        la_state = (rng.standard_normal(_la_state(head_dim)) * 0.1).astype(np.float16)

        def window(final_state):
            # Only the final slot is a valid past state; other slots hold noise
            # that must never be read.
            slots = rng.standard_normal([WINDOW, *final_state.shape])
            slots = slots.astype(np.float16)
            slots[-1] = final_state
            return slots

        count = 1 if shared_buffer else 2
        conv_buffers = [_gpu(window(conv_state)) for _ in range(count)]
        la_buffers = [_gpu(window(la_state)) for _ in range(count)]
        # The promotion kernel reads descriptors asynchronously on the provider
        # stream, so their device copies must outlive the launch.
        descriptor_buffers = []
        current = 0

        for step, accepted in enumerate(ACCEPTS):
            block = _block_inputs(rng, head_dim)
            present = current if shared_buffer else 1 - current

            binding = windowed.io_binding()
            for name, array in block.items():
                binding.bind_cpu_input(name, array)
            binding.bind_ortvalue_input("conv_past", conv_buffers[current])
            binding.bind_ortvalue_input("la_past", la_buffers[current])
            binding.bind_output("conv_output", "cpu")
            binding.bind_ortvalue_output("conv_present", conv_buffers[present])
            binding.bind_output("la_output", "cpu")
            binding.bind_ortvalue_output("la_present", la_buffers[present])
            windowed.run_with_iobinding(binding)
            binding.synchronize_outputs()
            conv_output, conv_window, la_output, la_window = (
                binding.copy_outputs_to_cpu()
            )
            bound = binding.get_outputs()
            assert bound[1].data_ptr() == conv_buffers[present].data_ptr()
            assert bound[3].data_ptr() == la_buffers[present].data_ptr()

            for token_index in range(accepted):
                feeds = _token(block, token_index)
                feeds["conv_past"] = conv_state
                feeds["la_past"] = la_state
                expected_conv, conv_state, expected_la, la_state = reference.run(
                    None, feeds
                )
                slot = WINDOW - BLOCK + token_index
                context = f"step {step}, accepted {accepted}, token {token_index}"
                np.testing.assert_allclose(
                    conv_output[:, :, token_index : token_index + 1],
                    expected_conv,
                    err_msg=f"conv output, {context}",
                    **TOLERANCE,
                )
                np.testing.assert_allclose(
                    la_output[:, token_index : token_index + 1],
                    expected_la,
                    err_msg=f"linear attention output, {context}",
                    **TOLERANCE,
                )
                np.testing.assert_allclose(
                    conv_window[slot],
                    conv_state,
                    err_msg=f"conv state slot {slot}, {context}",
                    **TOLERANCE,
                )
                np.testing.assert_allclose(
                    la_window[slot],
                    la_state,
                    err_msg=f"linear attention state slot {slot}, {context}",
                    **TOLERANCE,
                )

            source_slot = WINDOW - BLOCK + accepted - 1
            if source_slot != WINDOW - 1:
                windows = [conv_buffers[present], la_buffers[present]]
                host = (SlotDescriptor * 2)(
                    *[
                        SlotDescriptor(
                            buffer.data_ptr(),
                            int(np.prod(buffer.shape()[1:])) * np.float16().nbytes,
                        )
                        for buffer in windows
                    ]
                )
                descriptor_buffers.append(
                    _gpu(np.frombuffer(host, dtype=np.uint8).copy())
                )
                status = copy_state_slots(
                    descriptor_buffers[-1].data_ptr(),
                    ctypes.addressof(host),
                    len(windows),
                    source_slot,
                    WINDOW - 1,
                )
                assert status == 0, f"state-slot promotion failed with {status}"
            current = present
