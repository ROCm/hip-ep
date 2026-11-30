#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Tests for the ONNX TensorScatter op (opset 24).

output = copy(past_cache); then for every batch b and update row t,
output[b, ..., w, ...] = update[b, ..., t, ...] along `axis`, with
w = write_indices[b] + t (mode "linear") or that modulo the cache length
(mode "circular"). write_indices is optional and defaults to zeros. Every
write position is distinct, so the result is bit-exact (atol=0).
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type


def _make_model(cache_shape, update_shape, dtype, with_indices, **attrs):
    elem = np_to_onnx_type(dtype)
    inputs = [
        helper.make_tensor_value_info("past", elem, list(cache_shape)),
        helper.make_tensor_value_info("update", elem, list(update_shape)),
    ]
    node_inputs = ["past", "update"]
    if with_indices:
        inputs.append(
            helper.make_tensor_value_info(
                "write_indices", np_to_onnx_type(np.int64), [cache_shape[0]]
            )
        )
        node_inputs.append("write_indices")
    out = helper.make_tensor_value_info("present", elem, list(cache_shape))
    node = helper.make_node("TensorScatter", node_inputs, ["present"], **attrs)
    model = make_model_from_nodes([node], inputs, [out], opset=24)
    # Opset 24 needs IR 11; newer onnx packages stamp a version ORT may not
    # load yet.
    model.ir_version = 11
    return model


def _ep_session(model_runner, model, path):
    """A session on the HIP EP alone, for runs that need I/O binding or must
    fail on the EP."""
    import onnx
    import onnxruntime as ort

    backend = model_runner.backend
    if not hasattr(backend, "_ep_device"):
        pytest.skip("requires the ORT EP backend and its GPU allocator")
    onnx.save(model, path)
    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options.add_provider_for_devices(
        [backend._ep_device], dict(backend._provider_options)
    )
    return ort.InferenceSession(str(path), sess_options=options)


class TestTensorScatter:
    @pytest.mark.parametrize("dtype", [np.float16, np.float32])
    def test_kv_cache_default_axis(self, model_runner, dtype):
        """[B, heads, max_seq, head_dim] cache, axis -2, per-batch positions."""
        cache_shape, update_shape = [2, 4, 16, 8], [2, 4, 3, 8]
        model = _make_model(cache_shape, update_shape, dtype, True)
        rng = np.random.default_rng(611)
        past = rng.standard_normal(cache_shape).astype(dtype)
        update = rng.standard_normal(update_shape).astype(dtype)
        write_indices = np.array([0, 13], np.int64)
        actual, expected = model_runner.run_sample(model, [past, update, write_indices])
        compare_outputs(actual, expected, atol=0)

    def test_axis1_rank3(self, model_runner):
        """[B, max_seq, hidden] cache scattered along axis 1."""
        cache_shape, update_shape = [2, 10, 12], [2, 3, 12]
        model = _make_model(cache_shape, update_shape, np.float32, True, axis=1)
        rng = np.random.default_rng(612)
        past = rng.standard_normal(cache_shape).astype(np.float32)
        update = rng.standard_normal(update_shape).astype(np.float32)
        write_indices = np.array([7, 2], np.int64)
        actual, expected = model_runner.run_sample(model, [past, update, write_indices])
        compare_outputs(actual, expected, atol=0)

    def test_circular_wraps(self, model_runner):
        """Rows written past the end wrap to the start of the cache."""
        cache_shape, update_shape = [1, 2, 8, 4], [1, 2, 4, 4]
        model = _make_model(
            cache_shape, update_shape, np.float16, True, mode="circular"
        )
        rng = np.random.default_rng(613)
        past = rng.standard_normal(cache_shape).astype(np.float16)
        update = rng.standard_normal(update_shape).astype(np.float16)
        write_indices = np.array([6], np.int64)
        actual, expected = model_runner.run_sample(model, [past, update, write_indices])
        compare_outputs(actual, expected, atol=0)

    def test_no_write_indices(self, model_runner):
        """Without write_indices every batch writes from row 0."""
        cache_shape, update_shape = [2, 1, 6, 5], [2, 1, 2, 5]
        model = _make_model(cache_shape, update_shape, np.float16, False)
        rng = np.random.default_rng(614)
        past = rng.standard_normal(cache_shape).astype(np.float16)
        update = rng.standard_normal(update_shape).astype(np.float16)
        actual, expected = model_runner.run_sample(model, [past, update])
        compare_outputs(actual, expected, atol=0)

    def test_shared_past_present(self, model_runner, tmp_path):
        """One GPU buffer bound as past and present, updated step by step.

        Decode binds the cache this way. Each step must write its rows in
        place and leave every other row as it was.
        """
        import onnxruntime as ort

        cache_shape, update_shape = [2, 4, 16, 8], [2, 4, 2, 8]
        session = _ep_session(
            model_runner,
            _make_model(cache_shape, update_shape, np.float16, True),
            tmp_path / "tensor_scatter_shared.onnx",
        )
        backend = model_runner.backend
        memory_info = backend._ep_device.memory_info(ort.OrtDeviceMemoryType.DEFAULT)
        assert memory_info is not None, "requires the HIP EP's GPU allocator"
        rng = np.random.default_rng(615)
        expected = rng.standard_normal(cache_shape).astype(np.float16)
        cache = ort.OrtValue.ortvalue_from_shape_and_type(
            cache_shape, np.float16, memory_info=memory_info
        )
        cache.update_inplace(expected)
        for positions in ([0, 5], [2, 7], [4, 14]):
            update = rng.standard_normal(update_shape).astype(np.float16)
            io = session.io_binding()
            io.bind_cpu_input("update", update)
            io.bind_cpu_input("write_indices", np.array(positions, np.int64))
            io.bind_ortvalue_input("past", cache)
            io.bind_ortvalue_output("present", cache)
            session.run_with_iobinding(io)
            io.synchronize_outputs()
            assert io.get_outputs()[0].data_ptr() == cache.data_ptr()
            for b, w in enumerate(positions):
                expected[b, :, w : w + update_shape[2]] = update[b]
            np.testing.assert_array_equal(io.copy_outputs_to_cpu()[0], expected)

    def test_linear_position_out_of_range(self, model_runner, tmp_path):
        """A linear write past the cache fails the run, as on ORT's CPU EP;
        an in-range run on the same session still succeeds."""
        cache_shape, update_shape = [2, 4, 16, 8], [2, 4, 2, 8]
        session = _ep_session(
            model_runner,
            _make_model(cache_shape, update_shape, np.float16, True),
            tmp_path / "tensor_scatter_range.onnx",
        )
        rng = np.random.default_rng(616)
        feeds = {
            "past": rng.standard_normal(cache_shape).astype(np.float16),
            "update": rng.standard_normal(update_shape).astype(np.float16),
        }
        with pytest.raises(Exception):
            session.run(None, {**feeds, "write_indices": np.array([0, 15], np.int64)})
        session.run(None, {**feeds, "write_indices": np.array([0, 14], np.int64)})
