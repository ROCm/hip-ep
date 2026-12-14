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


def _make_model(
    cache_shape, update_shape, dtype, with_indices, out_shape=None, **attrs
):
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
    out = helper.make_tensor_value_info("present", elem, list(out_shape or cache_shape))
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


def _bind_view(io, ep_device, name, base, byte_offset, shape, *, output=False):
    """Bind `shape` int64 elements at `base` + `byte_offset`, a view into the
    GPU allocation of the OrtValue `base`."""
    from onnxruntime.capi.onnxruntime_inference_collection import OrtDevice

    # IOBinding.bind_input/bind_output take no vendor id, and ORT has no data
    # transfer into the EP's AMD-vendor device from a vendor-less one.
    device = OrtDevice.make("gpu", 0, ep_device.device.vendor_id)._get_c_device()
    bind = io._iobinding.bind_output if output else io._iobinding.bind_input
    bind(name, device, np.int64, list(shape), base.data_ptr() + byte_offset)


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

    def test_batch_above_grid_limit(self, model_runner):
        """A batch above the 65535-block grid limit is strided over by the
        kernel instead of failing the run."""
        batch = 70000
        cache_shape, update_shape = [batch, 3, 2], [batch, 1, 2]
        model = _make_model(cache_shape, update_shape, np.float16, True, axis=1)
        rng = np.random.default_rng(623)
        past = rng.standard_normal(cache_shape).astype(np.float16)
        update = rng.standard_normal(update_shape).astype(np.float16)
        write_indices = rng.integers(0, 3, batch, dtype=np.int64)
        actual, expected = model_runner.run_sample(model, [past, update, write_indices])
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

    def test_dynamic_shape_mismatch(self, model_runner, tmp_path):
        """With independent dynamic batch dims, an update or write_indices
        whose batch differs from past fails the run instead of reading past
        the end of either buffer."""
        session = _ep_session(
            model_runner,
            _make_model(["B", 4, 16, 8], ["U", 4, 2, 8], np.float16, True),
            tmp_path / "tensor_scatter_dynamic.onnx",
        )
        rng = np.random.default_rng(617)
        past = rng.standard_normal([2, 4, 16, 8]).astype(np.float16)
        update = rng.standard_normal([2, 4, 2, 8]).astype(np.float16)
        with pytest.raises(Exception):
            session.run(
                None,
                {
                    "past": past,
                    "update": update[:1],
                    "write_indices": np.array([0, 3], np.int64),
                },
            )
        with pytest.raises(Exception):
            session.run(
                None,
                {
                    "past": past,
                    "update": update,
                    "write_indices": np.array([0], np.int64),
                },
            )
        (actual,) = session.run(
            None,
            {
                "past": past,
                "update": update,
                "write_indices": np.array([0, 3], np.int64),
            },
        )
        expected = past.copy()
        expected[0, :, 0:2] = update[0]
        expected[1, :, 3:5] = update[1]
        np.testing.assert_array_equal(actual, expected)

    def test_dynamic_trailing_dims_mismatch(self, model_runner, tmp_path):
        """Independent dynamic dims after the axis are compared one by one:
        an update [1, 2, 3, 4] against past [1, 8, 2, 6] fails the run,
        although both have 12 elements per row."""
        session = _ep_session(
            model_runner,
            _make_model([1, 8, "H", "D"], [1, 2, "G", "E"], np.float16, True, axis=1),
            tmp_path / "tensor_scatter_trailing.onnx",
        )
        rng = np.random.default_rng(620)
        past = rng.standard_normal([1, 8, 2, 6]).astype(np.float16)
        wi = np.array([3], np.int64)
        with pytest.raises(Exception):
            session.run(
                None,
                {
                    "past": past,
                    "update": rng.standard_normal([1, 2, 3, 4]).astype(np.float16),
                    "write_indices": wi,
                },
            )
        update = rng.standard_normal([1, 2, 2, 6]).astype(np.float16)
        (actual,) = session.run(
            None, {"past": past, "update": update, "write_indices": wi}
        )
        expected = past.copy()
        expected[0, 3:5] = update[0]
        np.testing.assert_array_equal(actual, expected)

    def test_static_output_dynamic_past(self, model_runner, tmp_path):
        """A static 16-row output over a dynamic past fails the run when past
        has another length, instead of copying past beyond the output."""
        session = _ep_session(
            model_runner,
            _make_model(
                [1, "S", 8], [1, 2, 8], np.float16, True, out_shape=[1, 16, 8], axis=1
            ),
            tmp_path / "tensor_scatter_static_out.onnx",
        )
        rng = np.random.default_rng(621)
        update = rng.standard_normal([1, 2, 8]).astype(np.float16)
        wi = np.array([5], np.int64)
        with pytest.raises(Exception):
            session.run(
                None,
                {
                    "past": rng.standard_normal([1, 32, 8]).astype(np.float16),
                    "update": update,
                    "write_indices": wi,
                },
            )
        past = rng.standard_normal([1, 16, 8]).astype(np.float16)
        (actual,) = session.run(
            None, {"past": past, "update": update, "write_indices": wi}
        )
        expected = past.copy()
        expected[0, 5:7] = update[0]
        np.testing.assert_array_equal(actual, expected)

    def test_empty_cache_rejects_rows(self, model_runner, tmp_path):
        """An empty cache takes no update rows: one row fails the run, in
        linear and circular mode alike."""
        rng = np.random.default_rng(622)
        feeds = {
            "past": np.zeros([1, 0, 8], np.float16),
            "update": rng.standard_normal([1, 1, 8]).astype(np.float16),
            "write_indices": np.array([0], np.int64),
        }
        for mode in ("linear", "circular"):
            session = _ep_session(
                model_runner,
                _make_model(
                    [1, "S", 8], [1, "U", 8], np.float16, True, axis=1, mode=mode
                ),
                tmp_path / f"tensor_scatter_empty_{mode}.onnx",
            )
            with pytest.raises(Exception):
                session.run(None, feeds)

    def test_large_write_index(self, model_runner, tmp_path):
        """A write position near INT64_MAX wraps correctly in circular mode
        and fails the run in linear mode, without overflowing."""
        cache_shape, update_shape = [1, 2, 10, 4], [1, 2, 2, 4]
        big = np.iinfo(np.int64).max
        rng = np.random.default_rng(618)
        past = rng.standard_normal(cache_shape).astype(np.float16)
        update = rng.standard_normal(update_shape).astype(np.float16)
        circular = _ep_session(
            model_runner,
            _make_model(cache_shape, update_shape, np.float16, True, mode="circular"),
            tmp_path / "tensor_scatter_big_circular.onnx",
        )
        (actual,) = circular.run(
            None,
            {
                "past": past,
                "update": update,
                "write_indices": np.array([big], np.int64),
            },
        )
        expected = past.copy()
        for t in range(update_shape[2]):
            expected[0, :, (big + t) % cache_shape[2]] = update[0, :, t]
        np.testing.assert_array_equal(actual, expected)
        linear = _ep_session(
            model_runner,
            _make_model(cache_shape, update_shape, np.float16, True),
            tmp_path / "tensor_scatter_big_linear.onnx",
        )
        with pytest.raises(Exception):
            linear.run(
                None,
                {
                    "past": past,
                    "update": update,
                    "write_indices": np.array([big - 1], np.int64),
                },
            )

    def test_update_aliasing_output(self, model_runner, tmp_path):
        """One GPU buffer bound as past, update and present fails the run:
        the rows would be overwritten before they are read."""
        import onnxruntime as ort

        cache_shape = [1, 2, 8, 4]
        session = _ep_session(
            model_runner,
            _make_model(cache_shape, cache_shape, np.float16, True, mode="circular"),
            tmp_path / "tensor_scatter_alias.onnx",
        )
        memory_info = model_runner.backend._ep_device.memory_info(
            ort.OrtDeviceMemoryType.DEFAULT
        )
        assert memory_info is not None, "requires the HIP EP's GPU allocator"
        cache = ort.OrtValue.ortvalue_from_shape_and_type(
            cache_shape, np.float16, memory_info=memory_info
        )
        cache.update_inplace(
            np.random.default_rng(619).standard_normal(cache_shape).astype(np.float16)
        )
        io = session.io_binding()
        io.bind_ortvalue_input("past", cache)
        io.bind_ortvalue_input("update", cache)
        io.bind_cpu_input("write_indices", np.array([1], np.int64))
        io.bind_ortvalue_output("present", cache)
        with pytest.raises(Exception):
            session.run_with_iobinding(io)

    def test_write_indices_aliasing_output(self, model_runner, tmp_path):
        """write_indices stored inside the output allocation fails the run:
        copying past would overwrite the positions before the kernel reads
        them. The same feeds with separate write_indices write row 2."""
        import onnxruntime as ort

        session = _ep_session(
            model_runner,
            _make_model([1, 4, 1], [1, 1, 1], np.int64, True, axis=1),
            tmp_path / "tensor_scatter_alias_indices.onnx",
        )
        ep_device = model_runner.backend._ep_device
        memory_info = ep_device.memory_info(ort.OrtDeviceMemoryType.DEFAULT)
        assert memory_info is not None, "requires the HIP EP's GPU allocator"
        cache = ort.OrtValue.ortvalue_from_shape_and_type(
            [1, 4, 1], np.int64, memory_info=memory_info
        )
        past = np.array([0, 20, 30, 40], np.int64).reshape(1, 4, 1)
        update = np.array([99], np.int64).reshape(1, 1, 1)
        for aliased in (True, False):
            cache.update_inplace(np.array([2, 7, 7, 7], np.int64).reshape(1, 4, 1))
            io = session.io_binding()
            io.bind_cpu_input("past", past)
            io.bind_cpu_input("update", update)
            if aliased:
                _bind_view(io, ep_device, "write_indices", cache, 0, [1])
            else:
                io.bind_cpu_input("write_indices", np.array([2], np.int64))
            io.bind_ortvalue_output("present", cache)
            if aliased:
                with pytest.raises(Exception):
                    session.run_with_iobinding(io)
                continue
            session.run_with_iobinding(io)
            io.synchronize_outputs()
            np.testing.assert_array_equal(
                io.copy_outputs_to_cpu()[0].ravel(), [0, 20, 99, 40]
            )

    def test_past_overlapping_output(self, model_runner, tmp_path):
        """A past that overlaps the output without being it fails the run,
        since the past copy would read rows it has already overwritten. A
        past directly behind the output in the same allocation still works."""
        import onnxruntime as ort

        rows = 8
        session = _ep_session(
            model_runner,
            _make_model([1, rows, 1], [1, 1, 1], np.int64, True, axis=1),
            tmp_path / "tensor_scatter_past_overlap.onnx",
        )
        ep_device = model_runner.backend._ep_device
        memory_info = ep_device.memory_info(ort.OrtDeviceMemoryType.DEFAULT)
        assert memory_info is not None, "requires the HIP EP's GPU allocator"
        pool = ort.OrtValue.ortvalue_from_shape_and_type(
            [2 * rows], np.int64, memory_info=memory_info
        )
        for past_row, fails in ((rows // 2, True), (rows, False)):
            pool.update_inplace(np.arange(2 * rows, dtype=np.int64))
            io = session.io_binding()
            _bind_view(io, ep_device, "past", pool, past_row * 8, [1, rows, 1])
            io.bind_cpu_input("update", np.array([99], np.int64).reshape(1, 1, 1))
            io.bind_cpu_input("write_indices", np.array([3], np.int64))
            _bind_view(io, ep_device, "present", pool, 0, [1, rows, 1], output=True)
            if fails:
                with pytest.raises(Exception):
                    session.run_with_iobinding(io)
                continue
            session.run_with_iobinding(io)
            io.synchronize_outputs()
            expected = np.arange(rows, 2 * rows, dtype=np.int64)
            expected[3] = 99
            np.testing.assert_array_equal(io.copy_outputs_to_cpu()[0].ravel(), expected)
