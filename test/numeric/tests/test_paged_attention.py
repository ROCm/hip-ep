#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Compiled FP16/INT8 paged attention with caller-bound GPU cache aliases."""

import ctypes
import gc
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes
from framework.ort_ep_backend import _parse_ep_options
from onnx import TensorProto, helper, numpy_helper
from onnx import TensorProto as TP

_OPSETS = dict(opset=22, extra_opsets=[helper.make_opsetid("com.microsoft", 1)])
_ATOL, _RTOL = 5e-3, 1e-2


@pytest.fixture(
    scope="module",
    params=[
        ("packed64", np.float16),
        ("separate256", np.float16),
        ("separate256", np.float32),
        ("int8", np.float32),
        ("int8_residual8", np.float32),
    ],
)
def paged_session(request, tmp_path_factory):
    yield from _paged_session(request, tmp_path_factory, request.param)


@pytest.fixture(scope="module")
def wide_paged_session(request, tmp_path_factory):
    yield from _paged_session(
        request, tmp_path_factory, ("int8_residual8", np.float32, 64, 8)
    )


def _paged_session(request, tmp_path_factory, parameters):
    layout, dtype = parameters[:2]
    separate = layout != "packed64"
    quantized = layout.startswith("int8")
    residual_bits = 8 if layout == "int8_residual8" else 0
    cache_dtype = TensorProto.INT8 if quantized else TensorProto.FLOAT16
    activation = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    heads, kv_heads, head_size = (24, 4, 256) if separate else (14, 2, 64)
    if len(parameters) == 4:
        heads, kv_heads = parameters[2:]
    output_width = heads * head_size
    cache_shape = [
        "blocks",
        "page_size",
        kv_heads,
        head_size * (2 if residual_bits else 1),
    ]
    library = request.config.getoption("--ep-dll")
    if not library:
        pytest.skip("--ep-dll is required")
    if os.environ.get("HIPDNN_EP_STRICT") != "1":
        pytest.fail("PagedAttention qualification requires HIPDNN_EP_STRICT=1")
    provider = request.config.getoption("--ep-name") + (
        f"_paged_{layout}_{dtype.__name__}_{heads}_{kv_heads}"
    )
    ort.register_execution_provider_library(provider, str(Path(library).resolve()))
    devices = [device for device in ort.get_ep_devices() if device.ep_name == provider]
    assert len(devices) == 1
    device = devices[0]
    root = tmp_path_factory.mktemp("paged_attention")
    shapes = {
        "query": (activation, ["tokens", output_width if separate else 1152]),
        "past_key": (cache_dtype, cache_shape),
        "past_value": (cache_dtype, cache_shape),
        "cumulative": (TensorProto.INT32, ["batch_plus_one"]),
        "past": (TensorProto.INT32, ["batch"]),
        "table": (TensorProto.INT32, ["batch", "columns"]),
        "cos": (TensorProto.FLOAT16, ["rotary_length", 32]),
        "sin": (TensorProto.FLOAT16, ["rotary_length", 32]),
    }
    if separate:
        del shapes["cos"], shapes["sin"]
        shapes["key"] = (activation, ["key_tokens", kv_heads * head_size])
        shapes["value"] = (activation, ["value_tokens", kv_heads * head_size])
    attributes = {}
    if quantized:
        shapes["key_scale"] = (TensorProto.FLOAT, [kv_heads, 1, head_size])
        shapes["value_scale"] = (TensorProto.FLOAT, [kv_heads, 1, head_size])
        attributes = {"k_quant_type": "PER_CHANNEL", "v_quant_type": "PER_CHANNEL"}
        if residual_bits:
            attributes["kv_cache_residual_bits"] = residual_bits
    node = helper.make_node(
        "PagedAttention",
        [
            "query",
            "key" if separate else "",
            "value" if separate else "",
            "past_key",
            "past_value",
            "cumulative",
            "past",
            "table",
            "" if separate else "cos",
            "" if separate else "sin",
            *(["", "", "", "", "key_scale", "value_scale"] if quantized else []),
        ],
        ["output", "present_key", "present_value"],
        domain="com.microsoft",
        num_heads=heads,
        kv_num_heads=kv_heads,
        do_rotary=0 if separate else 1,
        **attributes,
    )
    graph = helper.make_graph(
        [node],
        "paged_attention",
        [
            helper.make_tensor_value_info(name, dtype, shape)
            for name, (dtype, shape) in shapes.items()
        ],
        [
            helper.make_tensor_value_info(
                "output", activation, ["tokens", output_width]
            ),
            helper.make_tensor_value_info("present_key", cache_dtype, cache_shape),
            helper.make_tensor_value_info("present_value", cache_dtype, cache_shape),
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 21),
            helper.make_opsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 10
    onnx.checker.check_model(model)
    model_path = root / "paged.onnx"
    onnx.save(model, model_path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options.add_session_config_entry("session.use_env_allocators", "1")
    options.add_provider_for_devices(
        [device], _parse_ep_options(request.config.getoption("--ep-option"))
    )
    options.enable_profiling = True
    options.profile_file_prefix = str(root / "ort")
    session = ort.InferenceSession(str(model_path), sess_options=options)
    context = {
        "session": session,
        "device": device,
        "separate": separate,
        "dtype": dtype,
        "quantized": quantized,
        "residual_bits": residual_bits,
    }
    yield context
    events = json.loads(Path(session.end_profiling()).read_text())
    assigned = {
        event["args"]["provider"]
        for event in events
        if "provider" in event.get("args", {})
    }
    assert assigned == {provider}
    context.clear()
    del session, options, device, devices
    gc.collect()
    ort.unregister_execution_provider_library(provider)


def rotate(values, cosine, sine):
    source = values.astype(np.float32)
    partner = np.concatenate([-source[..., 32:], source[..., :32]], axis=-1)
    return (source * np.tile(cosine, 2) + partner * np.tile(sine, 2)).astype(np.float16)


def make_inputs(
    prefixes,
    lengths,
    separate=False,
    dtype=np.float16,
    quantized=False,
    residual_bits=0,
    head_geometry=None,
    page_size=256,
):
    heads, kv_heads, head_size = head_geometry or (
        (24, 4, 256) if separate else (14, 2, 64)
    )
    rng = np.random.default_rng(1701)
    columns = max(
        16, (max(p + q for p, q in zip(prefixes, lengths)) + page_size - 1) // page_size
    )
    capacity = max(2, len(prefixes))
    blocks = capacity * columns
    table = (
        rng.permutation(blocks)
        .astype(np.int32)
        .reshape(capacity, columns)[: len(prefixes)]
    )
    cache_dtype = np.int8 if quantized else np.float16
    cache_width = head_size * (2 if residual_bits else 1)
    key = np.full(
        (blocks, page_size, kv_heads, cache_width),
        -128 if quantized else np.nan,
        cache_dtype,
    )
    value = np.full_like(key, -128 if quantized else np.nan)
    for row, prefix in enumerate(prefixes):
        for position in range(prefix):
            slot = (table[row, position // page_size], position % page_size)
            if quantized:
                key[slot] = rng.integers(
                    -64, 64, (kv_heads, cache_width), dtype=np.int8
                )
                value[slot] = rng.integers(
                    -64, 64, (kv_heads, cache_width), dtype=np.int8
                )
            else:
                key[slot] = rng.normal(0, 0.3, (kv_heads, head_size))
                value[slot] = rng.normal(0, 0.3, (kv_heads, head_size))
    angle = np.arange(4096, dtype=np.float32)[:, None] * (
        10000.0 ** (-np.arange(32, dtype=np.float32) / 32)
    )
    inputs = {
        "query": rng.normal(
            0,
            0.3,
            (sum(lengths), (heads if separate else heads + 2 * kv_heads) * head_size),
        ).astype(dtype),
        "past_key": key,
        "past_value": value,
        "cumulative": np.cumsum([0, *lengths], dtype=np.int32),
        "past": np.array(prefixes, np.int32),
        "table": table,
        "cos": np.cos(angle).astype(np.float16),
        "sin": np.sin(angle).astype(np.float16),
    }
    if separate:
        del inputs["cos"], inputs["sin"]
        for name in ("key", "value"):
            inputs[name] = rng.normal(
                0, 0.3, (sum(lengths), kv_heads * head_size)
            ).astype(dtype)
    if quantized:
        for name in ("key_scale", "value_scale"):
            inputs[name] = rng.uniform(0.003, 0.03, (kv_heads, 1, head_size)).astype(
                np.float32
            )
    return inputs


def reference(inputs, scale=None):
    separate = "key" in inputs
    quantized = "key_scale" in inputs
    heads, kv_heads, head_size = (24, 4, 256) if separate else (14, 2, 64)
    if separate:
        heads = inputs["query"].shape[1] // head_size
        kv_heads = inputs["past_key"].shape[2]
    residual = quantized and inputs["past_key"].shape[-1] == 2 * head_size
    key = inputs["past_key"].copy()
    value = inputs["past_value"].copy()
    page_size = key.shape[1]
    output = []
    for row, prefix in enumerate(inputs["past"]):
        start, end = inputs["cumulative"][row : row + 2]
        for token in range(start, end):
            position = int(prefix + token - start)
            slot = (inputs["table"][row, position // page_size], position % page_size)
            if separate:
                for cache, kind in ((key, "key"), (value, "value")):
                    values = inputs[kind][token].reshape(kv_heads, head_size)
                    if quantized:
                        scale = inputs[f"{kind}_scale"].reshape(kv_heads, head_size)
                        if residual:
                            codes = np.rint(
                                np.clip(values / (scale / 256), -32768, 32767)
                            ).astype(np.int32)
                            values = np.concatenate(
                                [codes // 256, codes % 256 - 128], axis=-1
                            ).astype(np.int8)
                        else:
                            values = np.rint(np.clip(values / scale, -128, 127)).astype(
                                np.int8
                            )
                    cache[slot] = values
                query = (
                    inputs["query"][token].reshape(heads, head_size).astype(np.float32)
                )
            else:
                qkv = inputs["query"][token].reshape(18, 64)
                cosine = inputs["cos"][position].astype(np.float32)
                sine = inputs["sin"][position].astype(np.float32)
                key[slot] = rotate(qkv[14:16], cosine, sine)
                value[slot] = qkv[16:]
                query = rotate(qkv[:14], cosine, sine).astype(np.float32)
            positions = np.arange(position + 1)
            pages = inputs["table"][row, positions // page_size]
            if quantized:
                keys = key[pages, positions % page_size].astype(np.float32)
                values = value[pages, positions % page_size].astype(np.float32)
                if residual:
                    keys = 256 * keys[..., :head_size] + keys[..., head_size:] + 128
                    values = (
                        256 * values[..., :head_size] + values[..., head_size:] + 128
                    )
                keys *= inputs["key_scale"].reshape(kv_heads, head_size) / (
                    256 if residual else 1
                )
                values *= inputs["value_scale"].reshape(kv_heads, head_size) / (
                    256 if residual else 1
                )
                scores = np.einsum(
                    "hgd,lhd->hgl",
                    query.reshape(kv_heads, heads // kv_heads, head_size),
                    keys,
                ) / np.sqrt(head_size)
                scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
                scores /= scores.sum(axis=-1, keepdims=True)
                output.append(
                    np.einsum("hgl,lhd->hgd", scores, values).reshape(heads * head_size)
                )
                continue
            keys = (
                key[pages, positions % page_size]
                .astype(np.float32)
                .repeat(heads // kv_heads, axis=1)
            )
            values = (
                value[pages, positions % page_size]
                .astype(np.float32)
                .repeat(heads // kv_heads, axis=1)
            )
            scores = np.einsum("hd,lhd->hl", query, keys)
            scores = scores / np.sqrt(head_size) if scale is None else scores * scale
            scores = np.exp(scores - scores.max(axis=1, keepdims=True))
            scores /= scores.sum(axis=1, keepdims=True)
            output.append(
                np.einsum("hl,lhd->hd", scores, values).reshape(heads * head_size)
            )
    return np.asarray(output, dtype=inputs["query"].dtype), key, value


def bind(session, device, inputs):
    memory = device.memory_info(ort.OrtDeviceMemoryType.DEFAULT)
    tensors = {}
    binding = session.io_binding()
    for name, data in inputs.items():
        tensor = ort.OrtValue.ortvalue_from_shape_and_type(
            data.shape, data.dtype, memory_info=memory
        )
        tensor.update_inplace(data)
        binding.bind_ortvalue_input(name, tensor)
        tensors[name] = tensor
    output = ort.OrtValue.ortvalue_from_shape_and_type(
        [len(inputs["query"]), inputs["query"].shape[1] if "key" in inputs else 896],
        inputs["query"].dtype,
        memory_info=memory,
    )
    output.update_inplace(np.full(output.shape(), np.nan, inputs["query"].dtype))
    binding.bind_ortvalue_output("output", output)
    binding.bind_ortvalue_output("present_key", tensors["past_key"])
    binding.bind_ortvalue_output("present_value", tensors["past_value"])
    return binding, tensors, output


@pytest.mark.parametrize("elements", [1024, 5 * 1024 * 1024])
@pytest.mark.parametrize(
    "memory_type,expected",
    [
        (ort.OrtDeviceMemoryType.DEFAULT, 2),
        (ort.OrtDeviceMemoryType.HOST_ACCESSIBLE, 1),
    ],
)
def test_allocator_memory_placement(paged_session, memory_type, expected, elements):
    inputs = make_inputs(
        [0],
        [1],
        paged_session["separate"],
        paged_session["dtype"],
        paged_session["quantized"],
        paged_session["residual_bits"],
    )
    binding, _, _ = bind(paged_session["session"], paged_session["device"], inputs)
    paged_session["session"].run_with_iobinding(binding)
    hip = ctypes.CDLL(
        os.environ.get(
            "HIP_RUNTIME_LIBRARY",
            "amdhip64.dll" if os.name == "nt" else "libamdhip64.so",
        )
    )
    hip.hipPointerGetAttribute.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    memory = paged_session["device"].memory_info(memory_type)
    for iteration in range(2):
        tensor = ort.OrtValue.ortvalue_from_shape_and_type(
            [elements], np.float32, memory_info=memory
        )
        actual = ctypes.c_int()
        # HIP_POINTER_ATTRIBUTE_MEMORY_TYPE distinguishes device from mapped host.
        assert (
            hip.hipPointerGetAttribute(
                ctypes.byref(actual), 2, ctypes.c_void_p(tensor.data_ptr())
            )
            == 0
        )
        assert actual.value == expected
        data = np.full(elements, iteration + 0.25, dtype=np.float32)
        if memory_type == ort.OrtDeviceMemoryType.HOST_ACCESSIBLE:
            host = np.ctypeslib.as_array(
                (ctypes.c_float * elements).from_address(tensor.data_ptr())
            )
            host[:] = data
            np.testing.assert_array_equal(host, data)
            del host
        else:
            tensor.update_inplace(data)
            np.testing.assert_array_equal(tensor.numpy(), data)
        del tensor
        gc.collect()


def test_int8_single_query_matches_packed_peer(paged_session, monkeypatch):
    if not paged_session["quantized"]:
        pytest.skip("INT8-cache query reuse only")
    monkeypatch.setenv("HIPDNN_EP_EXPERIMENTAL_PAGED_DECODE", "0")
    session, device = paged_session["session"], paged_session["device"]
    packed = make_inputs(
        [31, 17],
        [1, 1],
        separate=True,
        dtype=np.float32,
        quantized=True,
        residual_bits=paged_session["residual_bits"],
    )
    single = packed.copy()
    for name in ("query", "key", "value", "past", "table"):
        single[name] = packed[name][:1]
    single["cumulative"] = np.array([0, 1], dtype=np.int32)

    results = []
    for inputs in (single, packed):
        binding, tensors, output = bind(session, device, inputs)
        session.run_with_iobinding(binding)
        results.append(
            (
                output.numpy(),
                tensors["past_key"].numpy(),
                tensors["past_value"].numpy(),
            )
        )
    np.testing.assert_allclose(
        results[0][0], reference(single)[0], atol=0.000002, rtol=0.00002
    )
    np.testing.assert_array_equal(results[0][0], results[1][0][:1])
    for index in (1, 2):
        pages = single["table"][0]
        np.testing.assert_array_equal(
            results[0][index][pages], results[1][index][pages]
        )


@pytest.mark.parametrize(
    "prefixes,lengths",
    [
        ([0], [7]),
        ([255, 510], [3, 5]),
        ([13, 253], [31, 33]),
        ([4095, 127], [1, 128]),
    ],
)
def test_paged_attention_aliases(paged_session, prefixes, lengths):
    session, device = paged_session["session"], paged_session["device"]
    inputs = make_inputs(
        prefixes,
        lengths,
        paged_session["separate"],
        paged_session["dtype"],
        paged_session["quantized"],
        paged_session["residual_bits"],
    )
    expected, key, value = reference(inputs)
    binding, tensors, output = bind(session, device, inputs)
    session.run_with_iobinding(binding)
    actual = binding.get_outputs()
    assert actual[1].data_ptr() == tensors["past_key"].data_ptr()
    assert actual[2].data_ptr() == tensors["past_value"].data_ptr()
    tolerance = 0.00002 if paged_session["dtype"] == np.float32 else 0.005
    np.testing.assert_allclose(
        output.numpy(), expected, atol=tolerance / 10, rtol=tolerance
    )
    np.testing.assert_allclose(
        tensors["past_key"].numpy(), key, atol=0.0005, rtol=0.005, equal_nan=True
    )
    np.testing.assert_array_equal(tensors["past_value"].numpy(), value)


@pytest.mark.parametrize("paged_session", [("packed64", np.float16)], indirect=True)
def test_packed_rope_distinct_cache_outputs(paged_session):
    session, device = paged_session["session"], paged_session["device"]
    inputs = make_inputs([255, 510], [3, 5])
    expected, key, value = reference(inputs)
    binding, tensors, output = bind(session, device, inputs)
    memory = device.memory_info(ort.OrtDeviceMemoryType.DEFAULT)
    present = []
    for name in ("key", "value"):
        source = inputs[f"past_{name}"]
        target = ort.OrtValue.ortvalue_from_shape_and_type(
            source.shape, source.dtype, memory_info=memory
        )
        target.update_inplace(np.zeros_like(source))
        binding.bind_ortvalue_output(f"present_{name}", target)
        present.append(target)

    session.run_with_iobinding(binding)
    np.testing.assert_allclose(output.numpy(), expected, atol=0.0005, rtol=0.005)
    np.testing.assert_allclose(present[0].numpy(), key, atol=0.0005, rtol=0.005)
    np.testing.assert_array_equal(present[1].numpy(), value)
    for name in ("past_key", "past_value"):
        np.testing.assert_array_equal(tensors[name].numpy(), inputs[name])


@pytest.mark.parametrize("prefix,length", [(0, 16), (15, 17), (250, 33), (4094, 17)])
@pytest.mark.parametrize("enabled", ["0", "1"])
def test_fp16_cache_attention_prefill_tiles(
    paged_session, prefix, length, enabled, monkeypatch
):
    if not paged_session["separate"] or paged_session["quantized"]:
        pytest.skip("Separate Q/K/V with FP16 cache only")
    monkeypatch.setenv("HIPDNN_EP_EXPERIMENTAL_PAGED_WMMA", enabled)
    inputs = make_inputs([prefix], [length], True, paged_session["dtype"])
    inputs["query"] *= 8
    expected, key, value = reference(inputs)
    binding, tensors, output = bind(
        paged_session["session"], paged_session["device"], inputs
    )
    paged_session["session"].run_with_iobinding(binding)
    tolerance = 0.00002 if paged_session["dtype"] == np.float32 else 0.005
    np.testing.assert_allclose(
        output.numpy(), expected, atol=tolerance / 10, rtol=tolerance
    )
    np.testing.assert_array_equal(tensors["past_key"].numpy(), key)
    np.testing.assert_array_equal(tensors["past_value"].numpy(), value)


@pytest.mark.parametrize("delta", [18, 24, 32])
def test_fp16_cache_attention_prefill_small_probabilities(
    paged_session, delta, monkeypatch
):
    if not paged_session["separate"] or paged_session["quantized"]:
        pytest.skip("Separate Q/K/V with FP16 cache only")
    monkeypatch.setenv("HIPDNN_EP_EXPERIMENTAL_PAGED_WMMA", "1")
    inputs = make_inputs([0], [17], True, paged_session["dtype"])
    inputs["query"].fill(0)
    inputs["query"].reshape(17, 24, 256)[:, :, 0] = 16
    inputs["key"].fill(0)
    inputs["key"].reshape(17, 4, 256)[:, :, 0] = -delta
    inputs["key"][0] = 0
    inputs["value"].fill(60000)
    inputs["value"][0] = 0
    expected, _, _ = reference(inputs)
    binding, _, output = bind(paged_session["session"], paged_session["device"], inputs)
    paged_session["session"].run_with_iobinding(binding)
    np.testing.assert_allclose(output.numpy(), expected, atol=0.000002, rtol=0.001)


@pytest.mark.parametrize("page_size", [16, 32, 512])
def test_fp16_cache_attention_prefill_page_sizes(paged_session, page_size, monkeypatch):
    if not paged_session["separate"] or paged_session["quantized"]:
        pytest.skip("Separate Q/K/V with FP16 cache only")
    monkeypatch.setenv("HIPDNN_EP_EXPERIMENTAL_PAGED_WMMA", "1")
    inputs = make_inputs([31], [19], True, paged_session["dtype"], page_size=page_size)
    expected, key, value = reference(inputs)
    binding, tensors, output = bind(
        paged_session["session"], paged_session["device"], inputs
    )
    paged_session["session"].run_with_iobinding(binding)
    tolerance = 0.00002 if paged_session["dtype"] == np.float32 else 0.005
    np.testing.assert_allclose(
        output.numpy(), expected, atol=tolerance / 10, rtol=tolerance
    )
    np.testing.assert_array_equal(tensors["past_key"].numpy(), key)
    np.testing.assert_array_equal(tensors["past_value"].numpy(), value)


@pytest.mark.parametrize("page_size", [16, 32, 256, 512])
def test_fp16_cache_attention_grouped_wmma(paged_session, page_size, monkeypatch):
    if (
        not paged_session["separate"]
        or paged_session["quantized"]
        or paged_session["dtype"] != np.float16
    ):
        pytest.skip("Separate FP16 Q/K/V with FP16 cache only")
    monkeypatch.setenv("HIPDNN_EP_EXPERIMENTAL_PAGED_WMMA", "1")
    monkeypatch.setenv("HIPDNN_EP_PAGED_WMMA_LAYOUT", "16x2")
    inputs = make_inputs([page_size - 1], [19], True, np.float16, page_size=page_size)
    inputs["query"] *= 20
    expected, key, value = reference(inputs)
    binding, tensors, output = bind(
        paged_session["session"], paged_session["device"], inputs
    )
    paged_session["session"].run_with_iobinding(binding)
    np.testing.assert_allclose(output.numpy(), expected, atol=0.0005, rtol=0.005)
    np.testing.assert_array_equal(tensors["past_key"].numpy(), key)
    np.testing.assert_array_equal(tensors["past_value"].numpy(), value)


@pytest.mark.parametrize("invalid", ["page", "duplicate", "cumulative", "context"])
def test_fp16_cache_attention_prefill_invalid_is_atomic(
    paged_session, invalid, monkeypatch
):
    if not paged_session["separate"] or paged_session["quantized"]:
        pytest.skip("Separate Q/K/V with FP16 cache only")
    monkeypatch.setenv("HIPDNN_EP_EXPERIMENTAL_PAGED_WMMA", "1")
    inputs = make_inputs([255], [17], True, paged_session["dtype"])
    if invalid == "page":
        inputs["table"][0, 0] = len(inputs["past_key"])
    elif invalid == "duplicate":
        inputs["table"][0, 1] = inputs["table"][0, 0]
    elif invalid == "cumulative":
        inputs["cumulative"][1] = 16
    else:
        inputs["past"][0] = 32768
    binding, tensors, output = bind(
        paged_session["session"], paged_session["device"], inputs
    )
    with pytest.raises(RuntimeError, match="inference_compute .* failed with code: -1"):
        paged_session["session"].run_with_iobinding(binding)
    np.testing.assert_array_equal(tensors["past_key"].numpy(), inputs["past_key"])
    np.testing.assert_array_equal(tensors["past_value"].numpy(), inputs["past_value"])
    assert np.isnan(output.numpy()).all()


@pytest.mark.parametrize(
    "prefixes,lengths",
    [
        ([4094], [4]),
        ([8191], [2]),
        ([16383], [2]),
        ([32766], [2]),
        ([4095, 8191], [2, 3]),
    ],
)
def test_fp16_cache_attention_long_context(paged_session, prefixes, lengths):
    if not paged_session["separate"] or paged_session["quantized"]:
        pytest.skip("Separate Q/K/V with FP16 cache only")
    inputs = make_inputs(prefixes, lengths, True, paged_session["dtype"])
    inputs["query"] *= 20
    expected, key, value = reference(inputs)
    binding, tensors, output = bind(
        paged_session["session"], paged_session["device"], inputs
    )
    paged_session["session"].run_with_iobinding(binding)
    tolerance = 0.00002 if paged_session["dtype"] == np.float32 else 0.005
    np.testing.assert_allclose(
        output.numpy(), expected, atol=tolerance / 10, rtol=tolerance
    )
    np.testing.assert_array_equal(tensors["past_key"].numpy(), key)
    np.testing.assert_array_equal(tensors["past_value"].numpy(), value)


@pytest.mark.parametrize("last_key", [-8, 8])
def test_fp16_cache_attention_long_context_softmax(paged_session, last_key):
    if not paged_session["separate"] or paged_session["quantized"]:
        pytest.skip("Separate Q/K/V with FP16 cache only")
    inputs = make_inputs([4096], [1], True, paged_session["dtype"])
    inputs["query"].fill(1)
    inputs["key"].fill(last_key)
    expected, _, _ = reference(inputs)
    binding, _, output = bind(paged_session["session"], paged_session["device"], inputs)
    paged_session["session"].run_with_iobinding(binding)
    tolerance = 0.00002 if paged_session["dtype"] == np.float32 else 0.005
    np.testing.assert_allclose(
        output.numpy(), expected, atol=tolerance / 10, rtol=tolerance
    )


def test_fp16_cache_attention_rejects_context_above_32k(paged_session):
    if not paged_session["separate"] or paged_session["quantized"]:
        pytest.skip("Separate Q/K/V with FP16 cache only")
    inputs = make_inputs([32768], [1], True, paged_session["dtype"])
    binding, tensors, output = bind(
        paged_session["session"], paged_session["device"], inputs
    )
    with pytest.raises(RuntimeError, match="inference_compute .* failed with code: -1"):
        paged_session["session"].run_with_iobinding(binding)
    np.testing.assert_array_equal(tensors["past_key"].numpy(), inputs["past_key"])
    np.testing.assert_array_equal(tensors["past_value"].numpy(), inputs["past_value"])
    assert np.isnan(output.numpy()).all()


@pytest.mark.parametrize(
    "prefix,length",
    [
        (4094, 4),
        (8191, 2),
        (8191, 17),
        (16383, 2),
        (32766, 2),
        (32752, 16),
        (32768, 1),
    ],
)
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_fp16_cache_attention_long_context_direct(prefix, length, dtype, monkeypatch):
    if not os.environ.get("HIP_CUSTOM_KERNEL_LIBRARY"):
        pytest.skip(
            "Set HIP_CUSTOM_KERNEL_LIBRARY to the device's custom-kernel library"
        )
    monkeypatch.setenv("HIPDNN_EP_EXPERIMENTAL_PAGED_WMMA", "1")
    # A fresh process avoids reusing HIP modules unloaded by the EP's JIT.
    code = (
        "import runpy, sys, numpy as np; sys.path.insert(0, sys.argv[1]); "
        "runpy.run_path(sys.argv[2])['_run_fp16_cache_attention_long_context_direct']"
        "(int(sys.argv[3]), int(sys.argv[4]), np.dtype(sys.argv[5]).type)"
    )
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(Path(__file__).resolve().parents[1]),
            str(Path(__file__).resolve()),
            str(prefix),
            str(length),
            np.dtype(dtype).name,
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert child.returncode == 0, child.stdout + child.stderr


@pytest.mark.parametrize(
    "scale,unaligned",
    [(0.03125, ""), (0.125, "query"), (0.0625, "past_key"), (0.03125, "past_value")],
)
def test_fp16_cache_attention_prefill_direct_scale_alignment(
    scale, unaligned, monkeypatch
):
    if not os.environ.get("HIP_CUSTOM_KERNEL_LIBRARY"):
        pytest.skip(
            "Set HIP_CUSTOM_KERNEL_LIBRARY to the device's custom-kernel library"
        )
    monkeypatch.setenv("HIPDNN_EP_EXPERIMENTAL_PAGED_WMMA", "1")
    code = (
        "import runpy, sys, numpy as np; sys.path.insert(0, sys.argv[1]); "
        "runpy.run_path(sys.argv[2])['_run_fp16_cache_attention_long_context_direct']"
        "(31, 17, np.float16, float(sys.argv[3]), sys.argv[4])"
    )
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(Path(__file__).resolve().parents[1]),
            str(Path(__file__).resolve()),
            str(scale),
            unaligned,
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert child.returncode == 0, child.stdout + child.stderr


@pytest.mark.parametrize("prefix,scale", [(257, 0.03125), (2049, 0.125)])
def test_fp16_cache_attention_grouped_wmma_long_context(prefix, scale, monkeypatch):
    if not os.environ.get("HIP_CUSTOM_KERNEL_LIBRARY"):
        pytest.skip(
            "Set HIP_CUSTOM_KERNEL_LIBRARY to the device's custom-kernel library"
        )
    monkeypatch.setenv("HIPDNN_EP_EXPERIMENTAL_PAGED_WMMA", "1")
    monkeypatch.setenv("HIPDNN_EP_PAGED_WMMA_LAYOUT", "16x2")
    _run_grouped_attention_in_subprocess(prefix, scale, 24, 4)


def test_fp16_cache_attention_grouped_wmma_odd_ratio_fallback(monkeypatch):
    if not os.environ.get("HIP_CUSTOM_KERNEL_LIBRARY"):
        pytest.skip(
            "Set HIP_CUSTOM_KERNEL_LIBRARY to the device's custom-kernel library"
        )
    monkeypatch.setenv("HIPDNN_EP_EXPERIMENTAL_PAGED_WMMA", "1")
    monkeypatch.setenv("HIPDNN_EP_PAGED_WMMA_LAYOUT", "16x2")
    _run_grouped_attention_in_subprocess(31, 0, 3, 1)


def test_fp16_cache_attention_invalid_wmma_layout_is_atomic(monkeypatch):
    if not os.environ.get("HIP_CUSTOM_KERNEL_LIBRARY"):
        pytest.skip(
            "Set HIP_CUSTOM_KERNEL_LIBRARY to the device's custom-kernel library"
        )
    monkeypatch.setenv("HIPDNN_EP_EXPERIMENTAL_PAGED_WMMA", "1")
    monkeypatch.setenv("HIPDNN_EP_PAGED_WMMA_LAYOUT", "invalid")
    _run_grouped_attention_in_subprocess(31, 0, 24, 4, launch_error=True)


def _run_grouped_attention_in_subprocess(
    prefix, scale, heads, kv_heads, launch_error=False
):
    code = (
        "import runpy, sys, numpy as np; sys.path.insert(0, sys.argv[1]); "
        "runpy.run_path(sys.argv[2])['_run_fp16_cache_attention_long_context_direct']"
        "(int(sys.argv[3]), 19, np.float16, float(sys.argv[4]), "
        "geometry=(int(sys.argv[5]), int(sys.argv[6]), 256), "
        "launch_error=bool(int(sys.argv[7])))"
    )
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(Path(__file__).resolve().parents[1]),
            str(Path(__file__).resolve()),
            str(prefix),
            str(scale),
            str(heads),
            str(kv_heads),
            str(int(launch_error)),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert child.returncode == 0, child.stdout + child.stderr


@pytest.mark.parametrize("layout", ["16x1", "16x2"])
@pytest.mark.parametrize(
    "prefix,length,multiplier,unaligned",
    [
        (0, 1, 20, ""),
        (0, 8, 1, ""),
        (15, 8, 20, ""),
        (255, 7, 0, ""),
        (4095, 8, 20, ""),
        (32760, 8, 1, ""),
        (32767, 1, 0, ""),
        (32768, 1, 20, ""),
        (63, 3, 20, "query"),
        (63, 3, 20, "past_key"),
        (63, 3, 20, "past_value"),
    ],
)
def test_fp16_cache_attention_decode_split_direct(
    prefix, length, multiplier, unaligned, layout, monkeypatch
):
    if not os.environ.get("HIP_CUSTOM_KERNEL_LIBRARY"):
        pytest.skip(
            "Set HIP_CUSTOM_KERNEL_LIBRARY to the device's custom-kernel library"
        )
    monkeypatch.setenv("HIPDNN_EP_EXPERIMENTAL_PAGED_DECODE_WMMA", "1")
    monkeypatch.setenv("HIPDNN_EP_PAGED_WMMA_LAYOUT", layout)
    code = (
        "import runpy, sys, numpy as np; sys.path.insert(0, sys.argv[1]); "
        "runpy.run_path(sys.argv[2])['_run_fp16_cache_attention_long_context_direct']"
        "(int(sys.argv[3]), int(sys.argv[4]), np.float16, 0.125, sys.argv[6], "
        "geometry=(4, 2, 256), query_multiplier=float(sys.argv[5]))"
    )
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(Path(__file__).resolve().parents[1]),
            str(Path(__file__).resolve()),
            str(prefix),
            str(length),
            str(multiplier),
            unaligned,
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert child.returncode == 0, child.stdout + child.stderr


def _run_fp16_cache_attention_long_context_direct(
    prefix,
    length,
    dtype,
    scale=0,
    unaligned="",
    geometry=None,
    launch_error=False,
    query_multiplier=20,
):
    library = os.environ["HIP_CUSTOM_KERNEL_LIBRARY"]
    hip = ctypes.CDLL(
        os.environ.get(
            "HIP_RUNTIME_LIBRARY",
            "amdhip64.dll" if os.name == "nt" else "libamdhip64.so",
        )
    )
    hip.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    hip.hipFree.argtypes = [ctypes.c_void_p]
    hip.hipMemcpy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    hip.hipStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    hip.hipStreamSynchronize.argtypes = [ctypes.c_void_p]
    hip.hipStreamDestroy.argtypes = [ctypes.c_void_p]
    kernels = ctypes.CDLL(str(Path(library).resolve()))
    kernel = kernels.hip_paged_attention_separate
    kernel.argtypes = (
        [ctypes.c_void_p] * 10
        + [ctypes.c_int64] * 7
        + [ctypes.c_float, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
    )
    kernel.restype = ctypes.c_int
    geometry = geometry or ((2, 1, 256) if length >= 16 else None)
    inputs = make_inputs([prefix], [length], True, dtype, head_geometry=geometry)
    inputs["query"] *= query_multiplier
    expected = reference(inputs, scale or None) if prefix + length <= 32768 else None
    output = np.full(inputs["query"].shape, np.nan, dtype)
    error = np.zeros(1, np.int32)
    arrays = {**inputs, "output": output, "error": error}
    if (
        os.environ.get("HIPDNN_EP_EXPERIMENTAL_PAGED_DECODE_WMMA") == "1"
        and length <= 8
    ):
        heads = inputs["query"].shape[1] // 256
        arrays["decode_scratch"] = np.full((length, heads, 32, 258), np.nan, np.float32)
    pointers = {}
    allocations = []
    stream = ctypes.c_void_p()
    try:
        for name, data in arrays.items():
            pointer = ctypes.c_void_p()
            offset = 2 if name == unaligned else 0
            assert hip.hipMalloc(ctypes.byref(pointer), data.nbytes + offset) == 0
            allocations.append(pointer)
            pointer = ctypes.c_void_p(pointer.value + offset)
            pointers[name] = pointer
            assert (
                hip.hipMemcpy(
                    pointer, ctypes.c_void_p(data.ctypes.data), data.nbytes, 1
                )
                == 0
            )
        assert hip.hipStreamCreate(ctypes.byref(stream)) == 0
        arguments = [
            pointers[name]
            for name in (
                "query",
                "key",
                "value",
                "past_key",
                "past_value",
                "cumulative",
                "past",
                "table",
                "output",
            )
        ]
        status = kernel(
            stream,
            *arguments,
            length,
            1,
            inputs["table"].shape[1],
            inputs["past_key"].shape[0],
            inputs["past_key"].shape[1],
            inputs["query"].shape[1] // 256,
            inputs["past_key"].shape[2],
            scale,
            pointers["error"],
            1 if dtype == np.float16 else 0,
            pointers.get("decode_scratch"),
        )
        assert (status != 0) if launch_error else (status == 0)
        assert hip.hipStreamSynchronize(stream) == 0
        actual_key = np.empty_like(inputs["past_key"])
        actual_value = np.empty_like(inputs["past_value"])
        for name, data in (
            ("output", output),
            ("error", error),
            ("past_key", actual_key),
            ("past_value", actual_value),
        ):
            assert (
                hip.hipMemcpy(
                    ctypes.c_void_p(data.ctypes.data), pointers[name], data.nbytes, 2
                )
                == 0
            )
        if expected is None or launch_error:
            assert error[0] == (0 if launch_error else -1)
            assert np.isnan(output).all()
            np.testing.assert_array_equal(actual_key, inputs["past_key"])
            np.testing.assert_array_equal(actual_value, inputs["past_value"])
        else:
            assert error[0] == 0
            tolerance = 0.00002 if dtype == np.float32 else 0.005
            np.testing.assert_allclose(
                output, expected[0], atol=tolerance / 10, rtol=tolerance
            )
            np.testing.assert_array_equal(actual_key, expected[1])
            np.testing.assert_array_equal(actual_value, expected[2])
    finally:
        if stream.value:
            assert hip.hipStreamDestroy(stream) == 0
        for pointer in allocations:
            assert hip.hipFree(pointer) == 0


@pytest.mark.parametrize(
    "invalid",
    [
        "page",
        "cumulative",
        "context",
        "write_alias",
        "cross_cache_alias",
        "cumulative_shape",
        "table_shape",
        "value_shape",
        "sine_shape",
    ],
)
def test_paged_attention_rejects_before_mutation(paged_session, invalid):
    session, device = paged_session["session"], paged_session["device"]
    inputs = make_inputs(
        [255, 510],
        [3, 5],
        paged_session["separate"],
        paged_session["dtype"],
        paged_session["quantized"],
        paged_session["residual_bits"],
    )
    if invalid == "page":
        inputs["table"][1, 2] = len(inputs["past_key"])
    elif invalid == "cumulative":
        inputs["cumulative"][1] = -1
    elif invalid == "context":
        inputs["past"][1] = 262144 if paged_session["quantized"] else 4095
    elif invalid == "write_alias":
        inputs["table"][1, 1] = inputs["table"][0, 0]
    elif invalid == "cumulative_shape":
        inputs["cumulative"] = inputs["cumulative"][:-1].copy()
    elif invalid == "table_shape":
        inputs["table"] = inputs["table"][:1].copy()
    elif invalid == "value_shape":
        inputs["past_value"] = inputs["past_value"][:-1].copy()
    elif invalid == "sine_shape":
        if not paged_session["separate"]:
            inputs["sin"] = inputs["sin"][:-1].copy()
        else:
            inputs["key"] = inputs["key"][:-1].copy()
    binding, tensors, output = bind(session, device, inputs)
    if invalid == "cross_cache_alias":
        binding.bind_ortvalue_input("past_value", tensors["past_key"])
        binding.bind_ortvalue_output("present_value", tensors["past_key"])
        tensors["past_value"] = tensors["past_key"]
        inputs["past_value"] = inputs["past_key"]
    with pytest.raises(RuntimeError, match="inference_compute .* failed with code: -1"):
        session.run_with_iobinding(binding)
    np.testing.assert_array_equal(tensors["past_key"].numpy(), inputs["past_key"])
    np.testing.assert_array_equal(tensors["past_value"].numpy(), inputs["past_value"])
    assert np.isnan(output.numpy()).all()
    valid = make_inputs(
        [255, 510],
        [3, 5],
        paged_session["separate"],
        paged_session["dtype"],
        paged_session["quantized"],
        paged_session["residual_bits"],
    )
    binding, tensors, output = bind(session, device, valid)
    session.run_with_iobinding(binding)
    np.testing.assert_allclose(
        output.numpy(), reference(valid)[0], atol=0.0005, rtol=0.005
    )


def test_paged_attention_shared_read_only_prefix(paged_session):
    session, device = paged_session["session"], paged_session["device"]
    inputs = make_inputs(
        [256, 256],
        [3, 5],
        paged_session["separate"],
        paged_session["dtype"],
        paged_session["quantized"],
        paged_session["residual_bits"],
    )
    inputs["table"][1, 0] = inputs["table"][0, 0]
    expected, key, value = reference(inputs)
    binding, tensors, output = bind(session, device, inputs)
    session.run_with_iobinding(binding)
    np.testing.assert_allclose(output.numpy(), expected, atol=0.0005, rtol=0.005)
    np.testing.assert_allclose(
        tensors["past_key"].numpy(), key, atol=0.0005, rtol=0.005, equal_nan=True
    )
    np.testing.assert_array_equal(tensors["past_value"].numpy(), value)


@pytest.mark.parametrize("blocks", [1023, 1024, 1025])
@pytest.mark.parametrize(
    "invalid",
    [
        None,
        "duplicate",
        "physical_negative",
        "physical_end",
        "start",
        "end",
        "prefix",
        "capacity",
        "scale",
    ],
)
def test_int8_single_sequence_validation_boundary(paged_session, blocks, invalid):
    if not paged_session["quantized"]:
        pytest.skip("INT8 head-256 path only")
    inputs = make_inputs(
        [47], [1], True, np.float32, True, paged_session["residual_bits"]
    )
    table = np.array([[31, 32, blocks - 1]], dtype=np.int32)
    for name in ("past_key", "past_value"):
        old = inputs[name]
        cache = np.full((blocks, 16, *old.shape[2:]), -128, dtype=np.int8)
        for position in range(47):
            cache[table[0, position // 16], position % 16] = old[
                inputs["table"][0, 0], position
            ]
        inputs[name] = cache
    inputs["table"] = table
    valid_controls = {
        name: inputs[name].copy()
        for name in ("table", "cumulative", "past", "key_scale")
    }
    if invalid == "duplicate":
        inputs["table"][0, 2] = inputs["table"][0, 0]
    elif invalid == "physical_negative":
        inputs["table"][0, 0] = -1
    elif invalid == "physical_end":
        inputs["table"][0, 2] = blocks
    elif invalid == "start":
        inputs["cumulative"][0] = 1
    elif invalid == "end":
        inputs["cumulative"][1] = 2
    elif invalid == "prefix":
        inputs["past"][0] = 262144
    elif invalid == "capacity":
        inputs["past"][0] = 48
    elif invalid == "scale":
        inputs["key_scale"][0, 0, 0] = np.nan
    session, device = paged_session["session"], paged_session["device"]
    if invalid is not None:
        binding, tensors, output = bind(session, device, inputs)
        with pytest.raises(
            RuntimeError, match="inference_compute .* failed with code: -1"
        ):
            session.run_with_iobinding(binding)
        np.testing.assert_array_equal(tensors["past_key"].numpy(), inputs["past_key"])
        np.testing.assert_array_equal(
            tensors["past_value"].numpy(), inputs["past_value"]
        )
        assert np.isnan(output.numpy()).all()
        inputs.update(valid_controls)
    expected, key, value = reference(inputs)
    binding, tensors, output = bind(session, device, inputs)
    session.run_with_iobinding(binding)
    np.testing.assert_allclose(output.numpy(), expected, atol=0.000002, rtol=0.00002)
    np.testing.assert_array_equal(tensors["past_key"].numpy(), key)
    np.testing.assert_array_equal(tensors["past_value"].numpy(), value)


@pytest.mark.parametrize(
    "prefix,length",
    [(0, 257), (4095, 65), (8191, 2), (16384, 1), (32767, 1), (131071, 1), (262143, 1)],
)
def test_int8_attention_tiled_and_long_context(paged_session, prefix, length):
    if not paged_session["quantized"]:
        pytest.skip("INT8 head-256 path only")
    inputs = make_inputs(
        [prefix], [length], True, np.float32, True, paged_session["residual_bits"]
    )
    expected, key, value = reference(inputs)
    binding, tensors, output = bind(
        paged_session["session"], paged_session["device"], inputs
    )
    paged_session["session"].run_with_iobinding(binding)
    np.testing.assert_allclose(output.numpy(), expected, atol=0.000002, rtol=0.00002)
    np.testing.assert_array_equal(tensors["past_key"].numpy(), key)
    np.testing.assert_array_equal(tensors["past_value"].numpy(), value)


@pytest.mark.parametrize(
    "prefixes,lengths",
    [
        ([0, 257], [1, 7]),
        ([4095, 8191], [8, 5]),
        ([32, 512, 1024, 32768], [8, 8, 8, 8]),
        ([131071], [8]),
    ],
)
def test_int8_attention_short_ragged_queries(paged_session, prefixes, lengths):
    if not paged_session["quantized"]:
        pytest.skip("INT8 head-256 path only")
    inputs = make_inputs(
        prefixes, lengths, True, np.float32, True, paged_session["residual_bits"]
    )
    expected, key, value = reference(inputs)
    binding, tensors, output = bind(
        paged_session["session"], paged_session["device"], inputs
    )
    paged_session["session"].run_with_iobinding(binding)
    np.testing.assert_allclose(output.numpy(), expected, atol=0.000002, rtol=0.00002)
    np.testing.assert_array_equal(tensors["past_key"].numpy(), key)
    np.testing.assert_array_equal(tensors["past_value"].numpy(), value)


@pytest.mark.parametrize("invalid", ["duplicate", "out_of_range", "write_alias"])
def test_int8_long_page_validation_is_atomic(paged_session, invalid):
    if not paged_session["quantized"]:
        pytest.skip("INT8 head-256 path only")
    inputs = make_inputs(
        [32768, 0], [1, 1], True, np.float32, True, paged_session["residual_bits"]
    )
    if invalid == "duplicate":
        inputs["table"][0, 128] = inputs["table"][0, 0]
    elif invalid == "out_of_range":
        inputs["table"][0, 128] = inputs["past_key"].shape[0]
    else:
        inputs["table"][1, 0] = inputs["table"][0, 128]
    binding, tensors, output = bind(
        paged_session["session"], paged_session["device"], inputs
    )
    with pytest.raises(RuntimeError, match="inference_compute .* failed with code: -1"):
        paged_session["session"].run_with_iobinding(binding)
    np.testing.assert_array_equal(tensors["past_key"].numpy(), inputs["past_key"])
    np.testing.assert_array_equal(tensors["past_value"].numpy(), inputs["past_value"])
    assert np.isnan(output.numpy()).all()


def test_int8_decode_tiled_ragged_requests(paged_session):
    if not paged_session["quantized"]:
        pytest.skip("INT8 head-256 path only")
    inputs = make_inputs(
        [16384, 0, 4097],
        [1, 1, 1],
        True,
        np.float32,
        True,
        paged_session["residual_bits"],
    )
    expected, key, value = reference(inputs)
    binding, tensors, output = bind(
        paged_session["session"], paged_session["device"], inputs
    )
    paged_session["session"].run_with_iobinding(binding)
    np.testing.assert_allclose(output.numpy(), expected, atol=0.000002, rtol=0.00002)
    np.testing.assert_array_equal(tensors["past_key"].numpy(), key)
    np.testing.assert_array_equal(tensors["past_value"].numpy(), value)


def test_int8_decode_split_boundaries(paged_session):
    if not paged_session["quantized"]:
        pytest.skip("INT8 head-256 path only")
    for prefix in (0, 2046, 2047, 2048, 16382, 16383, 16384):
        inputs = make_inputs(
            [prefix], [1], True, np.float32, True, paged_session["residual_bits"]
        )
        expected, key, value = reference(inputs)
        binding, tensors, output = bind(
            paged_session["session"], paged_session["device"], inputs
        )
        paged_session["session"].run_with_iobinding(binding)
        np.testing.assert_allclose(
            output.numpy(), expected, atol=0.000002, rtol=0.00002
        )
        np.testing.assert_array_equal(tensors["past_key"].numpy(), key)
        np.testing.assert_array_equal(tensors["past_value"].numpy(), value)


def test_int8_attention_workspace_tile_downshift(wide_paged_session):
    """Exercise both workspace downshift loops, then revisit prefill."""
    for prefix, length in [(0, 257), (16384, 1), (0, 257)]:
        inputs = make_inputs(
            [prefix], [length], True, np.float32, True, 8, (64, 8, 256)
        )
        expected, key, value = reference(inputs)
        binding, tensors, output = bind(
            wide_paged_session["session"], wide_paged_session["device"], inputs
        )
        wide_paged_session["session"].run_with_iobinding(binding)
        np.testing.assert_allclose(
            output.numpy(), expected, atol=0.000002, rtol=0.00002
        )
        np.testing.assert_array_equal(tensors["past_key"].numpy(), key)
        np.testing.assert_array_equal(tensors["past_value"].numpy(), value)


@pytest.mark.parametrize(
    "name,bad_scale",
    [
        ("key_scale", 0),
        ("key_scale", np.inf),
        ("value_scale", -1),
        ("value_scale", np.nan),
        ("key_scale", np.nextafter(np.float32(0), np.float32(1))),
    ],
)
def test_int8_attention_invalid_scales_are_atomic(paged_session, name, bad_scale):
    if not paged_session["quantized"]:
        pytest.skip("INT8 head-256 path only")
    if 0 < bad_scale < np.finfo(np.float32).tiny and not paged_session["residual_bits"]:
        pytest.skip("Residual scale underflow only")
    inputs = make_inputs(
        [255], [3], True, np.float32, True, paged_session["residual_bits"]
    )
    inputs[name][2, 0, 17] = bad_scale
    binding, tensors, output = bind(
        paged_session["session"], paged_session["device"], inputs
    )
    with pytest.raises(RuntimeError, match="inference_compute .* failed with code: -1"):
        paged_session["session"].run_with_iobinding(binding)
    np.testing.assert_array_equal(tensors["past_key"].numpy(), inputs["past_key"])
    np.testing.assert_array_equal(tensors["past_value"].numpy(), inputs["past_value"])
    assert np.isnan(output.numpy()).all()


def test_int8_attention_rounds_ties_and_saturates_signed_cache(paged_session):
    if not paged_session["quantized"]:
        pytest.skip("INT8 head-256 path only")
    residual = paged_session["residual_bits"]
    inputs = make_inputs([0], [3], True, np.float32, True, residual)
    pattern = np.array(
        [-1000, -128.5, -127.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 126.5, 127.5, 1000],
        np.float32,
    )
    if residual:
        pattern = np.array(
            [
                -1e6,
                -32768.5,
                -32767.5,
                -256.5,
                -255.5,
                -128.5,
                -2.5,
                -1.5,
                -0.5,
                0,
                0.5,
                1.5,
                2.5,
                127.5,
                255.5,
                256.5,
                32766.5,
                32767.5,
                1e6,
            ],
            np.float32,
        )
    for name in ("key", "value"):
        scales = np.resize(np.array([0.25, 0.5, 1, 2], np.float32), (4, 1, 256))
        if residual:
            scales *= 256
        inputs[f"{name}_scale"] = scales
        inputs[name] = np.resize(pattern, inputs[name].shape) * (
            scales.reshape(1, -1) / (256 if residual else 1)
        )
    expected, key, value = reference(inputs)
    binding, tensors, output = bind(
        paged_session["session"], paged_session["device"], inputs
    )
    paged_session["session"].run_with_iobinding(binding)
    np.testing.assert_array_equal(tensors["past_key"].numpy(), key)
    np.testing.assert_array_equal(tensors["past_value"].numpy(), value)
    np.testing.assert_allclose(output.numpy(), expected, atol=0.00002, rtol=0.00002)


def test_residual_cache_covers_every_signed_code(paged_session):
    if not paged_session["residual_bits"]:
        pytest.skip("Two-byte residual format only")
    inputs = make_inputs([0], [64], True, np.float32, True, 8)
    inputs["query"].fill(0)
    codes = np.arange(-32768, 32768, dtype=np.float32).reshape(64, 1024)
    inputs["key"] = codes
    inputs["value"] = codes[:, ::-1].copy()
    inputs["key_scale"].fill(256)
    inputs["value_scale"].fill(256)
    expected, key, value = reference(inputs)
    binding, tensors, output = bind(
        paged_session["session"], paged_session["device"], inputs
    )
    paged_session["session"].run_with_iobinding(binding)
    np.testing.assert_array_equal(tensors["past_key"].numpy(), key)
    np.testing.assert_array_equal(tensors["past_value"].numpy(), value)
    np.testing.assert_allclose(output.numpy(), expected, atol=0.01, rtol=0.00002)


# Distinct-output cache tests use a reference graph because ORT CPU has no
# PagedAttention kernel. They also cover head sizes outside the bounded path.
def _layout(seq_lens, past_lens, block_size, rng):
    """Returns (block_table, num_blocks, max_blocks) with scattered blocks."""
    needed = [-(-(p + n) // block_size) for n, p in zip(seq_lens, past_lens)]
    max_blocks = max(needed)
    num_blocks = sum(needed) + 3
    ids = rng.permutation(num_blocks)
    table = np.full((len(seq_lens), max_blocks), -1, dtype=np.int32)
    used = 0
    for b, count in enumerate(needed):
        table[b, :count] = ids[used : used + count]
        used += count
    return table, num_blocks, max_blocks


def _slot(table, block_size, b, pos):
    return int(table[b, pos // block_size]) * block_size + pos % block_size


def _io(seq_lens, num_heads, kv_heads, head_size, block_size, num_blocks, max_blocks):
    total = sum(seq_lens)
    batch = len(seq_lens)
    cache = [num_blocks, block_size, kv_heads, head_size]
    f16 = TP.FLOAT16
    inputs = [
        helper.make_tensor_value_info("query", f16, [total, num_heads * head_size]),
        helper.make_tensor_value_info("key", f16, [total, kv_heads * head_size]),
        helper.make_tensor_value_info("value", f16, [total, kv_heads * head_size]),
        helper.make_tensor_value_info("key_cache", f16, cache),
        helper.make_tensor_value_info("value_cache", f16, cache),
        helper.make_tensor_value_info(
            "cumulative_sequence_length", TP.INT32, [batch + 1]
        ),
        helper.make_tensor_value_info("past_seqlens", TP.INT32, [batch]),
        helper.make_tensor_value_info("block_table", TP.INT32, [batch, max_blocks]),
    ]
    outputs = [
        helper.make_tensor_value_info("output", f16, [total, num_heads * head_size]),
        helper.make_tensor_value_info("key_cache_out", f16, cache),
        helper.make_tensor_value_info("value_cache_out", f16, cache),
    ]
    return inputs, outputs


def _make_model(shape, scale):
    seq_lens, num_heads, kv_heads, head_size, block_size, num_blocks, max_blocks = shape
    attrs = dict(num_heads=num_heads, kv_num_heads=kv_heads)
    if scale is not None:
        attrs["scale"] = scale
    node = helper.make_node(
        "PagedAttention",
        [
            "query",
            "key",
            "value",
            "key_cache",
            "value_cache",
            "cumulative_sequence_length",
            "past_seqlens",
            "block_table",
        ],
        ["output", "key_cache_out", "value_cache_out"],
        domain="com.microsoft",
        **attrs,
    )
    inputs, outputs = _io(*shape)
    return make_model_from_nodes([node], inputs, outputs, **_OPSETS)


def _make_reference_model(shape, past_lens, table, scale):
    seq_lens, num_heads, kv_heads, head_size, block_size, num_blocks, max_blocks = shape
    total = sum(seq_lens)
    group = num_heads // kv_heads
    attn_scale = scale if scale is not None else 1.0 / math.sqrt(head_size)
    slots = num_blocks * block_size
    inits = []

    def const(name, values, dtype=np.int64):
        inits.append(numpy_helper.from_array(np.array(values, dtype=dtype), name))
        return name

    nodes = [
        helper.make_node("Cast", [n], [f"{n}32"], to=TP.FLOAT)
        for n in ("query", "key", "value", "key_cache", "value_cache")
    ]

    def reshape(src, dst, dims):
        nodes.append(helper.make_node("Reshape", [src, const(f"{dst}_s", dims)], [dst]))

    reshape("query32", "q3", [total, num_heads, head_size])
    reshape("key32", "k3", [total, kv_heads, head_size])
    reshape("value32", "v3", [total, kv_heads, head_size])
    reshape("key_cache32", "kc", [slots, kv_heads, head_size])
    reshape("value_cache32", "vc", [slots, kv_heads, head_size])

    head_map = const("head_map", [h // group for h in range(num_heads)])
    outs = []
    new_slots = []
    start = 0
    for b, (n, past) in enumerate(zip(seq_lens, past_lens)):
        s = f"s{b}"
        hist = [_slot(table, block_size, b, pos) for pos in range(past)]
        new_slots += [_slot(table, block_size, b, past + i) for i in range(n)]

        def rows(src_cache, src_new, tag):
            parts = []
            if past:
                nodes.append(
                    helper.make_node(
                        "Gather",
                        [src_cache, const(f"{s}_{tag}_slots", hist)],
                        [f"{s}_{tag}_hist"],
                        axis=0,
                    )
                )
                parts.append(f"{s}_{tag}_hist")
            nodes.append(
                helper.make_node(
                    "Slice",
                    [
                        src_new,
                        const(f"{s}_{tag}_a", [start]),
                        const(f"{s}_{tag}_b", [start + n]),
                        const(f"{s}_{tag}_ax", [0]),
                    ],
                    [f"{s}_{tag}_new"],
                )
            )
            parts.append(f"{s}_{tag}_new")
            nodes.append(helper.make_node("Concat", parts, [f"{s}_{tag}_all"], axis=0))
            nodes.append(
                helper.make_node(
                    "Gather", [f"{s}_{tag}_all", head_map], [f"{s}_{tag}_rep"], axis=1
                )
            )
            return f"{s}_{tag}_rep"

        k_rep = rows("kc", "k3", "k")
        v_rep = rows("vc", "v3", "v")
        nodes += [
            helper.make_node(
                "Slice",
                [
                    "q3",
                    const(f"{s}_qa", [start]),
                    const(f"{s}_qb", [start + n]),
                    const(f"{s}_qax", [0]),
                ],
                [f"{s}_q"],
            ),
            helper.make_node("Transpose", [f"{s}_q"], [f"{s}_qt"], perm=[1, 0, 2]),
            helper.make_node("Transpose", [k_rep], [f"{s}_kt"], perm=[1, 2, 0]),
            helper.make_node("Transpose", [v_rep], [f"{s}_vt"], perm=[1, 0, 2]),
            helper.make_node("MatMul", [f"{s}_qt", f"{s}_kt"], [f"{s}_scores"]),
            helper.make_node(
                "Mul",
                [f"{s}_scores", const(f"{s}_scale", attn_scale, np.float32)],
                [f"{s}_scaled"],
            ),
        ]
        keys = past + n
        mask = np.where(
            np.arange(keys)[None, :] <= (past + np.arange(n))[:, None], 0.0, -1e30
        ).astype(np.float32)[None]
        nodes += [
            helper.make_node(
                "Add",
                [f"{s}_scaled", const(f"{s}_mask", mask, np.float32)],
                [f"{s}_masked"],
            ),
            helper.make_node("Softmax", [f"{s}_masked"], [f"{s}_probs"], axis=-1),
            helper.make_node("MatMul", [f"{s}_probs", f"{s}_vt"], [f"{s}_ctx"]),
            helper.make_node("Transpose", [f"{s}_ctx"], [f"{s}_ctxt"], perm=[1, 0, 2]),
            helper.make_node(
                "Reshape",
                [f"{s}_ctxt", const(f"{s}_flat", [n, num_heads * head_size])],
                [f"{s}_out"],
            ),
        ]
        outs.append(f"{s}_out")
        start += n

    indices = const("new_slots", np.array(new_slots).reshape(total, 1))
    nodes += [
        helper.make_node("Concat", outs, ["out32"], axis=0),
        helper.make_node("Cast", ["out32"], ["output"], to=TP.FLOAT16),
        helper.make_node("ScatterND", ["kc", indices, "k3"], ["kc_new"]),
        helper.make_node("ScatterND", ["vc", indices, "v3"], ["vc_new"]),
    ]
    cache_dims = [num_blocks, block_size, kv_heads, head_size]
    for src, dst in (("kc_new", "key_cache_out"), ("vc_new", "value_cache_out")):
        nodes += [
            helper.make_node(
                "Reshape", [src, const(f"{dst}_s", cache_dims)], [f"{dst}32"]
            ),
            helper.make_node("Cast", [f"{dst}32"], [dst], to=TP.FLOAT16),
        ]
    inputs, outputs = _io(*shape)
    return make_model_from_nodes(nodes, inputs, outputs, inits, **_OPSETS)


class TestPagedAttention:
    @pytest.mark.parametrize(
        "num_heads,kv_heads,head_size,block_size,seq_lens,past_lens,scale",
        [
            # Per-token kernel: prefill with and without history.
            (4, 2, 64, 16, [20, 9], [0, 5], 0.125),
            # Decode: one token per request, default scale.
            (4, 2, 64, 16, [1, 1, 1], [17, 40, 3], None),
            # Long history, so the context is split across blocks.
            (6, 2, 64, 16, [1], [700], 0.125),
            # Head size 256: decode with grouped heads.
            (8, 2, 256, 32, [1, 1], [33, 100], None),
            # Head size 256: tiled prefill, with and without history.
            (8, 2, 256, 32, [40], [0], 0.0625),
            (6, 2, 256, 64, [33, 3], [50, 7], 0.0625),
            # Head size 256: split decode with one KV head.
            (4, 1, 256, 32, [1], [700], None),
            # Bounded geometry with independently allocated cache outputs.
            (8, 2, 256, 256, [9, 3], [7, 257], 0.0625),
            (4, 1, 256, 256, [1], [257], None),
        ],
    )
    def test_paged_attention(
        self,
        model_runner,
        num_heads,
        kv_heads,
        head_size,
        block_size,
        seq_lens,
        past_lens,
        scale,
    ):
        rng = np.random.default_rng(0xA77 + sum(seq_lens) + sum(past_lens) + head_size)
        table, num_blocks, max_blocks = _layout(seq_lens, past_lens, block_size, rng)
        shape = (
            seq_lens,
            num_heads,
            kv_heads,
            head_size,
            block_size,
            num_blocks,
            max_blocks,
        )
        total = sum(seq_lens)
        cache_shape = (num_blocks, block_size, kv_heads, head_size)

        def rand(*dims):
            return (rng.standard_normal(dims) * 0.5).astype(np.float16)

        feeds = [
            rand(total, num_heads * head_size),
            rand(total, kv_heads * head_size),
            rand(total, kv_heads * head_size),
            rand(*cache_shape),
            rand(*cache_shape),
            np.concatenate([[0], np.cumsum(seq_lens)]).astype(np.int32),
            np.array(past_lens, dtype=np.int32),
            table,
        ]

        actual, expected = model_runner.run_sample(
            _make_model(shape, scale),
            feeds,
            reference_model=_make_reference_model(shape, past_lens, table, scale),
        )
        compare_outputs(actual[:1], expected[:1], atol=_ATOL, rtol=_RTOL)
        # The caches only move fp16 values, so they must match exactly,
        # including the blocks this call does not write.
        compare_outputs(actual[1:], expected[1:], atol=0, rtol=0)
