#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Text inference and portable request state for AMD's Qwen4-35B-A3B OGA export."""

import ctypes
import json
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np
import onnxruntime as ort


DTYPES = {
    "tensor(float16)": np.float16,
    "tensor(float)": np.float32,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
}


def state_bindings(inputs, outputs):
    """Map each actual ONNX past input to the output carrying its next value."""
    bindings = {}
    for name in inputs:
        if name.startswith("past_key_values."):
            candidate = "present." + name.removeprefix("past_key_values.")
        elif name.startswith("past."):
            candidate = "present." + name.removeprefix("past.")
        else:
            continue
        if candidate not in outputs and name in outputs:
            candidate = name  # The decoder passes its PLE token input through.
        if candidate not in outputs:
            raise ValueError(f"No state output for {name}")
        bindings[name] = candidate
    if set(outputs) != {"logits", *bindings.values()}:
        raise ValueError("Unrecognized Qwen4 decoder output contract")
    return bindings


class Device:
    def __init__(self, bin_dir, adapter, trace_dir=None):
        self.hip = ctypes.WinDLL(str(Path(bin_dir) / "amdhip64_7.dll"))
        self.hip.hipMemcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        self.provider = "AMDGPUExecutionProvider"
        ort.register_execution_provider_library(
            self.provider, str(Path(bin_dir) / "amdgpu-ep.dll")
        )
        matches = [
            d
            for d in ort.get_ep_devices()
            if d.ep_name == self.provider
            and d.device.metadata.get("Description") == adapter
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one registered EP for {adapter}")
        self.adapter = matches[0]
        self.info = self.adapter.memory_info(ort.OrtDeviceMemoryType.DEFAULT)
        self.target = ort.OrtDevice.make(
            "gpu", self.info.device_id, self.info.device_vendor_id
        )
        self.trace_dir = trace_dir
        self.sessions = []

    def upload(self, array):
        array = np.ascontiguousarray(array)
        result = ort.OrtValue.ortvalue_from_shape_and_type(
            array.shape, array.dtype, memory_info=self.info
        )
        if array.nbytes:
            rc = self.hip.hipMemcpy(
                result.data_ptr(), array.ctypes.data, array.nbytes, 1
            )
            if rc:
                raise RuntimeError(f"hipMemcpy host to device failed with {rc}")
        return result

    def session(self, model, role):
        options = ort.SessionOptions()
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        options.add_provider_for_devices(
            [self.adapter], {"profile": "hip", "enable_graph_capture": "0"}
        )
        if self.trace_dir:
            options.enable_profiling = True
            options.profile_file_prefix = str(self.trace_dir / role)
        session = ort.InferenceSession(
            str(model / (role + ".onnx")), sess_options=options
        )
        self.sessions.append(session)
        return session

    def close(self):
        if self.trace_dir:
            for session in self.sessions:
                session.end_profiling()

    def run(self, session, feeds, output_buffers=None):
        io = session.io_binding()
        for name, value in feeds.items():
            if isinstance(value, np.ndarray):
                io.bind_cpu_input(name, value)
            else:
                io.bind_ortvalue_input(name, value)
        names = [value.name for value in session.get_outputs()]
        for name in names:
            if output_buffers and name in output_buffers:
                io.bind_ortvalue_output(name, output_buffers[name])
                continue
            # bind_output's convenience overload drops the PCI vendor ID.
            io._iobinding.bind_output(name, self.target._get_c_device())
        session.run_with_iobinding(io)
        io.synchronize_outputs()
        return dict(zip(names, io.get_outputs(), strict=True))

    def host(self, value, data=None):
        if isinstance(value, np.ndarray) or value.device_name().lower() == "cpu":
            source = value if isinstance(value, np.ndarray) else value.numpy()
            if data is None:
                return source
            np.copyto(data, source)
            return data
        if data is None:
            data = np.empty(value.shape(), dtype=DTYPES[value.data_type()])
        if data.nbytes:
            rc = self.hip.hipMemcpy(data.ctypes.data, value.data_ptr(), data.nbytes, 2)
            if rc:
                raise RuntimeError(f"hipMemcpy device to host failed with {rc}")
        return data


ENGRAM_HISTORY = "engram.past.1.ple_tokens"


class Decoder:
    def __init__(self, device, model, capacity):
        self.device = device
        self.capacity = capacity
        cfg = json.loads((model / "genai_config.json").read_text())["model"]["decoder"]
        self.head_size = cfg["head_size"]
        self.pad = cfg["ple_token_pad_id"]
        self.session = device.session(model, "text")
        self.inputs = {x.name: x for x in self.session.get_inputs()}
        self.bindings = state_bindings(
            self.inputs, {x.name for x in self.session.get_outputs()}
        )
        self.state = {}
        self.length = 0

    def reset(self):
        symbols = dict(
            batch_size=1,
            # The HIP sparse-attention kernel indexes a fixed-capacity K/V buffer.
            # The separate past_sequence_length scalar tracks its populated prefix.
            past_sequence_length=self.capacity,
            kv_cache_dim=self.head_size,
            max_cache_length=self.capacity,
        )
        self.state = {}
        for name in self.bindings:
            spec = self.inputs[name]
            shape = [d if isinstance(d, int) else symbols[d] for d in spec.shape]
            initial = np.full(
                shape,
                self.pad if name.endswith(".ple_tokens") else 0,
                dtype=DTYPES[spec.type],
            )
            self.state[name] = self.device.upload(initial)
        self.length = 0

    def step(self, ids, embeddings, engram):
        end = self.length + ids.shape[1]
        if ids.shape[0] != 1 or not self.length < end <= self.capacity:
            raise ValueError(
                f"Invalid request length {end} for capacity {self.capacity}"
            )
        # For text-only MRoPE all three axes share the same positions.
        history = np.zeros((3, 1, self.capacity), dtype=np.int64)
        history[:, 0, :end] = np.arange(end)
        feeds = dict(
            self.state,
            input_ids=ids,
            inputs_embeds=embeddings,
            engram_embeddings=engram,
            attention_mask=np.ones((1, end), np.int64),
            position_ids=history[:, :, self.length : end].copy(),
            rotary_position_ids=history,
            past_sequence_length=np.asarray([self.length], dtype=np.int32),
        )
        outputs = self.device.run(self.session, feeds, self.cache_outputs())
        logits = self.device.host(outputs["logits"]).reshape(-1)
        if not np.isfinite(logits).all():
            raise ValueError("Non-finite Qwen4 logits")
        self.state = {name: outputs[out] for name, out in self.bindings.items()}
        self.length = end
        return logits

    def cache_outputs(self):
        return {
            out: self.state[name]
            for name, out in self.bindings.items()
            if name.startswith("past_key_values.") or name.endswith(".indexer_key")
        }

    def snapshot(self, engram_tokens):
        values = {**self.state, ENGRAM_HISTORY: engram_tokens}
        layout = {}
        size = 0
        for name, value in values.items():
            shape = tuple(
                value.shape if isinstance(value, np.ndarray) else value.shape()
            )
            dtype = np.dtype(DTYPES[self.inputs[name.removeprefix("engram.")].type])
            actual = (
                value.dtype
                if isinstance(value, np.ndarray)
                else DTYPES[value.data_type()]
            )
            if dtype != actual:
                raise ValueError(f"{name}: expected {dtype}, received {actual}")
            size = (size + 63) & ~63
            layout[name] = (shape, dtype.str, size)
            size += int(np.prod(shape)) * dtype.itemsize
        memory = SharedMemory(create=True, size=size)
        try:
            for name, (shape, dtype, offset) in layout.items():
                view = np.ndarray(shape, dtype=dtype, buffer=memory.buf, offset=offset)
                try:
                    self.device.host(values[name], view)
                finally:
                    del view
        except BaseException:
            memory.close()
            memory.unlink()
            raise
        return memory, (self.length, memory.name, size, layout)

    def restore(self, snapshot):
        length, name_of_mapping, size, layout = snapshot
        if (
            self.length
            or not 0 < length < self.capacity
            or set(layout) != {*self.bindings, ENGRAM_HISTORY}
        ):
            raise ValueError(
                "Incompatible or nonempty destination for Qwen4 request state"
            )
        memory = SharedMemory(name=name_of_mapping)
        restored = {}
        try:
            if memory.size < size:
                raise ValueError("Incomplete state mapping")
            for name, (shape, dtype, offset) in layout.items():
                spec = self.inputs[name.removeprefix("engram.")]
                dims = dict(
                    batch_size=1,
                    past_sequence_length=self.capacity,
                    kv_cache_dim=self.head_size,
                    max_cache_length=self.capacity,
                )
                expected = tuple(
                    d if isinstance(d, int) else dims[d] for d in spec.shape
                )
                if tuple(shape) != expected or np.dtype(dtype) != DTYPES[spec.type]:
                    raise ValueError(
                        f"{name}: incompatible shape {shape} or dtype {dtype}"
                    )
                view = np.ndarray(shape, dtype=dtype, buffer=memory.buf, offset=offset)
                try:
                    restored[name] = self.device.upload(view)
                finally:
                    del view
        finally:
            memory.close()
        engram_tokens = restored.pop(ENGRAM_HISTORY)
        self.length, self.state = length, restored
        return engram_tokens


class Embeddings:
    def __init__(self, device, model):
        self.device = device
        self.embedding = device.session(model, "embedding")
        self.engram = device.session(model, "engram")
        cfg = json.loads((model / "genai_config.json").read_text())["model"]
        self.pad = cfg["decoder"]["ple_token_pad_id"]
        self.width = cfg["decoder"]["hidden_size"]
        self.reset()

    def reset(self):
        self.tokens = np.full((1, 2), self.pad, dtype=np.int64)

    def run(self, ids):
        emb = self.device.run(
            self.embedding,
            {
                "input_ids": ids,
                "image_features": np.empty((0, self.width), dtype=np.float16),
            },
        )
        ngram = self.device.run(
            self.engram, {"input_ids": ids, "past.1.ple_tokens": self.tokens}
        )
        self.tokens = ngram["present.1.ple_tokens"]
        return emb["inputs_embeds"], ngram["engram_embeddings"]
