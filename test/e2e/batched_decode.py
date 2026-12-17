#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Check batched decoder logits and recurrent state on Windows."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort


def tensor_hash(value):
    return hashlib.sha256(value.tobytes()).hexdigest()


def loaded_library(name):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    module = kernel.GetModuleHandleW
    module.argtypes = [ctypes.c_wchar_p]
    module.restype = ctypes.c_void_p
    filename = kernel.GetModuleFileNameW
    filename.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
    filename.restype = ctypes.c_uint32
    handle = module(name)
    buffer = ctypes.create_unicode_buffer(32768)
    length = filename(handle, buffer, len(buffer)) if handle else 0
    if not 0 < length < len(buffer):
        raise RuntimeError(f"could not confirm the loaded Windows library {name}")
    return Path(buffer.value)


def loaded_stack_hashes(package, native_kernel="custom_kernels_gfx11-generic.dll"):
    libraries = {}
    for name in ("hipgpu.dll", "amdhip64_7.dll", native_kernel):
        loaded = loaded_library(name)
        if not loaded.samefile(package / name):
            raise RuntimeError(f"{name} resolved outside the tested package: {loaded}")
        with loaded.open("rb") as file:
            libraries[name] = hashlib.file_digest(file, "sha256").hexdigest()
    return libraries


STAGES = [
    line.split()
    for line in """LA_SINGLE_ROW LA_PAIR_COLUMNS LA_QUAD_COLUMNS""".splitlines()
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--stage",
        type=int,
        choices=range(len(STAGES) + 1),
        default=None,
        help="Use runtime defaults unless specified. Pass zero for the reference.",
    )
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--length", type=int, default=17)
    parser.add_argument("--capacity", type=int, default=512)
    args = parser.parse_args()
    if min(args.batch, args.length) < 1 or args.length + 3 > args.capacity:
        parser.error("provide positive dimensions and space for three decode steps")
    package = args.package.resolve()
    root = args.model.resolve()
    output = args.output
    output.mkdir()
    model = root / "decoder/model.onnx"
    for index, keys in enumerate(STAGES, 1):
        for key in keys:
            if args.stage is None:
                os.environ.pop("HIPDNN_EP_" + key, None)
            else:
                os.environ["HIPDNN_EP_" + key] = "1" if index <= args.stage else "0"
    os.environ.update(HIPEP_PKG_ROOT=str(package), HIPDNN_EP_STRICT="1")
    os.environ["PATH"] = str(package) + os.pathsep + os.environ["PATH"]
    directory = os.add_dll_directory(str(package))
    _hip_runtime = ctypes.WinDLL(str(package / "amdhip64_7.dll"))
    core = ort.capi._pybind_state
    core.register_execution_provider_library("hipgpu", str(package / "hipgpu.dll"))
    device = next(d for d in core.get_ep_devices() if d.ep_name == "hipgpu")
    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options.add_provider_for_devices([device], {})
    decoder = ort.InferenceSession(str(model), sess_options=options)
    embedding = ort.InferenceSession(
        str(root / "embedding/model.onnx"), sess_options=options
    )
    feature = next(i for i in embedding.get_inputs() if i.name == "image_features")
    empty = np.empty((0, feature.shape[-1]), np.float16)
    input_info = [
        item
        for item in decoder.get_inputs()
        if item.name.startswith("past_key_values.")
    ]
    output_names = [item.name for item in decoder.get_outputs()]
    receipts = {}
    rows = args.batch
    ids = np.arange(rows * args.length, dtype=np.int64).reshape(rows, args.length) % 127
    row_ids = list(range(rows))
    states = {
        i.name: np.zeros(
            [
                axis if isinstance(axis, int) else (rows if k == 0 else args.capacity)
                for k, axis in enumerate(i.shape)
            ],
            dtype=np.float32 if i.type == "tensor(float)" else np.float16,
        )
        for i in input_info
    }
    elapsed = 0
    frames = []
    for step in range(4):
        embeddings = embedding.run(None, {"input_ids": ids, "image_features": empty})[0]
        positions = np.broadcast_to(
            np.arange(elapsed, elapsed + ids.shape[1], dtype=np.int64), ids.shape
        ).copy()
        elapsed += ids.shape[1]
        attention = np.ones((rows, elapsed), dtype=np.int64)
        output_values = decoder.run(
            None,
            dict(
                states,
                inputs_embeds=embeddings,
                position_ids=positions,
                attention_mask=attention,
            ),
        )
        values = dict(zip(output_names, output_values, strict=True))
        states = {
            "past_key_values." + n.removeprefix("present."): v
            for n, v in values.items()
            if n.startswith("present.")
        }
        ids = np.argmax(values["logits"][:, -1:, :], axis=-1).astype(np.int64)
        frame = {"elapsed": elapsed, "next_ids": ids[:, 0].tolist(), "taps": []}
        frame.update(active_rows=row_ids.copy(), input_length=positions.shape[1])
        if step == 0:
            frame["valid_prefill_tokens_per_row"] = [elapsed] * rows
        frame["outputs"] = {
            n: tensor_hash(
                v[:, :, :elapsed, :] if n.endswith((".key", ".value")) else v
            )
            for n, v in values.items()
            if n.startswith("present.") or n == "logits"
        }
        frames.append(frame)
    receipts["batch"] = frames
    (output / "capture.json").write_text(json.dumps(receipts, indent=2))
    (output / "runtime.json").write_text(
        json.dumps(loaded_stack_hashes(package), indent=2)
    )
    directory.close()
    if args.reference:
        reference = json.loads(args.reference.read_text())
        if set(reference) != set(receipts):
            raise ValueError("case set mismatch")
        for key, frames in receipts.items():
            if reference[key] != frames:
                raise ValueError(f"Decoder output mismatch in {key}")


if __name__ == "__main__":
    main()
