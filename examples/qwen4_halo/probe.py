#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Run a HIP EP kernel on the requested physical Radeon and record ORT placement."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys


def adapters(runtime):
    hip = ctypes.WinDLL(str(runtime / "amdhip64_7.dll"))
    count = ctypes.c_int()
    if hip.hipGetDeviceCount(ctypes.byref(count)):
        raise RuntimeError("hipGetDeviceCount failed")
    result = []
    for ordinal in range(count.value):
        name, bus = ctypes.create_string_buffer(256), ctypes.create_string_buffer(32)
        if hip.hipDeviceGetName(name, len(name), ordinal) or hip.hipDeviceGetPCIBusId(
            bus, len(bus), ordinal
        ):
            raise RuntimeError(f"Cannot identify HIP adapter {ordinal}")
        result.append(
            {"name": name.value.decode(), "pci": bus.value.decode(), "ordinal": ordinal}
        )
    return result


def measure(args, visible):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper

    if len(visible) != 1 or visible[0]["pci"] != args.pci:
        raise RuntimeError(f"Unexpected HIP visibility: {visible}")
    provider = "AMDGPUExecutionProvider"
    ort.register_execution_provider_library(provider, str(args.bin / "amdgpu-ep.dll"))
    devices = [
        d
        for d in ort.get_ep_devices()
        if d.ep_name == provider
        and d.device.metadata.get("Description") == visible[0]["name"]
    ]
    if len(devices) != 1:
        raise RuntimeError(f"Expected one matching ORT device for {visible[0]}")
    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options.add_provider_for_devices(devices, {"profile": "hip"})
    options.enable_profiling = True
    options.profile_file_prefix = str(args.output / "ort")
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 2048])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, 2048])
    graph = helper.make_graph(
        [helper.make_node("Add", ["x", "x"], ["y"])], "adapter_probe", [x], [y]
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=10
    )
    onnx.checker.check_model(model)
    session = ort.InferenceSession(model.SerializeToString(), sess_options=options)
    values = np.arange(2048, dtype=np.float16)[None, :]
    np.testing.assert_array_equal(session.run(["y"], {"x": values})[0], values + values)
    profile = Path(session.end_profiling())
    events = json.loads(profile.read_text())
    nodes = [evt for evt in events if evt.get("args", {}).get("provider") == provider]
    if not nodes:
        raise RuntimeError(f"No HIP EP execution in {profile}")
    report = dict(
        hip=visible[0],
        ort=devices[0].device.metadata,
        profile=str(profile),
        provider=provider,
        kernels=[evt["name"] for evt in nodes],
    )
    (args.output / "adapter.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--adapter", required=True, help="unique substring of HIP adapter name"
    )
    parser.add_argument("--pci", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.bin, args.output = args.bin.resolve(), args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["PATH"] = str(args.bin) + os.pathsep + os.environ["PATH"]
    os.environ["AMDGPU_EP_PATH"] = str(args.bin / "amdgpu-ep.dll")
    with os.add_dll_directory(str(args.bin)):
        visible = adapters(args.bin)
        if args.pci:
            measure(args, visible)
            return
        selected = [g for g in visible if args.adapter.lower() in g["name"].lower()]
        if len(selected) != 1:
            raise RuntimeError(
                f"Ambiguous or missing adapter {args.adapter!r}: {visible}"
            )
        gpu = selected[0]
        env = dict(os.environ, HIP_VISIBLE_DEVICES=str(gpu["ordinal"]))
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--bin",
                str(args.bin),
                "--adapter",
                args.adapter,
                "--output",
                str(args.output),
                "--pci",
                gpu["pci"],
            ],
            env=env,
            cwd=args.output,
            check=True,
        )


if __name__ == "__main__":
    main()
