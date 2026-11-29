#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""
GPU check for the MIGraphX backend (docs/design/migraphx-backend.md):

1. Coexistence: a gpu_backend=hip session and a gpu_backend=migraphx session
   of the same model live in one process and run alternately; both must match
   ORT CPU (cosine >= 0.999). Both backends load their own LLVM/COMGR-based
   runtimes, so this is where symbol or runtime clashes would show.
2. Repeated create/run/destroy of MIGraphX sessions; reports the change in
   process private memory between the first and last iteration.

CPU fallback is disabled for every EP session.

Usage:
    python migraphx_coexistence_check.py --ep-lib <hipgpu.dll|libhipgpu.so>
        --config <morphizen_config.json> --model resnet50.onnx
"""

import argparse
import sys

import numpy as np
import onnxruntime as ort
import psutil


def cosine(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ep-lib", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--iterations", type=int, default=10)
    args = p.parse_args()

    ort.register_execution_provider_library("hipgpu", args.ep_lib)
    devices = [
        d
        for d in ort.get_ep_devices()
        if d.ep_name not in ("CPUExecutionProvider", "DmlExecutionProvider")
    ]
    print("EP devices:", [d.ep_name for d in devices])
    if not devices:
        sys.exit("no hip-ep device found")

    def session(backend):
        so = ort.SessionOptions()
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        so.add_provider_for_devices(
            devices, {"config_file": args.config, "gpu_backend": backend}
        )
        return ort.InferenceSession(args.model, sess_options=so)

    cpu = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    inp = cpu.get_inputs()[0]
    x = np.random.default_rng(42).standard_normal(inp.shape).astype(np.float32)
    ref = cpu.run(None, {inp.name: x})[0]

    failed = False
    hip, mgx = session("hip"), session("migraphx")
    for i in range(3):
        for name, s in (("hip", hip), ("migraphx", mgx)):
            c = cosine(s.run(None, {inp.name: x})[0], ref)
            print(f"coexistence run {i} {name}: cosine={c:.6f}")
            failed |= not c >= 0.999  # also catches NaN
    del hip, mgx

    proc = psutil.Process()
    mem = []
    for i in range(args.iterations):
        s = session("migraphx")
        c = cosine(s.run(None, {inp.name: x})[0], ref)
        del s
        info = proc.memory_info()  # "private" is Windows-only
        mem.append(getattr(info, "private", info.rss) / 2**20)
        print(f"create/destroy {i}: cosine={c:.6f} private={mem[-1]:.0f} MiB")
        failed |= not c >= 0.999
    print(
        f"private memory growth {mem[0]:.0f} -> {mem[-1]:.0f} MiB "
        f"({mem[-1] - mem[0]:+.0f} MiB over {args.iterations - 1} iterations)"
    )

    print("FAILED" if failed else "PASSED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
