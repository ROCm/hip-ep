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
2. Accuracy of each --accuracy-models model (e.g. fp16 CNNs) on MIGraphX and
   HIP against ORT CPU, with standard-normal inputs; MIGraphX must reach
   cosine >= 0.999.
3. Repeated create/run/destroy of sessions for each backend in --loop
   (hip-ep "migraphx" and "hip", and "standalone" = the umbrella EP's own
   MIGraphX profile when --standalone-lib is given); reports process memory
   growth per iteration after the first, so growth inside MIGraphX itself can
   be told apart from growth in hip-ep.

CPU fallback is disabled for every EP session.

Usage:
    python migraphx_coexistence_check.py --ep-lib <hipgpu.dll|libhipgpu.so>
        --config <morphizen_config.json> --model resnet50.onnx
"""

import argparse
import ctypes
import os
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
    p.add_argument("--loop", default="migraphx", help="comma-separated backends")
    p.add_argument(
        "--loop-model",
        help="model for the create/destroy loop "
        "(default: --model); a small one keeps the soak short",
    )
    p.add_argument("--standalone-lib", help="amdgpu-ep library for 'standalone'")
    p.add_argument(
        "--plugin-lib",
        help="hipep_migraphx library: also loop compile/release through its C "
        "ABI directly (no ORT, no EP) to split MIGraphX's own memory growth "
        "from the EP's",
    )
    p.add_argument(
        "--hip-lib",
        help="HIP runtime library; with --plugin-lib, also run each program "
        "once on hipMalloc'd buffers (fp32 models) before releasing it",
    )
    p.add_argument(
        "--accuracy-models",
        default="",
        help="comma-separated models checked on migraphx and hip",
    )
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

    standalone = []
    if args.standalone_lib:
        # Devices that appear once the umbrella EP is registered.
        known_names = {d.ep_name for d in ort.get_ep_devices()}
        ort.register_execution_provider_library("amdgpu", args.standalone_lib)
        standalone = [d for d in ort.get_ep_devices() if d.ep_name not in known_names]
        print("standalone EP devices:", [d.ep_name for d in standalone])

    def session(backend, model=args.model):
        so = ort.SessionOptions()
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        if backend == "standalone":
            so.add_provider_for_devices(standalone, {"profile": "migraphx"})
        else:
            so.add_provider_for_devices(
                devices, {"config_file": args.config, "gpu_backend": backend}
            )
        return ort.InferenceSession(model, sess_options=so)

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

    for model in filter(None, args.accuracy_models.split(",")):
        mcpu = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
        mi = mcpu.get_inputs()[0]
        mx = np.random.default_rng(11).standard_normal(mi.shape).astype(np.float32)
        mref = mcpu.run(None, {mi.name: mx})[0]
        for backend in ("migraphx", "hip"):
            out = session(backend, model).run(None, {mi.name: mx})[0]
            c = cosine(out, mref)
            top1 = int(np.argmax(out)) == int(np.argmax(mref))
            print(
                f"accuracy {os.path.basename(model)} {backend}: cosine={c:.6f} "
                f"max|diff|={np.max(np.abs(out - mref)):.4g} top1={top1}"
            )
            if backend == "migraphx":
                failed |= not c >= 0.999

    loop_model = args.loop_model or args.model
    lcpu = ort.InferenceSession(loop_model, providers=["CPUExecutionProvider"])
    linp = lcpu.get_inputs()[0]
    lx = np.random.default_rng(7).standard_normal(linp.shape).astype(np.float32)
    lref = lcpu.run(None, {linp.name: lx})[0]
    proc = psutil.Process()
    for backend in args.loop.split(","):
        if backend == "standalone" and not standalone:
            print("[SKIP] standalone: no umbrella EP device")
            continue
        mem = []
        for i in range(args.iterations):
            s = session(backend, loop_model)
            c = cosine(s.run(None, {linp.name: lx})[0], lref)
            del s
            info = proc.memory_info()  # "private" is Windows-only
            mem.append(getattr(info, "private", info.rss) / 2**20)
            print(f"{backend} create/destroy {i}: cosine={c:.6f} mem={mem[-1]:.0f} MiB")
            failed |= not c >= 0.999
        per_iter = (mem[-1] - mem[0]) / max(1, len(mem) - 1)
        print(
            f"{backend}: memory {mem[0]:.0f} -> {mem[-1]:.0f} MiB, "
            f"{per_iter:+.1f} MiB per create/destroy after the first"
        )

    if args.plugin_lib:
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(os.path.dirname(os.path.abspath(args.plugin_lib)))
        lib = ctypes.CDLL(args.plugin_lib)
        lib.hipep_mgx_compile.restype = ctypes.c_int
        lib.hipep_mgx_release.argtypes = [ctypes.c_void_p]
        dims = (ctypes.c_size_t * len(linp.shape))(*linp.shape)
        dims_ptr = (ctypes.POINTER(ctypes.c_size_t) * 1)(dims)
        names = (ctypes.c_char_p * 1)(linp.name.encode())
        ranks = (ctypes.c_size_t * 1)(len(linp.shape))
        err = ctypes.create_string_buffer(1024)
        hip = ctypes.CDLL(args.hip_lib) if args.hip_lib else None

        def run_once(prog):
            # One eval on device buffers (contents irrelevant), as Compute does.
            lib.hipep_mgx_num_outputs.restype = ctypes.c_size_t
            n_out = lib.hipep_mgx_num_outputs(prog)
            sizes = [int(np.prod(linp.shape)) * 4]
            for j in range(n_out):
                d = (ctypes.c_size_t * 16)()
                r = ctypes.c_size_t()
                lib.hipep_mgx_output_shape(
                    prog, ctypes.c_size_t(j), d, ctypes.c_size_t(16), ctypes.byref(r)
                )
                sizes.append(int(np.prod(list(d)[: r.value])) * 4)
            bufs = [ctypes.c_void_p() for _ in sizes]
            for b, n in zip(bufs, sizes):
                hip.hipMalloc(ctypes.byref(b), ctypes.c_size_t(n))
            ins = (ctypes.c_void_p * 1)(bufs[0])
            outs = (ctypes.c_void_p * n_out)(*bufs[1:])
            rc = lib.hipep_mgx_run(
                prog,
                ctypes.c_size_t(1),
                names,
                ins,
                ctypes.c_size_t(n_out),
                outs,
                err,
                ctypes.c_size_t(len(err)),
            )
            for b in bufs:
                hip.hipFree(b)
            if rc != 0:
                print("plugin run failed:", err.value.decode())
            return rc == 0

        mem = []
        for i in range(args.iterations):
            prog = ctypes.c_void_p()
            rc = lib.hipep_mgx_compile(
                loop_model.encode(),
                ctypes.c_size_t(1),
                names,
                dims_ptr,
                ranks,
                ctypes.byref(prog),
                err,
                ctypes.c_size_t(len(err)),
            )
            if rc != 0:
                print("plugin compile failed:", err.value.decode())
                failed = True
                break
            if hip is not None and not run_once(prog):
                failed = True
                break
            lib.hipep_mgx_release(prog)
            info = proc.memory_info()
            mem.append(getattr(info, "private", info.rss) / 2**20)
            print(f"plugin-only compile/release {i}: mem={mem[-1]:.0f} MiB")
        if mem:
            print(
                f"plugin-only: memory {mem[0]:.0f} -> {mem[-1]:.0f} MiB, "
                f"{(mem[-1] - mem[0]) / max(1, len(mem) - 1):+.1f} MiB per "
                "compile/release after the first"
            )

    print("FAILED" if failed else "PASSED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
