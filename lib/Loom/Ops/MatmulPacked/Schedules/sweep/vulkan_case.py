#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""One (encoding, shape, M) on llama.cpp's Vulkan backend, in its own
process; the vulkan stage (vulkan.py) runs it twice per point.

Usage: vulkan_case.py ADAPTER PCI INPUTS GGML_TYPE N K M SAMPLES

ADAPTER is libloom_ggml_vulkan.so (test/unit/loom/ggml). PCI is the PCI bus id
of the GPU the Loom side ran on; the adapter runs on the Vulkan device with
that id or fails. INPUTS is the inputs stage's directory for the shape:
weights.bin, a_<M>.f32 and ref_<M>.npz.

Builds one GGML MUL_MAT of the weights and the activations (F32 output) per
weight copy, with enough copies that the rotation reads at least COLD_BYTES of
weights (at most MAX_COPIES, and within MEMORY_BYTES of device memory), so
every compute reads its weights from memory as the time stage's launches do.
Then it computes at least WARMUPS times and until WARMUP_SECONDS have passed,
prints BEGIN, computes SAMPLES times, and prints END. With
GGML_VK_PERF_LOGGER=1 and GGML_VK_PERF_LOGGER_FREQUENCY=1 in the environment,
GGML prints each compute's GPU time ("Total time: <us> us.") to stderr in
between. Finally prints one JSON line: the device, the copies, the warm-up,
and the worst error of the sampled outputs against the float64 reference as a
fraction of its bound (the bound of F16 operands and F32 accumulation; Vulkan
may use cheaper arithmetic, so this is reported, not checked).

When GGML's Vulkan backend has no kernel for the MUL_MAT, prints
{"unsupported": <message>} instead and exits with UNSUPPORTED; any other
failure exits nonzero with its message."""

import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np

from config import COLD_BYTES, WARMUP_SECONDS, WARMUPS

MAX_COPIES = 128
MEMORY_BYTES = 6 << 30
# The exit status of an unsupported MUL_MAT, and the adapter's status for it.
UNSUPPORTED = 4
ADAPTER_UNSUPPORTED = 2


class Unsupported(Exception):
    """GGML's Vulkan backend has no kernel for this MUL_MAT."""


class VulkanMatmul:
    """One GGML MUL_MAT on the Vulkan backend through the adapter library."""

    def __init__(self, library, ggml_type, m, n, k, pci, weights, activations):
        self.lib = library
        self.handle = ctypes.c_void_p()
        self._check(
            library.loom_ggml_vulkan_create(
                ggml_type,
                m,
                n,
                k,
                pci.encode(),
                weights,
                len(weights),
                activations,
                len(activations),
                ctypes.byref(self.handle),
            )
        )

    @staticmethod
    def load(path):
        lib = ctypes.CDLL(str(path))
        handle, size = ctypes.c_void_p, ctypes.c_size_t
        lib.loom_ggml_vulkan_create.argtypes = [
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_char_p,
            size,
            ctypes.c_char_p,
            size,
            ctypes.POINTER(handle),
        ]
        lib.loom_ggml_vulkan_compute.argtypes = [handle]
        lib.loom_ggml_vulkan_download.argtypes = [handle, ctypes.c_void_p, size]
        lib.loom_ggml_vulkan_device.argtypes = [handle]
        lib.loom_ggml_vulkan_device.restype = ctypes.c_char_p
        lib.loom_ggml_vulkan_pci.argtypes = [handle]
        lib.loom_ggml_vulkan_pci.restype = ctypes.c_char_p
        lib.loom_ggml_vulkan_release.argtypes = [handle]
        lib.loom_ggml_vulkan_error.restype = ctypes.c_char_p
        return lib

    def _check(self, status):
        if status == ADAPTER_UNSUPPORTED:
            raise Unsupported(self.lib.loom_ggml_vulkan_error().decode())
        if status:
            raise RuntimeError(self.lib.loom_ggml_vulkan_error().decode())

    def compute(self):
        self._check(self.lib.loom_ggml_vulkan_compute(self.handle))

    def download(self, count):
        out = np.zeros(count, dtype=np.float32)
        self._check(
            self.lib.loom_ggml_vulkan_download(
                self.handle, out.ctypes.data_as(ctypes.c_void_p), out.nbytes
            )
        )
        return out

    def device(self):
        return self.lib.loom_ggml_vulkan_device(self.handle).decode()

    def pci(self):
        return self.lib.loom_ggml_vulkan_pci(self.handle).decode()

    def release(self):
        if self.handle:
            self.lib.loom_ggml_vulkan_release(self.handle)
            self.handle = ctypes.c_void_p()


def copies_for(weight_bytes, traffic_bytes):
    """Weight copies whose rotation spans COLD_BYTES, within the caps."""
    return min(
        MAX_COPIES,
        COLD_BYTES // weight_bytes + 1,
        max(1, MEMORY_BYTES // traffic_bytes),
    )


def main():
    library, pci, inputs, ggml_type, n, k, m, samples = sys.argv[1:9]
    inputs = Path(inputs)
    ggml_type, n, k, m, samples = map(int, (ggml_type, n, k, m, samples))
    weights = (inputs / "weights.bin").read_bytes()
    activations = (inputs / f"a_{m}.f32").read_bytes()
    traffic = len(weights) + len(activations) + m * n * 4
    copies = copies_for(len(weights), traffic)
    lib = VulkanMatmul.load(library)
    cases = []
    try:
        try:
            for _ in range(copies):
                cases.append(
                    VulkanMatmul(lib, ggml_type, m, n, k, pci, weights, activations)
                )
        except Unsupported as reason:
            print(json.dumps({"unsupported": str(reason)}), flush=True)
            raise SystemExit(UNSUPPORTED)
        launches = 0
        start = time.perf_counter()
        while launches < WARMUPS or time.perf_counter() - start < WARMUP_SECONDS:
            cases[launches % copies].compute()
            launches += 1
        warmup_seconds = time.perf_counter() - start
        print("BEGIN", flush=True)
        for i in range(samples):
            cases[(launches + i) % copies].compute()
        print("END", flush=True)
        y = cases[0].download(m * n).astype(np.float64)
        reference = np.load(inputs / f"ref_{m}.npz")
        picked = y[reference["idx"]]
        finite = bool(np.isfinite(y).all())
        error = (
            float(np.max(np.abs(picked - reference["ref"]) / reference["bound"]))
            if finite
            else None
        )
        print(
            json.dumps(
                {
                    "device": cases[0].device(),
                    "pci_bus_id": cases[0].pci(),
                    "weight_copies": copies,
                    "rotated_weight_bytes": copies * len(weights),
                    "cold": copies * len(weights) >= COLD_BYTES,
                    "traffic_bytes_per_launch": traffic,
                    "warmups": launches,
                    "warmup_seconds": warmup_seconds,
                    "finite": finite,
                    "error_of_bound": error,
                }
            ),
            flush=True,
        )
    finally:
        for case in cases:
            case.release()


if __name__ == "__main__":
    main()
