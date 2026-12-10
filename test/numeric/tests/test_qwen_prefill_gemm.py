#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Qualification of the opt-in Qwen prefill WMMA choices."""

import ctypes
import os
import subprocess
import sys

import numpy as np
import pytest


@pytest.mark.parametrize(
    "n,k,padded,m,asymmetric,tuned",
    [
        (34816, 5120, False, 256, False, True),
        (5120, 17408, False, 256, False, True),
        (5120, 6144, True, 256, False, True),
        (10240, 5120, False, 256, False, False),
        (14336, 5120, False, 256, False, False),
        (5120, 6144, True, 255, False, False),
        (5120, 6144, True, 256, True, False),
    ],
)
def test_qwen_prefill_gemm(n, k, padded, m, asymmetric, tuned, monkeypatch):
    library = os.environ.get("HIP_CUSTOM_KERNEL_LIBRARY")
    runtime = os.environ.get("HIP_RUNTIME_LIBRARY")
    if not library or not runtime:
        pytest.skip("Set HIP_CUSTOM_KERNEL_LIBRARY and HIP_RUNTIME_LIBRARY")
    monkeypatch.setenv("HIPDNN_EP_EXPERIMENTAL_QWEN_PREFILL_GEMM", "1")
    monkeypatch.setenv("HIPDNN_MATMUL_AUTOTUNE_LOG", "1")
    monkeypatch.delenv("HIPDNN_MATMUL_NBITS_WMMA_CFG", raising=False)
    child = subprocess.run(
        [
            sys.executable,
            __file__,
            str(n),
            str(k),
            str(int(padded)),
            str(m),
            str(int(asymmetric)),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    if child.returncode == 77:
        pytest.skip("Qwen prefill choices are specific to gfx1151")
    assert child.returncode == 0, child.stdout + child.stderr
    log = f"experimental Qwen prefill M={m} N={n} K={k}"
    assert (log in child.stderr) == tuned
    if tuned:
        stride = k // 2 + 128 if padded else 0
        config = 21 if padded else 96
        assert f"{log} stride={stride} -> config[{config}]" in child.stderr


def run_qwen_prefill_gemm(n, k, padded, m, asymmetric):
    library = os.environ["HIP_CUSTOM_KERNEL_LIBRARY"]
    runtime = os.environ["HIP_RUNTIME_LIBRARY"]
    hip = ctypes.CDLL(runtime)
    kernels = ctypes.CDLL(library)
    if kernels.hip_matmul_nbits_u4_wmma_ext_device() != 1:
        sys.exit(77)

    pointer = ctypes.c_void_p
    hip.hipMalloc.argtypes = [ctypes.POINTER(pointer), ctypes.c_size_t]
    hip.hipFree.argtypes = [pointer]
    hip.hipMemcpy.argtypes = [pointer, pointer, ctypes.c_size_t, ctypes.c_int]
    hip.hipStreamCreate.argtypes = [ctypes.POINTER(pointer)]
    hip.hipStreamDestroy.argtypes = [pointer]
    hip.hipStreamSynchronize.argtypes = [pointer]
    kernel = kernels.hip_matmul_nbits_u4_wmma_stride
    kernel.argtypes = (
        [pointer]
        + [ctypes.c_int] * 5
        + [pointer, ctypes.c_int]
        + [pointer] * 4
        + [ctypes.c_int] * 2
    )
    rng = np.random.default_rng(2026)
    gs = 32
    stride = k // 2 + (128 if padded else 0)
    arrays = {
        "a": rng.normal(0, 0.3, (m, k)).astype(np.float16),
        "b": rng.integers(0, 256, (n, stride), dtype=np.uint8),
        "scales": rng.uniform(0.005, 0.02, (n, k // gs)).astype(np.float16),
        "output": np.full((m, n), np.nan, np.float16),
    }
    if asymmetric:
        arrays["zeros"] = np.full((n, k // gs), 5, np.float16)
    addresses = {}
    stream = pointer()
    try:
        for name, array in arrays.items():
            address = pointer()
            assert hip.hipMalloc(ctypes.byref(address), array.nbytes) == 0
            addresses[name] = address
            assert hip.hipMemcpy(address, array.ctypes.data, array.nbytes, 1) == 0
        assert hip.hipStreamCreate(ctypes.byref(stream)) == 0
        assert (
            kernel(
                stream,
                -1,
                m,
                n,
                k,
                gs,
                addresses["a"],
                k,
                addresses["b"],
                addresses["scales"],
                addresses.get("zeros"),
                addresses["output"],
                n,
                stride if padded else 0,
            )
            == 0
        )
        assert hip.hipStreamSynchronize(stream) == 0
        assert (
            hip.hipMemcpy(
                arrays["output"].ctypes.data,
                addresses["output"],
                arrays["output"].nbytes,
                2,
            )
            == 0
        )
        assert np.isfinite(arrays["output"]).all()
        rows = np.array([0, 1, 31, 127, 128, m - 1])
        cols = np.array([0, 1, 31, 127, 128, n // 2, n - 1])
        packed = arrays["b"][cols, : k // 2]
        weights = np.stack((packed & 15, packed >> 4), axis=-1).reshape(len(cols), k)
        zero = (
            np.repeat(arrays["zeros"][cols].astype(np.float32), gs, axis=1)
            if asymmetric
            else 8
        )
        weights = (weights.astype(np.float32) - zero) * np.repeat(
            arrays["scales"][cols].astype(np.float32), gs, axis=1
        )
        expected = arrays["a"][rows].astype(np.float32) @ weights.T
        np.testing.assert_allclose(
            arrays["output"][np.ix_(rows, cols)], expected, atol=0.02, rtol=0.02
        )
    finally:
        if stream.value:
            assert hip.hipStreamDestroy(stream) == 0
        for address in addresses.values():
            assert hip.hipFree(address) == 0


if __name__ == "__main__":
    run_qwen_prefill_gemm(
        int(sys.argv[1]),
        int(sys.argv[2]),
        bool(int(sys.argv[3])),
        int(sys.argv[4]),
        bool(int(sys.argv[5])),
    )
