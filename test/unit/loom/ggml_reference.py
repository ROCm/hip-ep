#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Reference inputs for the Loom device test from GGML's CPU quantizers.

For encodings gguf-py cannot dequantize (Q8_1, Q8_K, Q1_0, Q2_0) and the
other recent ones, the oracle is a validation-only library linked to a
pinned llama.cpp's GGML (ggml-quants.h): it reports GGML's block layout,
quantizes random weights with GGML's reference quantizer, replaces the codes
of every other block with random bytes, and decodes the blocks with GGML's
dequantizer. The files written match gguf_reference.py:
weights.bin, and per M a_<m>.f32 (F16 values), ref_<m>.f64 (float64
product) and bound_<m>.f64 (2^-10 of the sum of |activation| x |weight|).

The library, libloom_ggml_reference.so, exports
loom_ggml_reference_{name,block_elements,block_bytes,quantize,decode,error}.
Build it from test/unit/loom/ggml (see its CMakeLists.txt) against llama.cpp
f749e1390 (ggml 0.18.0), the GGML the shipped schedule measurements used, and
pass it to the build as HIP_EP_LOOM_TEST_GGML_REFERENCE. Needs numpy. Not a
HIP-EP dependency.
"""

import ctypes
from pathlib import Path

from reference_case import write_case

# The quantized-code bytes of each block ([start, end), ggml-common.h); the
# rest are scales and sums. Every other block gets random codes in place of the
# quantizer's, so the fixtures contain every code, not only those the
# quantizer emits; GGML decodes them for the reference.
CODE_BYTES = {
    "q8_1": (4, 36),
    "q8_K": (4, 260),
    "tq1_0": (0, 52),
    "tq2_0": (0, 64),
    "nvfp4": (4, 36),
    "q1_0": (2, 18),
    "q2_0": (2, 18),
}

# GGUF type ids of the encodings this oracle serves.
TYPES = {
    "q8_1": 9,
    "q8_K": 15,
    "tq1_0": 34,
    "tq2_0": 35,
    "nvfp4": 40,
    "q1_0": 41,
    "q2_0": 42,
}


class GgmlReference:
    def __init__(self, library):
        import numpy as np

        self.np = np
        self.path = Path(library)
        lib = ctypes.CDLL(str(self.path))
        lib.loom_ggml_reference_name.restype = ctypes.c_char_p
        lib.loom_ggml_reference_error.restype = ctypes.c_char_p
        lib.loom_ggml_reference_block_elements.restype = ctypes.c_int64
        lib.loom_ggml_reference_block_bytes.restype = ctypes.c_size_t
        for name in ("quantize", "decode"):
            getattr(lib, f"loom_ggml_reference_{name}").restype = ctypes.c_int
        self.lib = lib

    def serves(self, encoding):
        return encoding in TYPES

    def layout(self, encoding):
        """(block elements, block bytes) as GGML defines them."""
        code = TYPES[encoding]
        name = self.lib.loom_ggml_reference_name(code)
        if name is None or name.decode() != encoding:
            raise ValueError(f"GGML type {code} is {name}, expected {encoding}")
        return (
            int(self.lib.loom_ggml_reference_block_elements(code)),
            int(self.lib.loom_ggml_reference_block_bytes(code)),
        )

    def _check(self, status):
        if status:
            raise RuntimeError(self.lib.loom_ggml_reference_error().decode())

    def sample(self, encoding, n, k, rng):
        """GGML blocks for an N x K weight, the weights GGML decodes from them
        (float64) and their magnitude for the bound."""
        np = self.np
        code = TYPES[encoding]
        elements, block_bytes = self.layout(encoding)
        assert k % elements == 0, (encoding, k)
        # Small weights keep F16 outputs in range at K = 2048.
        values = rng.uniform(-1.0, 1.0, size=(n, k)).astype(np.float32) / 64
        size = n * (k // elements) * block_bytes
        blocks = np.zeros(size, dtype=np.uint8)
        f32p = ctypes.POINTER(ctypes.c_float)
        self._check(
            self.lib.loom_ggml_reference_quantize(
                code,
                values.ctypes.data_as(f32p),
                ctypes.c_int64(n),
                ctypes.c_int64(k),
                blocks.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_size_t(size),
            )
        )
        start, end = CODE_BYTES[encoding]
        per_block = blocks.reshape(-1, block_bytes)
        per_block[::2, start:end] = rng.integers(
            0, 256, size=(per_block[::2].shape[0], end - start), dtype=np.uint8
        )
        decoded = np.zeros((n, k), dtype=np.float32)
        self._check(
            self.lib.loom_ggml_reference_decode(
                code,
                blocks.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_int64(n),
                ctypes.c_int64(k),
                ctypes.c_size_t(size),
                decoded.ctypes.data_as(f32p),
            )
        )
        if not np.isfinite(decoded).all() or not np.abs(decoded).max() > 0:
            raise RuntimeError(f"{encoding}: degenerate GGML reference weights")
        weights = decoded.astype(np.float64)
        magnitude = np.abs(weights)
        return blocks, weights, magnitude

    def write(self, encoding, n, k, rows, directory, seed):
        rng = self.np.random.default_rng(seed)
        blocks, weights, magnitude = self.sample(encoding, n, k, rng)
        write_case(self.np, blocks, weights, magnitude, rows, directory, rng)
