#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Reference inputs for the Loom device test from llama.cpp's gguf-py.

For an encoding, writes random GGML blocks (weights.bin) and, for each M,
activations (a_<m>.f32, F16 values), the float64 product with the weights
gguf-py decodes (ref_<m>.f64), and a per-output bound (bound_<m>.f64):
2^-10 of the sum of |activation| times the magnitude of the terms that form
each weight. The scale fields of each block layout are set to small values so
outputs stay within the F16 range; every other byte is random.

Needs numpy and gguf-py (pip install gguf, or a llama.cpp checkout's gguf-py
directory on --gguf-py).
"""

import sys

from reference_case import write_case

# Scale fields by encoding: (byte offset, role). "d" scales the quantized
# values; "min" is a separate additive term (the weight is d*q + min or
# d*q - min), so the bound counts both terms. Offsets follow ggml's block
# structs (ggml-common.h).
SCALE_FIELDS = {
    "q4_0": [(0, "d")],
    "q4_1": [(0, "d"), (2, "min")],
    "q5_0": [(0, "d")],
    "q5_1": [(0, "d"), (2, "min")],
    "q8_0": [(0, "d")],
    "q2_K": [(80, "d"), (82, "min")],
    "q3_K": [(108, "d")],
    "q4_K": [(0, "d"), (2, "min")],
    "q5_K": [(0, "d"), (2, "min")],
    "q6_K": [(208, "d")],
    "iq1_s": [(0, "d")],
    "iq1_m": [],  # F16 scale packed into the scales' top nibbles; see below
    "iq2_xxs": [(0, "d")],
    "iq2_xs": [(0, "d")],
    "iq2_s": [(0, "d")],
    "iq3_xxs": [(0, "d")],
    "iq3_s": [(0, "d")],
    "iq4_nl": [(0, "d")],
    "iq4_xs": [(0, "d")],
    "mxfp4": [],  # E8M0 exponent at byte 0; see below
}


def import_gguf(path):
    if path:
        sys.path.insert(0, str(path))
    import numpy  # noqa: F401
    from gguf import GGMLQuantizationType, quants
    from gguf.constants import GGML_QUANT_SIZES

    return GGMLQuantizationType, quants, GGML_QUANT_SIZES


class Reference:
    def __init__(self, gguf_path=None):
        import numpy as np

        self.np = np
        self.types, self.quants, self.sizes = import_gguf(gguf_path)

    def serves(self, encoding):
        return encoding in SCALE_FIELDS

    def layout(self, encoding):
        """(block elements, block bytes) as gguf-py defines them."""
        return self.sizes[self.types[encoding.upper()]]

    def _blocks(self, encoding, count, rng):
        np = self.np
        _, block_bytes = self.layout(encoding)
        blocks = rng.integers(0, 256, size=(count, block_bytes), dtype=np.uint8)
        for offset, _ in SCALE_FIELDS[encoding]:
            scale = rng.uniform(2.0**-11, 2.0**-8, size=count).astype(np.float16)
            blocks[:, offset : offset + 2] = scale.view(np.uint8).reshape(count, 2)
        if encoding == "iq1_m":
            # The F16 scale's four nibbles are the top nibbles of the four
            # little-endian uint16 scale words at bytes 48..55.
            scale = rng.uniform(2.0**-11, 2.0**-8, size=count).astype(np.float16)
            bits = scale.view(np.uint16)
            for word in range(4):
                nibble = ((bits >> (4 * word)) & 0xF).astype(np.uint8)
                high = 48 + 2 * word + 1
                blocks[:, high] = (blocks[:, high] & 0x0F) | (nibble << 4)
        if encoding == "mxfp4":
            blocks[:, 0] = rng.integers(118, 124, size=count)  # 2^-9 .. 2^-4
        return blocks

    def _decode(self, encoding, blocks, n, k):
        weights = self.quants.dequantize(
            blocks.reshape(-1), self.types[encoding.upper()]
        )
        return weights.astype(self.np.float64).reshape(n, k)

    def sample(self, encoding, n, k, rng):
        """Random blocks for an N x K weight, the weights gguf-py decodes from
        them (float64) and each weight's term magnitude for the bound."""
        np = self.np
        elements, _ = self.layout(encoding)
        blocks = self._blocks(encoding, n * (k // elements), rng)
        weights = self._decode(encoding, blocks, n, k)
        fields = SCALE_FIELDS[encoding]
        if any(role == "min" for _, role in fields):
            # Decode each term alone by zeroing the other term's scale.
            terms = []
            for keep in ("d", "min"):
                part = blocks.copy()
                for offset, role in fields:
                    if role != keep:
                        part[:, offset : offset + 2] = 0
                terms.append(np.abs(self._decode(encoding, part, n, k)))
            magnitude = terms[0] + terms[1]
        else:
            magnitude = np.abs(weights)
        return blocks, weights, magnitude

    def write(self, encoding, n, k, rows, directory, seed):
        rng = self.np.random.default_rng(seed)
        blocks, weights, magnitude = self.sample(encoding, n, k, rng)
        write_case(self.np, blocks, weights, magnitude, rows, directory, rng)
