#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Writes data/golden-decode/<encoding>.npz for every encoding in
lib/Loom/Formats/Formats.def: random blocks for one 16 x 512 weight and the
weights GGML decodes from them, from gguf-py (gguf_reference.py) where it
serves the encoding, otherwise from GGML's CPU decoder (ggml_reference.py).
Run it against the GGML commit lib/Loom/Formats/Recipes/data/NOTICE.txt
names, and commit the output; Loom.DeviceNumericsGolden reads it.

Usage: make_golden_decode.py --gguf-py DIR --ggml-reference LIB [--output DIR]
"""

import argparse
from pathlib import Path
import re

from ggml_reference import GgmlReference
from golden_reference import DATA
from gguf_reference import Reference

N, K = 16, 512
FORMATS = Path(__file__).resolve().parents[3] / "lib/Loom/Formats/Formats.def"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf-py", type=Path, required=True)
    parser.add_argument("--ggml-reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DATA)
    args = parser.parse_args()
    import numpy as np

    gguf, ggml = Reference(args.gguf_py), GgmlReference(args.ggml_reference)
    encodings = re.findall(
        r'^HIP_LOOM_PACKED_DECODER\("(\w+)"', FORMATS.read_text(), re.M
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for seed, encoding in enumerate(encodings):
        reference = gguf if gguf.serves(encoding) else ggml
        if not reference.serves(encoding):
            raise SystemExit(f"no reference decodes {encoding}")
        rng = np.random.default_rng(1000 + seed)
        blocks, weights, magnitude = reference.sample(encoding, N, K, rng)
        arrays = {
            "blocks": blocks.reshape(-1, reference.layout(encoding)[1]),
            "weights": weights.astype(np.float32),
        }
        assert (arrays["weights"].astype(np.float64) == weights).all(), encoding
        if not np.array_equal(magnitude, np.abs(weights)):
            arrays["magnitude"] = magnitude.astype(np.float32)
        np.savez_compressed(args.output / f"{encoding}.npz", **arrays)
        print(f"{encoding}: {arrays['blocks'].shape[0]} blocks")


if __name__ == "__main__":
    main()
