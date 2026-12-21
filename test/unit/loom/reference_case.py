#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""The files one Loom device-test case reads (loom_device_numerics.py), from
packed blocks, the weights a reference decodes from them and each weight's
term magnitude: weights.bin and, per M, a_<m>.f32 (F16 values), ref_<m>.f64
(float64 product) and bound_<m>.f64 (2^-10 of the sum of |activation| x
magnitude)."""

import math
from pathlib import Path


def write_case(np, blocks, weights, magnitude, rows, directory, rng):
    """Writes weights.bin and, per M, a_<m>.f32, ref_<m>.f64 and bound_<m>.f64
    for the device runner."""
    k = weights.shape[1]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    blocks.tofile(directory / "weights.bin")
    for m in rows:
        a = rng.uniform(-1.0, 1.0, size=(m, k)).astype(np.float16)
        a64 = a.astype(np.float64)
        a.astype(np.float32).tofile(directory / f"a_{m}.f32")
        (a64 @ weights.T).tofile(directory / f"ref_{m}.f64")
        bound = math.ldexp(1.0, -10) * (np.abs(a64) @ magnitude.T)
        bound.tofile(directory / f"bound_{m}.f64")
