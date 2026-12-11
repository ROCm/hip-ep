#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Independent NumPy oracle for FP16 activations and retained BF16 scales."""

import numpy as np
from ml_dtypes import bfloat16


def quantize(x):
    x = np.asarray(x, dtype=np.float16)
    groups = x.astype(np.float32).reshape(*x.shape[:-1], -1, 32)
    low, high = np.minimum(groups.min(-1), 0), np.maximum(groups.max(-1), 0)

    def bf(value):
        return np.asarray(value, dtype=bfloat16).astype(np.float32)

    scale = bf(np.maximum(bf(high - low), bf(1e-6)) / 255)
    zero = np.clip(-128 - np.rint(bf(low / scale)), -128, 127).astype(np.int8)
    payload = np.clip(
        np.rint(bf(groups / scale[..., None])) + zero[..., None], -128, 127
    ).astype(np.int8)
    dequantized = (
        (payload.astype(np.float32) - zero[..., None].astype(np.float32))
        * scale[..., None]
    ).astype(np.float16)
    return (
        dequantized.reshape(x.shape),
        payload.reshape(x.shape),
        scale.astype(bfloat16),
        zero,
    )
