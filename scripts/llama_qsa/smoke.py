#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Compile and execute a native Llama Original smoke request."""

import time
from common import WORK, save
from native_inference import Native
import torch

torch.set_num_threads(2)
started = time.perf_counter()
model = Native(WORK / "models/Original", 4160)
loaded = time.perf_counter()
ids = torch.arange(16, device="cuda", dtype=torch.int64)[None] + 100
y = model.forward(ids)
assert torch.isfinite(y).all()
save(
    WORK / "smoke.json",
    dict(
        state="passed",
        load_seconds=loaded - started,
        first_request_seconds=time.perf_counter() - loaded,
        logits_shape=list(y.shape),
        logits_norm=float(y.float().norm()),
        argmax=int(y.argmax()),
    ),
)
print((WORK / "smoke.json").read_text(), flush=True)
