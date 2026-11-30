#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""One complete native session per Llama variant with in-place FP16 KV."""

# ruff: noqa: E402
import json
import os
import sys
from pathlib import Path

from common import MAX_CAPACITY, ROOT, WORK, sha

INSTALL = Path(os.environ.get("LLAMA_QSA_INSTALL", WORK / "install"))
os.environ["QSA_HIP_EP_INSTALL"] = str(INSTALL)
os.environ["QSA_MODEL_CACHE"] = str(WORK / "model-cache")
sys.path.insert(0, str(ROOT / "scripts/qsa"))
from runtime import binding, run, session

import torch


class Native:
    def __init__(self, folder, capacity, caches=None):
        assert 1 <= capacity <= MAX_CAPACITY
        self.folder, self.capacity = Path(folder), capacity
        self.export = json.loads((self.folder / "export.json").read_text())
        assert self.export["layers"] == 32 and self.export["vocab_size"] == 128256
        assert sha(self.folder / "original.onnx") == self.export["onnx_sha256"]
        if self.export["variant"] == "Eight":
            assert (
                sha(self.folder / "qsa.selectors.bin")
                == self.export["selector_data_sha256"]
            )
        self.sess = session(self.folder / "original.onnx")
        self.caches = (
            caches
            if caches is not None
            else {
                f"past_{i}_{kind}": torch.empty(
                    (1, 8, capacity, 128), dtype=torch.float16, device="cuda"
                )
                for i in range(32)
                for kind in ["key", "value"]
            }
        )
        assert len(self.caches) == 64
        assert all(
            t.shape == (1, 8, capacity, 128) and t.dtype == torch.float16
            for t in self.caches.values()
        )

    def prepare(self, ids, past=0, all_logits=False):
        assert ids.dtype == torch.int64 and ids.shape[0] == 1
        n = ids.shape[1]
        assert 0 <= past and past + n <= self.capacity
        positions = (
            torch.arange(n, device="cuda", dtype=torch.int64)
            if all_logits
            else torch.tensor([n - 1], device="cuda", dtype=torch.int64)
        )
        logits = torch.empty(
            (1, len(positions), 128256), device="cuda", dtype=torch.float16
        )
        inputs = {
            **self.caches,
            "input_ids": ids,
            "position_ids": torch.arange(
                past, past + n, device="cuda", dtype=torch.int64
            )[None],
            "seqlens_k": torch.tensor([past + n - 1], device="cuda", dtype=torch.int32),
            "capacity": torch.tensor(self.capacity, device="cuda", dtype=torch.int32),
            "logits_positions": positions,
        }
        outputs = {
            "logits": logits,
            **{
                name.replace("past_", "present_", 1): value
                for name, value in self.caches.items()
            },
        }
        io = binding(self.sess, inputs, outputs)
        return dict(io=io, logits=logits, inputs=inputs, outputs=outputs)

    def execute(self, prepared):
        run(self.sess, prepared["io"])
        return prepared["logits"]

    @torch.inference_mode()
    def forward(self, ids, past=0, all_logits=False):
        return self.execute(self.prepare(ids, past, all_logits))
