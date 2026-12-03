#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""The exact shared Llama timing IDs, bundled independently of source projects."""

import gzip
import hashlib
import json
from common import ROOT

TIMING_SHA256 = "fe24a0f978916b2fc5f1a8dde0729b7248add6d76a7a9403a91222e6eccefdc9"


def load_timing_fixture():
    path = ROOT / "docs/reproducibility/llama-eight-hip-ep/raw/timing-input-ids.json.gz"
    if path.exists():
        raw = gzip.decompress(path.read_bytes())
    else:
        path = ROOT.parent / "sparse-attn/data/llama31-aiter-v1/timing.json"
        raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == TIMING_SHA256, (
        "Frozen timing fixture changed"
    )
    tokens = json.loads(raw)
    assert isinstance(tokens, list) and len(tokens) >= 65600
    assert all(isinstance(t, int) and 0 <= t < 128256 for t in tokens)
    return path, raw, tokens
