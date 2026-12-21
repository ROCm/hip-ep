#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""The time stage's records, WORK/runs/<encoding>/results.jsonl: one timed
point per line (timing.py). The selection and sources stages read them only
through load(), which refuses a file holding records of another measurement
protocol (config.MEASUREMENT_PROTOCOL), so no selection mixes warm-ups and no
source file claims the current protocol for points timed under another."""

import json
from pathlib import Path

from config import MEASUREMENT_PROTOCOL


def load(path):
    """Every record in |path|. Exits when the file is missing or when any
    record was timed under another measurement protocol (or before records
    carried one), naming how many and one of them."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"no sweep records: {path}")
    records = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    other = [r for r in records if r.get("protocol") != MEASUREMENT_PROTOCOL]
    if other:
        example = other[0]
        point = " ".join(
            f"{field} {example.get(field)}"
            for field in ("format", "storage", "build", "n", "k", "m", "repeat")
        )
        raise SystemExit(
            f"{path}: {len(other)} of {len(records)} records were timed under "
            f"another measurement protocol than {MEASUREMENT_PROTOCOL}, for example "
            f"{point} (protocol {example.get('protocol')}); time them again in a "
            "new work directory"
        )
    return records
