#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""The encodings the Loom recipes decode (lib/Loom/Formats/Formats.def)."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re

# This file is lib/Loom/Ops/MatmulPacked/Schedules/generator/schedule_encodings.py.
_LOOM = Path(__file__).resolve().parents[4]
_DECODERS = _LOOM / "Formats" / "Formats.def"


@dataclass(frozen=True)
class PackedEncoding:
    name: str
    block_elements: int
    ggml_type: int
    paired_f16: bool


@lru_cache(maxsize=1)
def packed_encodings():
    result = {}
    types = set()
    for lineno, line in enumerate(_DECODERS.read_text().splitlines(), 1):
        line = line.partition("//")[0].strip()
        if not line:
            continue
        where = f"{_DECODERS}:{lineno}"
        entry = re.fullmatch(
            r'HIP_LOOM_PACKED_DECODER\("(\w+)", (\d+), (\d+), (\d+), (true|false)\)',
            line,
        )
        if not entry:
            raise ValueError(f"{where}: invalid packed decoder declaration")
        name, type_id, block_bytes, elements, paired = entry.groups()
        if (
            name in result
            or int(type_id) in types
            or int(block_bytes) <= 0
            or int(elements) <= 1
        ):
            raise ValueError(f"{where}: duplicate or invalid decoder {name}")
        types.add(int(type_id))
        result[name] = PackedEncoding(
            name, int(elements), int(type_id), paired == "true"
        )
    return result
