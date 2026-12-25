#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Check the Loom format registry against the HIP dialect and the recipes.

- Every block encoding hip.matmul_packed defines (BlockEncodings.h) is in
  lib/Loom/Formats/Formats.def with the same block bytes and elements, or is
  listed in NOT_ADMITTED with a reason; the registry names nothing else.
- Every registry row's GGUF type id, block bytes and block elements are
  GGML's (GGML below), so a decoder cannot be keyed to another type's id.
- The recipes' paired-row decoder list (@hip_has_paired_row_decoder in
  quantization/ggml/capabilities.loom) names exactly the registry's paired
  encodings.
Usage: format_registry.py SOURCE_DIR
"""

from pathlib import Path
import re
import sys

# Encodings hip.matmul_packed accepts that Loom deliberately does not decode.
NOT_ADMITTED = {}

# GGML's enum ggml_type values and type traits (block bytes, block elements)
# at the GGML commit lib/Loom/Formats/Recipes/data/NOTICE.txt names, as
# ggml_type_size and ggml_blck_size report them.
GGML = {
    "q4_0": (2, 18, 32),
    "q4_1": (3, 20, 32),
    "q5_0": (6, 22, 32),
    "q5_1": (7, 24, 32),
    "q8_0": (8, 34, 32),
    "q8_1": (9, 36, 32),
    "q2_K": (10, 84, 256),
    "q3_K": (11, 110, 256),
    "q4_K": (12, 144, 256),
    "q5_K": (13, 176, 256),
    "q6_K": (14, 210, 256),
    "q8_K": (15, 292, 256),
    "iq2_xxs": (16, 66, 256),
    "iq2_xs": (17, 74, 256),
    "iq3_xxs": (18, 98, 256),
    "iq1_s": (19, 50, 256),
    "iq4_nl": (20, 18, 32),
    "iq3_s": (21, 110, 256),
    "iq2_s": (22, 82, 256),
    "iq4_xs": (23, 136, 256),
    "iq1_m": (29, 56, 256),
    "tq1_0": (34, 54, 256),
    "tq2_0": (35, 66, 256),
    "mxfp4": (39, 17, 32),
    "nvfp4": (40, 36, 64),
    "q1_0": (41, 18, 128),
    "q2_0": (42, 18, 64),
}


def main():
    root = Path(sys.argv[1])
    core = (root / "include/hip/Dialect/Hip/IR/BlockEncodings.h").read_text()
    encodings = {
        name: (int(b), int(e))
        for name, b, e in re.findall(
            r'\.Case\("(\w+)", BlockEncoding\{(\d+), (\d+)\}\)', core
        )
    }
    registry = (root / "lib/Loom/Formats/Formats.def").read_text()
    rows = re.findall(
        r'^HIP_LOOM_PACKED_DECODER\("(\w+)", (\d+), (\d+), (\d+), (true|false)\)',
        registry,
        re.M,
    )
    admitted = {name: (int(b), int(e)) for name, _, b, e, _ in rows}
    paired = {int(t) for _, t, _, _, p in rows if p == "true"}
    errors = []
    for name, type_id, block_bytes, elements, _ in rows:
        row = (int(type_id), int(block_bytes), int(elements))
        if GGML.get(name) != row:
            errors.append(
                f"{name}: (type id, bytes, elements) {row} != GGML {GGML.get(name)}"
            )
    for name, layout in sorted(encodings.items()):
        if name in NOT_ADMITTED:
            continue
        if name not in admitted:
            errors.append(f"{name}: in BlockEncodings.h, not in Formats.def")
        elif admitted[name] != layout:
            errors.append(f"{name}: layout {admitted[name]} != core {layout}")
    for name in sorted(set(admitted) - set(encodings)):
        errors.append(f"{name}: in Formats.def, not a hip.matmul_packed encoding")
    capabilities = (
        root / "lib/Loom/Formats/Recipes/quantization/ggml" / "capabilities.loom"
    ).read_text()
    body = re.search(
        r"@hip_has_paired_row_decoder\(.*?\{(.*?)\n\}", capabilities, re.S
    ).group(1)
    listed = {int(v) for v in re.findall(r"index\.constant (\d+) : index", body)}
    if listed != paired:
        errors.append(
            f"paired-row decoders {sorted(listed)} != registry {sorted(paired)}"
        )
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"format registry: {len(admitted)} admitted, {len(paired)} paired; ok")


if __name__ == "__main__":
    main()
