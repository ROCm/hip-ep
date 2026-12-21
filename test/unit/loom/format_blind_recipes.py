#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Check that kernels, schedules and tables never name a format.

- No recipe outside the decoder layer (lib/Loom/Formats) compares the format
  argument or switches on it (index.cmp, scf.switch or scf.index_switch):
  format-dependent choices query a capability in
  Formats/Recipes/quantization/ggml/capabilities.loom, which only the decoders
  and their capability declarations may implement.
- No recipe outside the decoder layer calls, declares or defines a function
  named after a format (q4_0, q1, k45, iq23, iq2_xs_s, tq2, nvfp4, ...):
  kernels reach decoders through capability-named entry points.
- No schedule table entry names a format: the policies hold configurations
  and (N, K) groups only. A table's provenance may record the weights its
  timings were measured with. Every operator keeps its tables in
  lib/Loom/Ops/<Name>/Schedules; finding none there is an error, so a moved
  folder cannot leave this check with nothing to read.
- No recipe outside the decoder layer queries a decoder's block state or
  codebook structure directly (the capabilities N17 retired): cores and
  schedules use the block-scope entries hip_block_open, hip_block_advance,
  hip_block_packets, hip_block_decode and hip_block_cache_kind, and the
  workgroup-scope entries hip_decoder_traversal, hip_decoder_workgroup_table,
  hip_grouped_scale_group, hip_grouped_scale_octet,
  hip_staged_codebook_group_header and hip_staged_codebook_group_values8.
Usage: format_blind_recipes.py SOURCE_DIR
"""

import json
from pathlib import Path
import re
import sys

FORMAT_TEST = re.compile(
    r"(?:index\.cmp \w+, [^,\n]*%format\b|index\.cmp \w+, %format\b|"
    r"scf\.(?:index_)?switch %format\b)"
)
# A symbol whose name contains a format or format family between underscores.
FORMAT_SYMBOL = re.compile(
    r"@\w*?(?<=_)(?:q\d+(?:_[0-9k])?|k\d\d|iq\d+(?:_[a-z]+)*|tq\d|mxfp\d|nvfp\d)(?=_|\b|\()",
    re.I,
)
CHECKED = ("lib/Loom/Ops", "lib/Loom/Targets")
# Each operator's shipped schedule tables.
SCHEDULE_TABLES = "lib/Loom/Ops/*/Schedules/*.lut.json"
RETIRED = re.compile(
    r"@hip_decoder_(?:scale_min_header|split_halves|one_bit_codes|"
    r"cached_two_bit_scales|f16_rounded_weights|block_caches|"
    r"staged_codebook|short_codebook_grid|small_codebook_grid|"
    r"sign_codebook_columns|grouped_scale_codebook|grouped_scale_delta|"
    r"three_bit_codebook|three_bit_separate_signs)\b"
)


def main():
    root = Path(sys.argv[1])
    errors = []
    recipes = 0
    for top in CHECKED:
        for path in sorted((root / top).rglob("*.loom")):
            recipes += 1
            for number, line in enumerate(path.read_text().splitlines(), 1):
                code = line.split("//", 1)[0]
                where = path.relative_to(root)
                if FORMAT_TEST.search(code):
                    errors.append(f"{where}:{number}: tests the format: {line.strip()}")
                retired = RETIRED.search(code)
                if retired:
                    errors.append(
                        f"{where}:{number}: queries a retired capability: {retired.group(0)}"
                    )
                symbol = FORMAT_SYMBOL.search(code)
                if symbol:
                    errors.append(
                        f"{where}:{number}: names a format: {symbol.group(0)}"
                    )
    names = {
        m.group(1)
        for m in re.finditer(
            r'HIP_LOOM_PACKED_DECODER\("(\w+)"',
            (root / "lib/Loom/Formats/Formats.def").read_text(),
        )
    }
    tables = sorted(root.glob(SCHEDULE_TABLES))
    if not tables:
        errors.append(f"no schedule tables match {SCHEDULE_TABLES}")
    for path in tables:
        policies = json.dumps(json.loads(path.read_text())["policies"])
        for name in sorted(names):
            if re.search(rf'"{re.escape(name)}"', policies):
                errors.append(
                    f"{path.relative_to(root)}: a schedule entry names {name}"
                )
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"format-blind: {recipes} recipes, {len(tables)} tables; ok")


if __name__ == "__main__":
    main()
