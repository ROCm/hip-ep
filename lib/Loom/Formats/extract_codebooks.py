#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Build or verify the Loom decoders' codebook bytes (Recipes/data).

codebooks.bin holds GGML's lookup tables at the byte offsets
codebook-config.json gives (the recipes read them there); codebooks.json
records each table's offset, size and SHA-256, the whole file's SHA-256, and
the SHA-256 of the ggml-common.h they come from (the GGML commit NOTICE.txt
names).

  extract_codebooks.py --ggml-common PATH [--check]
      Extracts the tables from GGML's ggml-common.h and writes codebooks.bin
      and codebooks.json, or with --check fails if they differ from the
      committed files.
  extract_codebooks.py --verify
      Checks the committed codebooks.bin against codebooks.json and
      codebook-config.json; needs no GGML source (Loom.Codebooks).
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import sys

DATA = Path(__file__).resolve().parent / "Recipes" / "data"
SIZES = {"uint8_t": 1, "int8_t": 1, "uint16_t": 2, "uint32_t": 4, "uint64_t": 8}
FORMATS = {"uint8_t": "B", "int8_t": "b", "uint16_t": "H", "uint32_t": "I"}
FORMATS["uint64_t"] = "Q"
# Tables copied from ggml-common.h, in file order.
COPIED = [
    "ksigns_iq2xs",
    "iq2xxs_grid",
    "iq2xs_grid",
    "iq2s_grid",
    "iq3xxs_grid",
    "iq3s_grid",
    "kvalues_iq4nl",
    "kvalues_fp4",
    "iq1s_grid",
]
PACKED_IQ1S = "eight signed two-bit components, least significant first"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def parse_tables(header):
    """{name: (C element type, [values])} for every GGML_TABLE in |header|."""
    defines = dict(re.findall(r"^#define\s+(\w+)\s+(\d+)\s*$", header, re.M))
    tables = {}
    pattern = re.compile(
        r"^GGML_TABLE_BEGIN\((\w+),\s*(\w+),\s*(\w+)\)\n(.*?)^GGML_TABLE_END\(\)",
        re.M | re.S,
    )
    for ctype, name, size, body in pattern.findall(header):
        count = int(defines.get(size, size))
        body = re.sub(r"//[^\n]*", "", body)
        values = [int(v, 0) for v in re.findall(r"-?(?:0x[0-9a-fA-F]+|\d+)", body)]
        if len(values) != count:
            raise SystemExit(f"{name}: {len(values)} values, expected {count}")
        tables[name] = (ctype, values)
    return tables


def pack_iq1s(grid):
    """iq1s_grid's int8 components (-1, 0, 1) as 2-bit fields of a uint16."""
    packed = []
    for entry in grid:
        word = 0
        for lane in range(8):
            component = struct.unpack("b", bytes([(entry >> (8 * lane)) & 0xFF]))[0]
            if component not in (-1, 0, 1):
                raise SystemExit("iq1s_grid component outside -1..1")
            word |= (component & 0x3) << (2 * lane)
        packed.append(word)
    return packed


def build(header_path):
    header = header_path.read_text()
    tables = parse_tables(header)
    offsets = json.loads((DATA / "codebook-config.json").read_text())
    offsets = {key.removeprefix("gguf.table."): value for key, value in offsets.items()}
    layout = {}
    for name in COPIED:
        ctype, values = tables[name]
        layout[name] = (ctype, values, {})
    layout["iq1s_grid_packed"] = (
        "uint16_t",
        pack_iq1s(tables["iq1s_grid"][1]),
        {"derived_from": "iq1s_grid", "encoding": PACKED_IQ1S},
    )
    # All three signed grid components have a zero low byte in binary16.
    high_bytes = []
    for word in tables["iq1s_grid"][1]:
        for component in struct.unpack("<8b", struct.pack("<Q", word)):
            high_bytes.append(struct.pack("<e", component)[1])
    layout["iq1s_grid_half_high"] = (
        "uint8_t",
        high_bytes,
        {
            "derived_from": "iq1s_grid",
            "encoding": "binary16 high byte per signed component",
        },
    )
    # Preserve the sign of a zero product for each signed scale and code.
    # Each register lookup reads one byte of eight consecutive binary16 values.
    coefficients = []
    for group_scale in range(-32, 32):
        values = [
            struct.pack("<e", float(group_scale) * float(q)) for q in range(-4, 4)
        ]
        for byte in (0, 1):
            coefficients.extend(value[byte] for value in values)
    layout["q3k_half_coefficients"] = (
        "uint8_t",
        coefficients,
        {
            "encoding": "binary16 byte planes of six-bit group scale times signed three-bit code"
        },
    )
    end = max(offsets[n] + SIZES[t] * len(v) for n, (t, v, _) in layout.items())
    blob = bytearray(end)
    record = {}
    for name, (ctype, values, extra) in layout.items():
        data = struct.pack("<%d%s" % (len(values), FORMATS[ctype]), *values)
        offset = offsets[name]
        blob[offset : offset + len(data)] = data
        record[name] = {
            "offset": offset,
            "bytes": len(data),
            "entries": len(values),
            "element_bytes": SIZES[ctype],
            "sha256": sha256(data),
            **extra,
        }
    manifest = {
        "schema_version": 1,
        "byte_order": "little",
        "bytes": len(blob),
        "source": "ggml/src/ggml-common.h",
        "source_sha256": sha256(header.encode()),
        "sha256": sha256(bytes(blob)),
        "tables": record,
    }
    return bytes(blob), manifest


def verify():
    blob = (DATA / "codebooks.bin").read_bytes()
    manifest = json.loads((DATA / "codebooks.json").read_text())
    offsets = json.loads((DATA / "codebook-config.json").read_text())
    errors = []
    if len(blob) != manifest["bytes"] or sha256(blob) != manifest["sha256"]:
        errors.append("codebooks.bin does not match its recorded size and hash")
    for name, table in manifest["tables"].items():
        data = blob[table["offset"] : table["offset"] + table["bytes"]]
        if sha256(data) != table["sha256"]:
            errors.append(f"{name}: bytes differ from the recorded hash")
        if table["bytes"] != table["entries"] * table["element_bytes"]:
            errors.append(f"{name}: size is not entries x element bytes")
        if offsets.get(f"gguf.table.{name}") != table["offset"]:
            errors.append(f"{name}: offset differs from codebook-config.json")
    if set(offsets) != {f"gguf.table.{n}" for n in manifest["tables"]}:
        errors.append("codebook-config.json and codebooks.json list other tables")
    return errors


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--ggml-common", type=Path, help="GGML's ggml-common.h")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        errors = verify()
        for error in errors:
            print(error)
        if errors:
            return 1
        print("codebooks: ok")
        return 0
    if not args.ggml_common:
        parser.error("--ggml-common is required unless --verify")
    blob, manifest = build(args.ggml_common)
    text = json.dumps(manifest, indent=2) + "\n"
    if args.check:
        same = (DATA / "codebooks.bin").read_bytes() == blob and (
            json.loads((DATA / "codebooks.json").read_text()) == manifest
        )
        print("codebooks: up to date" if same else "codebooks: differ")
        return 0 if same else 1
    (DATA / "codebooks.bin").write_bytes(blob)
    (DATA / "codebooks.json").write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
