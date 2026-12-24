#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Compile packed matmuls with Loom for the current GPU and check them there.

For each case the packed compiler (test-loom-packed-compiler, run from a
relocated copy of the package) compiles the image for the device's processor
and physical CU count, and writes its host grid function as LLVM dialect.
mlir-translate and clang build that function into a shared library. The
device runner launches the image through the core launcher at each M and
compares every output with a float64 reference: its own decoders for Q4_0,
Q8_0 and Q4_K; with --gguf-reference, llama.cpp's gguf-py for the
encodings it dequantizes (gguf_reference.py); and with --ggml-reference LIB,
GGML's own CPU quantizers and dequantizers for Q8_1, Q8_K, Q1_0, Q2_0,
TQ1_0, TQ2_0 and NVFP4 (ggml_reference.py). Every encoding in
lib/Loom/Formats/Formats.def must be covered by one of the two oracles when
both are given. Without numpy and gguf, --gguf-reference skips the test
(exit code 77), and so does a machine without a HIP device or with one the
package does not compile for; a failure on a supported GPU stays a failure. With --golden, every encoding runs only against the GGML
decodes committed under data/golden-decode (golden_reference.py), which
need neither gguf-py nor GGML.

--stage prepare and --stage run split the work for machines where the GPU
and the build tools are in different environments; prepare then needs
--device "<processor> <compute units>" and writes the cases to --work.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

from grid_library import GRID_LIBRARY, grid_library_command

# On Windows the work directory and the compiler's temporary files get a name
# the ANSI code page cannot represent, so every stage (compiler, tools, clang,
# test host and grid library) also runs on UTF-8 paths.
WORK_PREFIX = "hip loom device \u4e2d\u00e9 " if os.name == "nt" else "hip loom device "

SKIP = 77
DECODERS = Path(__file__).resolve().parents[3] / "lib/Loom/Formats/Formats.def"

# N=65 and N=129 exercise column tails. At K=256 the M values cross the
# row/matrix launch boundaries; K=2048 runs the kernels' multi-block K loops,
# block pairing and matrix K stages.
SHORT_K = (65, 256, [1, 7, 8, 15, 16, 17, 127, 128, 129, 256])
LONG_K = (129, 2048, [1, 16, 129])
# The runner's own decoders.
BUILTIN = ["q4_0", "q8_0", "q4_K"]
BUILTIN_CASES = [
    ("q4_0", "f32", SHORT_K),
    ("q4_0", "f16", SHORT_K),
    ("q8_0", "f32", SHORT_K),
    ("q4_K", "f32", SHORT_K),
    ("q4_K", "f16", SHORT_K),
] + [(e, s, LONG_K) for e in BUILTIN for s in ("f32", "f16")]
# Every qualified encoding against gguf-py or GGML.
GGUF_SHAPES = [
    ("f32", (65, 256, [1, 7, 16, 17, 129])),
    ("f32", LONG_K),
    ("f16", LONG_K),
]
# The GGML oracle's encodings also cross the row/matrix boundary at 15/16 in
# both output storages.
GGML_SHAPES = [
    ("f32", (65, 256, [1, 7, 15, 16, 17, 129])),
    ("f16", (65, 256, [1, 7, 15, 16, 17, 129])),
    ("f32", LONG_K),
    ("f16", LONG_K),
]


# --production: projection-sized cases whose row counts sit on both sides of
# the schedule switches (rows, row tiles, WMMA from 8 or 16 rows, wide and
# 128x64 tiles from 512 rows), so every reachable kernel family runs at the
# shapes models use: FFN up and down, QKV, attention in, the gate (N < 1536),
# an N tail and long K. Q4_0, Q8_0 and Q4_K use the runner's decoders; the
# others gguf-py's (--gguf-reference), which reaches the paired-column,
# staged-codebook and block-pair kernels.
PRODUCTION_CASES = [
    ("q4_K", "f32", (17408, 5120, [1, 2, 7, 8, 15, 16, 48, 511, 512]), "builtin"),
    ("q4_K", "f16", (17408, 5120, [1, 15, 16, 128, 512]), "builtin"),
    ("q4_0", "f32", (5120, 17408, [1, 8, 16, 512]), "builtin"),
    ("q8_0", "f32", (6144, 5120, [1, 4, 16, 64]), "builtin"),
    ("q4_0", "f16", (5121, 4096, [1, 16, 129]), "builtin"),
    # The wide tiles: F32 from 512 rows, FP16 on gfx1151's FFN-up projection.
    ("q4_K", "f32", (6144, 4096, [512]), "builtin"),
    ("q4_0", "f16", (17408, 5120, [128, 512]), "builtin"),
    ("iq2_xxs", "f32", (17408, 5120, [1, 3, 8, 16, 64]), "gguf"),
    ("iq3_xxs", "f32", (10240, 5120, [1, 4, 16]), "gguf"),
    ("iq3_s", "f32", (10240, 5120, [1, 4, 16, 512]), "gguf"),
    ("q2_K", "f32", (6144, 5120, [1, 3, 7, 16]), "gguf"),
    ("q6_K", "f32", (1024, 5120, [1, 8, 15, 16]), "gguf"),
    # gfx1151's short-square tile at 8-16 rows of a narrow F32 projection:
    # through the table's square32 entries at M = 8 and 12, the built-in
    # schedule at M = 16.
    ("q4_0", "f32", (2560, 2560, [8, 12, 16]), "builtin"),
    ("q4_K", "f32", (2816, 8192, [8, 12, 16]), "builtin"),
]


def decoders():
    """{name: (GGUF type id, block bytes, block elements)}."""
    pattern = r'HIP_LOOM_PACKED_DECODER\("(\w+)", (\d+), (\d+), (\d+), \w+\)'
    return {
        name: (int(t), int(b), int(e))
        for name, t, b, e in re.findall(pattern, DECODERS.read_text())
    }


# Committed GGML decodes (golden_reference.py): each encoding's 16 x 512
# weight across the row/matrix boundary in both output storages.
GOLDEN_ROWS = [1, 7, 15, 16, 17]


def cases(gguf, ggml, golden=None, production=False):
    table = decoders()
    result = []
    if production:
        if gguf is None:
            raise SystemExit("--production needs --gguf-reference")
        result = [
            (encoding, storage, n, k, rows, oracle)
            for encoding, storage, (n, k, rows), oracle in PRODUCTION_CASES
        ]
        gguf = ggml = None
    elif golden is not None:
        for encoding in table:
            if not golden.serves(encoding):
                raise SystemExit(f"no golden decode for {encoding}")
            n, k = golden.shape(encoding)
            for storage in ("f32", "f16"):
                result.append((encoding, storage, n, k, GOLDEN_ROWS, "golden"))
        gguf = ggml = None
    else:
        for encoding, storage, (n, k, rows) in BUILTIN_CASES:
            result.append((encoding, storage, n, k, rows, "builtin"))
    for encoding in table:
        if ggml is not None and ggml.serves(encoding):
            for storage, (n, k, rows) in GGML_SHAPES:
                result.append((encoding, storage, n, k, rows, "ggml"))
        elif gguf is not None and gguf.serves(encoding):
            for storage, (n, k, rows) in GGUF_SHAPES:
                result.append((encoding, storage, n, k, rows, "gguf"))
        elif gguf is not None and ggml is not None:
            raise SystemExit(f"no reference covers {encoding}")
    if gguf is not None:
        # Check an ordinary row and a large grid with one live column in its
        # final group. Both projections span three weight blocks.
        codebook_encodings = ("iq2_xxs", "iq3_xxs", "iq3_s")
        for encoding in codebook_encodings:
            for n in (4097, 32769):
                result.append((encoding, "f32", n, 768, [1], "gguf"))
        # Leave one output column in the last workgroup. Check every small M
        # so the narrow row kernel sees both full and partial final row tiles.
        for encoding in codebook_encodings:
            result.append((encoding, "f32", 513, 768, list(range(2, 16)), "gguf"))
        # Grouped-scale and sign-column decoders take the group row tiles from
        # 256 output columns (hip.packed.f32.group_tile_min_columns): every
        # small M with a partial last column pair, and a 68-block row, past
        # the sign-column eight-row tile's limit (M = 5-8 take the row kernel
        # there) where the grouped-scale tiles may split the row.
        for encoding in ("iq1_s", "iq1_m", "iq2_xs", "iq2_s"):
            result.append((encoding, "f32", 513, 768, list(range(2, 16)), "gguf"))
            result.append((encoding, "f32", 257, 17408, [2, 4, 5, 8], "gguf"))
        # gfx1151's single-row kernel stages the grouped-scale packed grid from
        # 256 output columns (hip.packed.f32.row_grouped_scale_grid): rows on
        # both sides of that boundary, whose launches check() asserts.
        for encoding, n in sorted(STAGED_GRID_CASES):
            result.append((encoding, "f32", n, STAGED_GRID_K, [1, 3], "gguf"))
        # gfx1151 pairs a single grouped-scale or sign-column row's output
        # columns (hip.packed.f32.grouped_scale_pair and sign_column_pair):
        # rows on both sides of the 40-CU boundary, whose M = 1 launches
        # check() asserts.
        for encoding, n, k in sorted(PAIR_CASES):
            result.append((encoding, "f32", n, k, [1, 3], "gguf"))
    return [
        {
            "encoding": e,
            "type": table[e][0],
            "block_bytes": table[e][1],
            "block_elements": table[e][2],
            "storage": s,
            "n": n,
            "k": k,
            "rows": rows,
            "oracle": oracle,
            "directory": f"{oracle}-{e}-{s}-{n}x{k}",
        }
        for e, s, n, k, rows, oracle in result
    ]


def run(command):
    result = subprocess.run([str(c) for c in command], capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"{command[0]} failed:\n{result.stdout}{result.stderr}")
    return result.stdout


def load_references(args):
    """The optional oracles; a missing one skips the test (exit 77)."""
    references = {"gguf": None, "ggml": None, "golden": None}
    try:
        if args.golden:
            from golden_reference import GoldenReference

            references["golden"] = GoldenReference()
        if args.gguf_reference:
            from gguf_reference import Reference

            references["gguf"] = Reference(args.gguf_py)
        if args.ggml_reference:
            from ggml_reference import GgmlReference

            references["ggml"] = GgmlReference(args.ggml_reference)
    except ImportError as error:
        print(f"skipped: reference unavailable ({error})")
        raise SystemExit(SKIP)
    return references


def query_device(args, check_package=True):
    """'<processor> <compute units>' of the GPU; skips the test (exit 77)
    without one, or (|check_package|) when the package does not compile for
    it."""
    result = subprocess.run(
        [str(args.runner), "device"], capture_output=True, text=True
    )
    if result.returncode == SKIP:
        print(result.stderr.strip() or "skipped: no HIP device")
        raise SystemExit(SKIP)
    if result.returncode:
        raise SystemExit(f"{args.runner} device failed:\n{result.stderr}")
    processor, units = result.stdout.split()
    if not check_package:
        return processor, units
    supported = subprocess.run(
        [str(args.driver), "check-processor", processor],
        capture_output=True,
        text=True,
    )
    if supported.returncode == SKIP:
        print(f"skipped: {supported.stderr.strip()}")
        raise SystemExit(SKIP)
    if supported.returncode:
        # A crash or a missing driver is a failure, not an unsupported GPU.
        raise SystemExit(
            f"{args.driver} check-processor failed ({supported.returncode}):\n"
            f"{supported.stderr}"
        )
    return processor, units


def prepare(args, work, references, processor, units):
    prefix = work / "prefix"
    (prefix / "bin").mkdir(parents=True)
    driver = shutil.copy2(args.driver, prefix / "bin" / args.driver.name)
    shutil.copytree(args.package, prefix / "share/hip-ep/loom")
    selected = cases(
        references["gguf"],
        references["ggml"],
        references["golden"],
        production=args.production,
    )
    for number, case in enumerate(selected):
        directory = work / case["directory"]
        directory.mkdir()
        reference = references.get(case["oracle"])
        if reference is not None:
            elements, block_bytes = reference.layout(case["encoding"])
            assert (elements, block_bytes) == (
                case["block_elements"],
                case["block_bytes"],
            ), case
            reference.write(
                case["encoding"], case["n"], case["k"], case["rows"], directory, number
            )
        run(
            [
                driver,
                processor,
                case["storage"],
                case["type"],
                case["n"],
                case["k"],
                case["block_elements"],
                case["block_bytes"],
                units,
                directory,
            ]
        )
        run(
            [args.translate, "--mlir-to-llvmir", directory / "grid.mlir"]
            + ["-o", directory / "grid.ll"]
        )
        run(grid_library_command(args.clang, directory))
    (work / "cases.json").write_text(json.dumps(selected, indent=1))


# The single-row F32 kernel stages a grouped-scale decoder's 4 KB packed grid
# in workgroup memory on gfx1151 from 256 output columns
# (hip.packed.f32.row_grouped_scale_grid in gfx1151.rules.loom). These cases sit
# on both sides of that boundary, and check() asserts that each launches
# packed_matmul_rows_f32_f16 with the grid staged exactly from 256 columns on
# gfx1151, and never elsewhere.
STAGED_GRID_CASES = {("iq1_s", 255), ("iq1_s", 256), ("iq1_m", 255), ("iq1_m", 256)}
STAGED_GRID_K = 768
STAGED_GRID_COLUMNS = 256
STAGED_GRID_BYTES = 4096

# gfx1151 computes two output columns per wave for a single row (rows_f32_iq_pair)
# when the paired grid, one workgroup per eight columns, gives at least 12
# workgroups per CU and K is long enough: at least 2048 for IQ1_S and IQ1_M
# (hip.packed.f32.grouped_scale_pair) and 4096 for IQ2_XS and IQ2_S
# (hip.packed.f32.sign_column_pair, both in gfx1151.rules.loom). On 40 CUs the
# boundary falls between N = 3832 and 3840, and check() asserts which kernel
# each (encoding, N, K) case launches at M = 1.
PAIR_CASES = {
    ("iq1_s", 3832, 2048),
    ("iq1_s", 3840, 2048),
    ("iq1_m", 3832, 2048),
    ("iq1_m", 3840, 2048),
    ("iq2_xs", 3832, 4096),
    ("iq2_xs", 3840, 4096),
    ("iq2_s", 3832, 4096),
    ("iq2_s", 3840, 4096),
}
PAIR_COLUMNS_PER_GROUP = 8
PAIR_GROUPS_PER_CU = 12
PAIR_KERNEL = "packed_matmul_rows_f32_iq_pair"
ROW_KERNEL = "packed_matmul_rows_f32_f16"


def fnv1a(data):
    """The FNV-1a hash the runner's predict mode reports as code_hash."""
    value = 1469598103934665603
    for byte in data:
        value = ((value ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def launched_workgroup_bytes(runner, image, grid, rows):
    """{rows: (entry, workgroup memory bytes)} of each launch: predict's code
    hash selects the code object in the image, and the kernel descriptor
    (<entry>.kd) holds group_segment_fixed_size in its first four bytes."""
    data = Path(image).read_bytes()
    objects = {}
    position = 0
    while (position := data.find(b"\x7fELF", position)) >= 0:
        (section_offset,) = struct.unpack_from("<Q", data, position + 0x28)
        entry_size, entries = struct.unpack_from("<HH", data, position + 0x3A)
        end = position + section_offset + entry_size * entries
        objects[fnv1a(data[position:end])] = data[position:end]
        position = end
    launches = {}
    for line in run([runner, "predict", image, grid, *rows]).splitlines():
        if not line.startswith("{"):
            continue
        launch = json.loads(line)
        elf = objects[launch["code_hash"]]
        (section_offset,) = struct.unpack_from("<Q", elf, 0x28)
        entry_size, entries = struct.unpack_from("<HH", elf, 0x3A)
        sections = [
            struct.unpack_from("<IIQQQQII", elf, section_offset + i * entry_size)
            for i in range(entries)
        ]
        symbols = next(s for s in sections if s[1] == 2)
        names = sections[symbols[6]]
        size = None
        for at in range(symbols[4], symbols[4] + symbols[5], 24):
            name_offset, _, _, index, value, _ = struct.unpack_from("<IBBHQQ", elf, at)
            name = elf[
                names[4] + name_offset : elf.index(b"\0", names[4] + name_offset)
            ].decode()
            if name == launch["entry"] + ".kd":
                section = sections[index]
                (size,) = struct.unpack_from("<I", elf, section[4] + value - section[3])
        launches[launch["m"]] = (launch["entry"], size)
    return launches


# --production: the kernels the cases reach with the shipped schedules on
# each device ("<processor> <compute units>"), from the runner's grid mode.
# The test fails when a schedule change stops reaching one or reaches another,
# so update the list with that change. Other devices only print what they
# reached.
PRODUCTION_KERNELS = {
    "gfx1151 40": [
        "packed_matmul_rows2_f32_f16",
        "packed_matmul_rows4_f32_f16",
        "packed_matmul_rows8_f32_f16",
        "packed_matmul_rows_f16",
        "packed_matmul_rows_f32_block_pair",
        "packed_matmul_rows_f32_codebook_batch",
        "packed_matmul_rows_f32_f16",
        "packed_matmul_rows_f32_iq_pair",
        "packed_matmul_wmma_f16",
        "packed_matmul_wmma_f16_128x256",
        "packed_matmul_wmma_f16_large",
        "packed_matmul_wmma_f16_wide_m256",
        "packed_matmul_wmma_rows_f32",
        "packed_matmul_wmma_rows_f32_128x64",
        "packed_matmul_wmma_rows_f32_large",
        "packed_matmul_wmma_rows_f32_short",
        "packed_matmul_wmma_rows_f32_wide",
    ],
    "gfx1201 64": [
        "packed_matmul_rows2_f32_f16",
        "packed_matmul_rows4_f32_f16",
        "packed_matmul_rows8_f32_f16",
        "packed_matmul_rows_f16",
        "packed_matmul_rows_f16_pair",
        "packed_matmul_rows_f32_codebook_batch",
        "packed_matmul_rows_f32_f16",
        "packed_matmul_wmma_f16",
        "packed_matmul_wmma_f16_large",
        "packed_matmul_wmma_rows_f32",
        "packed_matmul_wmma_rows_f32_large",
        "packed_matmul_wmma_rows_f32_wide",
    ],
}


def check(args, work, device):
    reached = set()
    for case in json.loads((work / "cases.json").read_text()):
        directory = work / case["directory"]
        image, grid = directory / "image.bin", directory / GRID_LIBRARY
        shape = [case["n"], case["k"]]
        if case["oracle"] == "builtin":
            mode = ["run", image, grid, case["encoding"], case["storage"], *shape]
        else:
            mode = ["run-files", image, grid, case["storage"], *shape, directory]
        print(run([args.runner, *mode, *case["rows"]]), end="")
        threshold_case = (case["encoding"], case["n"]) in STAGED_GRID_CASES
        if threshold_case and case["k"] == STAGED_GRID_K:
            processor = device.split()[0]
            staged = processor == "gfx1151" and case["n"] >= STAGED_GRID_COLUMNS
            launches = launched_workgroup_bytes(args.runner, image, grid, case["rows"])
            label = f"{case['encoding']} {case['n']}x{case['k']}"
            for m, (entry, workgroup_bytes) in sorted(launches.items()):
                wrong_entry = entry != "packed_matmul_rows_f32_f16"
                if wrong_entry or (workgroup_bytes >= STAGED_GRID_BYTES) != staged:
                    expected = "with" if staged else "without"
                    raise SystemExit(
                        f"{label} M={m} launched {entry} with {workgroup_bytes} "
                        "bytes of workgroup memory; expected "
                        f"packed_matmul_rows_f32_f16 {expected} the "
                        f"{STAGED_GRID_BYTES}-byte staged grid"
                    )
            sizes = sorted({size for _, size in launches.values()})
            print(f"{label} staged grid: {staged} (workgroup bytes {sizes})")
        if (case["encoding"], case["n"], case["k"]) in PAIR_CASES:
            processor, units = device.split()
            groups = -(-case["n"] // PAIR_COLUMNS_PER_GROUP)
            enough_groups = groups >= PAIR_GROUPS_PER_CU * int(units)
            paired = processor == "gfx1151" and enough_groups
            launches = launched_workgroup_bytes(args.runner, image, grid, case["rows"])
            entry, _ = launches[1]
            expected = PAIR_KERNEL if paired else ROW_KERNEL
            label = f"{case['encoding']} {case['n']}x{case['k']}"
            if entry != expected:
                raise SystemExit(f"{label} M=1 launched {entry}; expected {expected}")
            print(f"{label} paired at M = 1: {paired}")
        if args.production:
            # Which kernel each row count launched (the runner's grid mode).
            lines = run([args.runner, "grid", image, grid, *case["rows"]]).split("\n")
            entries = {}
            for line in filter(None, lines):
                fields = line.split()
                entries[fields[0]] = fields[4] if len(fields) == 5 else fields[1]
            reached.update(entries.values())
            label = f"{case['encoding']} {case['storage']} {case['n']}x{case['k']}"
            print(label, "kernels:", json.dumps(entries))
    if args.production:
        print("production kernels reached:", ", ".join(sorted(reached)))
        expected = PRODUCTION_KERNELS.get(device)
        if expected is None:
            print(f"no expected production kernels for {device}")
        elif reached != set(expected):
            missing = ", ".join(sorted(set(expected) - reached)) or "none"
            unlisted = ", ".join(sorted(reached - set(expected))) or "none"
            raise SystemExit(
                f"production kernels on {device} differ from PRODUCTION_KERNELS: "
                f"not reached {missing}; not listed {unlisted}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--translate", type=Path, required=True)
    parser.add_argument("--clang", type=Path, required=True)
    parser.add_argument("--gguf-reference", action="store_true")
    parser.add_argument(
        "--production",
        action="store_true",
        help="projection-sized cases across the schedule switches (needs "
        "--gguf-reference); fails when the kernels reached differ from "
        "PRODUCTION_KERNELS",
    )
    parser.add_argument(
        "--golden",
        action="store_true",
        help="only every encoding against the committed GGML decodes",
    )
    parser.add_argument(
        "--gguf-py", type=Path, help="gguf-py directory, if not installed"
    )
    parser.add_argument(
        "--ggml-reference",
        type=Path,
        help="validation library linked to GGML's quantizers (ggml_reference.py)",
    )
    parser.add_argument("--stage", choices=("all", "prepare", "run"), default="all")
    parser.add_argument("--work", type=Path, help="kept between stages")
    parser.add_argument("--device", help='"<processor> <compute units>"')
    args = parser.parse_args()
    if args.stage != "all" and not args.work:
        parser.error("--stage prepare/run needs --work")
    with tempfile.TemporaryDirectory(prefix=WORK_PREFIX) as scratch:
        work = (args.work or Path(scratch)).resolve()
        if os.name == "nt" and not args.work:
            temporary = work / "temp"
            temporary.mkdir()
            os.environ["TMP"] = os.environ["TEMP"] = str(temporary)
        if args.stage in ("all", "prepare"):
            # Optional dependencies first, then the GPU: either missing skips.
            references = load_references(args)
            if args.device:
                processor, units = args.device.split()
            else:
                processor, units = query_device(args)
            work.mkdir(parents=True, exist_ok=args.stage == "all")
            prepare(args, work, references, processor, units)
        if args.stage == "run":
            # The GPU machine may lack the compiler; only a GPU is needed.
            processor, units = query_device(args, check_package=False)
        if args.stage in ("all", "run"):
            check(args, work, f"{processor} {units}")
    print("loom device numerics: ok")


if __name__ == "__main__":
    main()
