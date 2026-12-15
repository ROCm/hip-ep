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
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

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


def cases(gguf, ggml, golden=None):
    table = decoders()
    result = []
    if golden is not None:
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
    selected = cases(references["gguf"], references["ggml"], references["golden"])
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
        run(
            [args.clang, "-shared", "-fPIC", "-O2", directory / "grid.ll"]
            + ["-o", directory / "grid.so"]
        )
    (work / "cases.json").write_text(json.dumps(selected, indent=1))


def check(args, work):
    for case in json.loads((work / "cases.json").read_text()):
        directory = work / case["directory"]
        image, grid = directory / "image.bin", directory / "grid.so"
        shape = [case["n"], case["k"]]
        if case["oracle"] == "builtin":
            mode = ["run", image, grid, case["encoding"], case["storage"], *shape]
        else:
            mode = ["run-files", image, grid, case["storage"], *shape, directory]
        print(run([args.runner, *mode, *case["rows"]]), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--translate", type=Path, required=True)
    parser.add_argument("--clang", type=Path, required=True)
    parser.add_argument("--gguf-reference", action="store_true")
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
    with tempfile.TemporaryDirectory(prefix="hip loom device ") as scratch:
        work = (args.work or Path(scratch)).resolve()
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
            query_device(args, check_package=False)
        if args.stage in ("all", "run"):
            check(args, work)
    print("loom device numerics: ok")


if __name__ == "__main__":
    main()
