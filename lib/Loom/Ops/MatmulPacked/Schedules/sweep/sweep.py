#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Measure packed-matmul schedules and write the schedule generator's sources.

The stages run in this order; each reads the previous stages' output from the
work directory, and each is resumable:

  plan      spec -> the points and one forced schedule table per build
  inputs    weights, activations, sampled indices and float64 references
  build     a compiler per forced table and every image it measures
  predict   the CPU prediction of every launch
  time      kernel times on the GPU (repeat 0: the sweep)
  resample  points to re-measure with 25 samples (time --samples 25 --repeat 2)
  repeats   built-in points to time again (time --repeat 1)
  noise     the per-band noise thresholds from the repeats
  sources   <target>-<encoding>-f32-<tag>.jsonl.gz and the provenance, under
            Schedules/sources, for regenerate.py

Only time needs the GPU, and it needs it to itself. The other stages run on
the CPU and must not run while time does on the same machine.

Requirements: a hip-ep build configured with -DHIP_EP_ENABLE_LOOM=ON and the
Loom tests (its CMakeCache.txt supplies the mlir-translate, clang, gguf-py and
GGML reference paths), numpy, gguf-py (installed or the build's
HIP_EP_LOOM_TEST_GGUF_PY), GGML's reference library for GGML-only encodings
(the build's HIP_EP_LOOM_TEST_GGML_REFERENCE) and rocprofv3 for time. The
build stage reconfigures that build once per forced table; run
`sweep.py build --restore` afterwards.

Settings file (JSON; paths relative to the file):
  {"work": "sweep-work",     # every stage's output
   "build": "../build",      # the configured hip-ep build
   "compute_units": 40,      # the target GPU's physical CU count
   "cmake": ["cmake"],                   # optional
   "build_command": ["cmake", "--build"],  # optional
   "mlir_translate": ..., "clang": ..., "gguf_py": ...,
   "ggml_reference": ..., "rocprofv3": ..., "jobs": 8}  # optional

See Schedules/README.md, "How to retune", for a whole retune."""

import argparse
import ast
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from config import RESAMPLES, SAMPLES, SCHEDULES, Settings  # noqa: E402


def _list(text):
    return [x for x in text.split(",") if x] if text else None


def _doc(module):
    """A stage module's docstring, read without importing it: only the
    stage that runs imports its dependencies (numpy for inputs and time)."""
    return ast.get_docstring(ast.parse((HERE / f"{module}.py").read_text()))


def _stage(module):
    return importlib.import_module(module)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--settings", type=Path, required=True, help="settings file (JSON; see above)"
    )
    stages = parser.add_subparsers(dest="stage", required=True)

    p = stages.add_parser(
        "plan",
        help="points and forced tables from a sweep spec",
        description=_doc("plan"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("spec", type=Path, help="sweep spec (JSON)")

    p = stages.add_parser(
        "inputs",
        help="weights, activations and float64 references (CPU)",
        description=_doc("inputs"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--encodings", help="comma-separated subset of the plan's")
    p.add_argument("--shapes", help="comma-separated NxK subset of the plan's")

    p = stages.add_parser(
        "build",
        help="a compiler per forced table and its images (CPU)",
        description=_doc("builds"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--builds", help="comma-separated build numbers (default: all)")
    p.add_argument(
        "--restore",
        action="store_true",
        help="configure the build back to its schedule directory",
    )

    stages.add_parser(
        "predict",
        help="the CPU prediction of every launch",
        description=_doc("predict"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    p = stages.add_parser(
        "time",
        help="kernel times on the GPU",
        description=_doc("timing"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--encodings", help="comma-separated subset")
    p.add_argument("--shapes", help="comma-separated NxK subset")
    p.add_argument("--points", type=Path, help="JSON lines of points to time")
    p.add_argument(
        "--samples",
        type=int,
        default=SAMPLES,
        help=f"timed launches per point (default {SAMPLES}; {RESAMPLES} to re-measure)",
    )
    p.add_argument(
        "--repeat",
        type=int,
        default=0,
        help="record tag: 0 sweep, 1 noise repeat, 2 re-measure",
    )

    for name in ("resample", "repeats", "noise"):
        p = stages.add_parser(
            name,
            help=f"the {name} stage (CPU)",
            description=_doc("selection"),
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        p.add_argument("--encodings", help="comma-separated subset (default: all)")

    p = stages.add_parser(
        "sources",
        help="the generator's sources under Schedules/sources",
        description=_doc("sources"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("tag", help="source tag, for example the month measured: 2027-01")
    p.add_argument(
        "--out",
        type=Path,
        default=SCHEDULES / "sources",
        help="output directory (default: Schedules/sources)",
    )
    p.add_argument("--encodings", help="comma-separated subset (default: all)")

    args = parser.parse_args()
    settings = Settings(args.settings)
    if args.stage == "plan":
        _stage("plan").run(settings, args.spec)
    elif args.stage == "inputs":
        _stage("inputs").run(settings, _list(args.encodings), _list(args.shapes))
    elif args.stage == "build":
        numbers = [int(x) for x in _list(args.builds)] if args.builds else None
        _stage("builds").run(settings, numbers, restore=args.restore)
    elif args.stage == "predict":
        _stage("predict").run(settings)
    elif args.stage == "time":
        _stage("timing").run(
            settings,
            encodings=_list(args.encodings),
            shapes=_list(args.shapes),
            points=args.points,
            samples=args.samples,
            repeat=args.repeat,
        )
    elif args.stage in ("resample", "repeats", "noise"):
        encodings = _list(args.encodings) or sorted(settings.plan()["runs"])
        getattr(_stage("selection"), args.stage)(settings, encodings)
    elif args.stage == "sources":
        _stage("sources").run(settings, args.tag, args.out, _list(args.encodings))


if __name__ == "__main__":
    main()
