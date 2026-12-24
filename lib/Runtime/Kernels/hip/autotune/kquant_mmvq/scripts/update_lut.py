#!/usr/bin/env python3

#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Build the K-quant MMVQ autotune table from a sweep.

    python update_lut.py build --best <kquant_mmvq_best.csv> --arch gfx1151
    python update_lut.py compile --arch gfx1151 --flatc <flatc>

`build` turns the sweep's per-product winners (tools/, the best CSV) into
lut/<arch>.json, one point per measured product, a winner within --margin of
the heuristic's launch replaced by that launch, so noise between near-tied
launches does not reach the table. `compile` turns the JSON into
lut/<arch>.fb, which the build embeds.
"""
import argparse
import csv
import json
import re
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
LUT_DIR = HERE.parent / 'lut'
FBS_FILE = HERE.parent / 'kquant_mmvq_autotune.fbs'
KQUANT_ABI = HERE.parents[6] / 'include' / 'hip' / 'kquant_abi.h'

# Must match kquant_mmvq_autotune.cpp and KquantMmvqKind.
SCHEMA_VERSION = 1
KERNEL_ABI = 'kquant-mmvq-v1'
KINDS = {'dense': 0, 'dense_glu': 1, 'routed': 2, 'routed_glu': 3,
         'routed_sum': 4}


def format_ids():
    """hip_kquant_format_t by name, from hip/kquant_abi.h's format table."""
    text = KQUANT_ABI.read_text()
    return {m.group(1): int(m.group(2))
            for m in re.finditer(r'X\(\w+, (\w+), (\d+),', text)}


def build(args):
    ids = format_ids()
    points = []
    replaced = 0
    with open(args.best, newline='') as f:
        for row in csv.DictReader(f):
            lanes, threads = int(row['lanes']), int(row['threads'])
            heuristic = (int(row['heuristic_lanes']),
                         int(row['heuristic_threads']))
            us, heuristic_us = float(row['us']), float(row['heuristic_us'])
            if ((lanes, threads) != heuristic and heuristic_us > 0 and
                    us > heuristic_us * (1.0 - args.margin)):
                lanes, threads = heuristic
                replaced += 1
            points.append({
                'kind': KINDS[row['kind']],
                'format': ids[row['format']],
                'lanes': lanes,
                'threads': threads,
                'routes': int(row['routes']),
                'rows': int(row['rows']),
                'k': int(row['k']),
            })
    points.sort(key=lambda p: (p['kind'], p['format'], p['routes'],
                               p['rows'], p['k']))
    out = Path(args.out) if args.out else LUT_DIR / f'{args.arch}.json'
    header = {
        'schema_version': SCHEMA_VERSION,
        'gpu_arch': args.arch,
        'rocm_version': args.rocm_version,
        'kernel_abi': KERNEL_ABI,
        'model_key': args.model_key,
    }
    # One point a line, so a table change reviews as a line diff.
    lines = ['{']
    for key, value in header.items():
        lines.append(f'  {json.dumps(key)}: {json.dumps(value)},')
    lines.append('  "points": [')
    lines.append(',\n'.join('    ' + json.dumps(p) for p in points))
    lines.append('  ]')
    lines.append('}')
    out.write_text('\n'.join(lines) + '\n')
    print(f'{out}: {len(points)} points ({replaced} winners within '
          f'{args.margin:.0%} of the heuristic kept the heuristic)')


def compile_fb(args):
    src = Path(args.json) if args.json else LUT_DIR / f'{args.arch}.json'
    dst = Path(args.out) if args.out else LUT_DIR / f'{args.arch}.fb'
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([args.flatc, '-b', '-o', tmp, str(FBS_FILE), str(src)],
                       check=True)
        dst.write_bytes((Path(tmp) / (src.stem + '.bin')).read_bytes())
    print(f'{dst}: {dst.stat().st_size} bytes')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build', help='best CSV -> lut/<arch>.json')
    b.add_argument('--best', required=True)
    b.add_argument('--arch', required=True)
    b.add_argument('--out')
    b.add_argument('--margin', type=float, default=0.02,
                   help='a winner must beat the heuristic by this fraction')
    b.add_argument('--rocm-version', type=int, default=0)
    b.add_argument('--model-key', default='kquant_mmvq GGUF decode products')
    c = sub.add_parser('compile', help='lut/<arch>.json -> lut/<arch>.fb')
    c.add_argument('--arch', required=True)
    c.add_argument('--flatc', default='flatc')
    c.add_argument('--json')
    c.add_argument('--out')
    args = parser.parse_args()
    if args.command == 'build':
        build(args)
    else:
        compile_fb(args)


if __name__ == '__main__':
    main()
