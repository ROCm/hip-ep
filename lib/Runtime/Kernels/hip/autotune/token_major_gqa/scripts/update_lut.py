#!/usr/bin/env python3

#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Build the hip_token_major_gqa autotune table from a sweep.

    python update_lut.py build --best <token_major_gqa_best.csv> --arch gfx1151
    python update_lut.py compile --arch gfx1151 --flatc <flatc>

`build` turns the sweep's per-shape winners (tools/, the best CSV) into
lut/<arch>.json, one point per measured shape: configs de-duplicated, and a
winner within --margin of the heuristic's config replaced by that config, so
noise between near-tied configs does not reach the table. `compile` turns
the JSON into lut/<arch>.fb, which the build embeds.
"""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
LUT_DIR = HERE.parent / 'lut'
FBS_FILE = HERE.parent / 'token_major_gqa_autotune.fbs'

# Must match token_major_gqa_autotune.cpp.
SCHEMA_VERSION = 1
KERNEL_ABI = 'token-major-gqa-v1'


def config_of(kernel, key_tile, query_rows):
    if kernel == 'tile':
        return ('Tile', 0, 0)
    if kernel == 'wmma':
        return ('Wmma', int(key_tile), int(query_rows))
    raise ValueError(f'unknown kernel {kernel!r}')


def build(args):
    configs = []
    points = []
    replaced = 0
    with open(args.best, newline='') as f:
        for row in csv.DictReader(f):
            config = config_of(row['kernel'], row['key_tile'],
                               row['query_rows'])
            heuristic = config_of(row['heuristic_kernel'],
                                  row['heuristic_key_tile'],
                                  row['heuristic_query_rows'])
            ms, heuristic_ms = float(row['ms']), float(row['heuristic_ms'])
            if (config != heuristic and heuristic_ms > 0 and
                    ms > heuristic_ms * (1.0 - args.margin)):
                config = heuristic
                replaced += 1
            if config not in configs:
                configs.append(config)
            points.append({
                'head_dim': int(row['head_dim']),
                'config': configs.index(config),
                'num_heads': int(row['num_heads']),
                'kv_num_heads': int(row['kv_num_heads']),
                'batch': int(row['batch']),
                'seq_q': int(row['seq_q']),
                'seq_kv': int(row['seq_kv']),
            })
    if len(configs) > 256:
        sys.exit('more than 256 distinct configs')
    points.sort(key=lambda p: (p['head_dim'], p['num_heads'],
                               p['kv_num_heads'], p['batch'], p['seq_q'],
                               p['seq_kv']))
    out = Path(args.out) if args.out else LUT_DIR / f'{args.arch}.json'
    header = {
        'schema_version': SCHEMA_VERSION,
        'gpu_arch': args.arch,
        'rocm_version': args.rocm_version,
        'kernel_abi': KERNEL_ABI,
        'model_key': args.model_key,
    }
    # One config or point a line, so a table change reviews as a line diff.
    lines = ['{']
    for key, value in header.items():
        lines.append(f'  {json.dumps(key)}: {json.dumps(value)},')
    lines.append('  "configs": [')
    lines.append(',\n'.join(
        '    ' + json.dumps({'kernel': c[0], 'key_tile': c[1],
                             'query_rows': c[2]}) for c in configs))
    lines.append('  ],')
    lines.append('  "points": [')
    lines.append(',\n'.join('    ' + json.dumps(p) for p in points))
    lines.append('  ]')
    lines.append('}')
    out.write_text('\n'.join(lines) + '\n')
    print(f'{out}: {len(points)} points, {len(configs)} configs '
          f'({replaced} winners within {args.margin:.0%} of the heuristic '
          f'kept the heuristic)')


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
    b.add_argument('--model-key', default='token_major_gqa built-in grid')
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
