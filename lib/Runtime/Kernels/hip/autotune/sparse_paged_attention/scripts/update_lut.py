# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""SparsePagedAttention capacity-key LUT adapter for native UT ranking."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
LUT_DIR = HERE.parent / 'lut'
sys.path.insert(0, str(HERE.parents[3] / 'unit_test/common'))
import ut_rank_tools as rank
import ut_lut_from_table as table


def build(args):
    doc = table.read_table(args.base)
    table.inventory(args.op, doc)
    summary = table.update_points(args.op, doc, rank.evidence(args.rank_log))
    output = rank.private_path(args.out, LUT_DIR)
    output.write_text(json.dumps(doc, indent=2) + '\n')
    output.with_suffix('.rank-report.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('rank table:', output, 'updated:', summary['updated'], 'skipped:', len(summary['skipped']))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['compile', 'rank-catalog', 'rank-candidates',
        'rank-seed', 'rank-measure', 'rank-report', 'rank-build', 'rank-reference-candidates'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--flatc', default='flatc')
    ap.add_argument('--fb-out')
    rank.add_arguments(ap)
    table.add_arguments(ap)
    args = ap.parse_args()
    args.op = 'dynamic_sparse_attention'
    if args.command == 'compile':
        table.inventory(args.op, table.read_table(args.out))
        output = rank.private_path(args.fb_out or str(Path(args.out).with_suffix('.fb')), LUT_DIR)
        with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
            subprocess.run([args.flatc, '--binary', '--strict-json', '-o', temporary,
                str(HERE.parent / 'sparse_paged_attention_autotune.fbs'), args.out], check=True)
            generated = Path(temporary) / (Path(args.out).stem + '.fb')
            if not generated.is_file():
                raise RuntimeError('FlatBuffers compiler did not produce the expected .fb')
            generated.replace(output)
        print('compiled:', output)
    else:
        rank.dispatch(args, LUT_DIR, build)


if __name__ == '__main__':
    main()
