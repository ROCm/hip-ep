#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""
Compare end-to-end detector outputs ([N, 6] rows of x1, y1, x2, y2, score,
class, e.g. YOLOv10) from two hip-onnx-runner dump directories by detection,
not element by element: rows below the score threshold are near-ties whose
order is arbitrary. Every detection must match one in the reference with the
same class, IoU >= --iou and |score diff| <= --score-tol.

Usage:
    python compare_detections.py <ep_o_dump> <cpu_o_dump>
"""

import argparse
import glob
import os
import sys

import numpy as np


def load(dump_dir):
    files = glob.glob(os.path.join(dump_dir, "output_0_*_fp32.bin"))
    if len(files) != 1:
        sys.exit(f"expected one output_0_*_fp32.bin in {dump_dir}, got {files}")
    return np.fromfile(files[0], dtype=np.float32).reshape(-1, 6)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ep_dir")
    ap.add_argument("ref_dir")
    ap.add_argument("--score-threshold", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.9)
    ap.add_argument("--score-tol", type=float, default=0.01)
    args = ap.parse_args()
    ep = [r for r in load(args.ep_dir) if r[4] >= args.score_threshold]
    ref = [r for r in load(args.ref_dir) if r[4] >= args.score_threshold]
    unmatched, worst_iou, worst_score = list(ref), 1.0, 0.0
    ok = len(ep) == len(ref) and len(ref) > 0
    for d in ep:
        best = max(
            (r for r in unmatched if r[5] == d[5]),
            key=lambda r: iou(d, r),
            default=None,
        )
        if (
            best is None
            or iou(d, best) < args.iou
            or abs(d[4] - best[4]) > args.score_tol
        ):
            ok = False
            continue
        worst_iou = min(worst_iou, iou(d, best))
        worst_score = max(worst_score, abs(d[4] - best[4]))
        unmatched = [r for r in unmatched if r is not best]
    print(
        f"detections: ep={len(ep)} ref={len(ref)} unmatched={len(unmatched)} "
        f"min IoU={worst_iou:.4f} max |score diff|={worst_score:.4g} -> {'OK' if ok else 'MISMATCH'}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
