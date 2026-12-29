#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Compile the same CPU-only input with default and invalid Loom job settings."""

import argparse
import os
import subprocess

MODULE = b"""
func.func @projection(%context: !hip.context, %a: memref<?x256xf32>,
                      %w: memref<256x144xi8>, %b: memref<?x256xf32>) {
  hip.matmul_packed(%context)
      ins(%a, %w : memref<?x256xf32>, memref<256x144xi8>)
      outs(%b : memref<?x256xf32>) {
        K = 256 : i64, N = 256 : i64, encoding = "q4_K",
        encoding_version = 1 : i64, group_size = 256 : i64,
        arithmetic = #hip.arithmetic<f16_operands_f32_accumulate_reassoc>
      }
  return
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("opt")
    parser.add_argument("processor")
    args = parser.parse_args()

    options = f"processor={args.processor} compute-units=40"
    variable = "HIP_EP_LOOM_COMPILE_JOBS"
    env = dict(os.environ)
    env.pop(variable, None)

    def compile_with(extra=""):
        return subprocess.run(
            [args.opt, "-", f"--loom-compile={options}{extra}"],
            input=MODULE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )

    default = compile_with()
    default.check_returncode()
    env[variable] = "invalid"
    fallback = compile_with()
    fallback.check_returncode()
    assert b"warning:" in fallback.stderr and b"ignoring invalid " in fallback.stderr
    assert variable.encode() in fallback.stderr
    assert b"using the default compile job count" in fallback.stderr
    assert fallback.stdout == default.stdout

    explicit = compile_with(" jobs=1")
    explicit.check_returncode()
    assert explicit.stdout == default.stdout
    assert variable.encode() not in explicit.stderr
    bad_option = compile_with(" jobs=-1")
    assert bad_option.returncode != 0 and b"jobs is out of range" in bad_option.stderr


if __name__ == "__main__":
    main()
