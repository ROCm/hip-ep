#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Exercise the recipe output cache through loom-compile with independent writers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile


def module_text(name, rows):
    return f"""
func.func @{name}(%context: !hip.context, %a: memref<{rows}x2048xf32>,
                 %w: memref<2048x1152xi8>, %b: memref<{rows}x2048xf32>) {{
  hip.matmul_packed(%context)
      ins(%a, %w : memref<{rows}x2048xf32>, memref<2048x1152xi8>)
      outs(%b : memref<{rows}x2048xf32>) {{
        K = 2048 : i64, N = 2048 : i64, encoding = "q4_K",
        encoding_version = 1 : i64, group_size = 256 : i64,
        arithmetic = #hip.arithmetic<f16_operands_f32_accumulate_reassoc>
      }}
  return
}}
func.func @{name}_other(%context: !hip.context, %a: memref<{rows}x2048xf32>,
                 %w: memref<1024x1152xi8>, %b: memref<{rows}x1024xf32>) {{
  hip.matmul_packed(%context)
      ins(%a, %w : memref<{rows}x2048xf32>, memref<1024x1152xi8>)
      outs(%b : memref<{rows}x1024xf32>) {{
        K = 2048 : i64, N = 1024 : i64, encoding = "q4_K",
        encoding_version = 1 : i64, group_size = 256 : i64,
        arithmetic = #hip.arithmetic<f16_operands_f32_accumulate_reassoc>
      }}
  return
}}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("opt", type=Path)
    parser.add_argument("processor")
    args = parser.parse_args()
    env = dict(os.environ)
    env.pop("HIP_EP_LOOM_COMPILE_JOBS", None)
    cache_env = "HIP_EP_LOOM_COMPILE_CACHE"
    env.pop(cache_env, None)
    options = f"processor={args.processor} compute-units=40"
    with tempfile.TemporaryDirectory(prefix="loom-cache-") as temp:
        root = Path(temp)
        board = root / "board"
        board.mkdir()

        def compile_module(name, cache_root=None, module=None):
            flags = options
            if cache_root is not None:
                # The MLIR pass parser preserves spaces inside single quotes.
                flags += f" compile-cache='{cache_root}'"
            result = subprocess.run(
                [str(args.opt), "-", f"--loom-compile={flags}"],
                input=(
                    module or module_text(name, 1 if name == "one" else 512)
                ).encode(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
            if result.returncode:
                raise RuntimeError(result.stderr.decode(errors="replace"))
            return result.stdout

        expected = compile_module("one")
        with ThreadPoolExecutor(2) as pool:
            results = [pool.submit(compile_module, "one", board) for _ in range(2)]
            assert all(result.result() == expected for result in results)
        entries = sorted((board / "loom-cache/v1").glob("*.bin"))
        assert len(entries) == 2
        before = [(path.read_bytes(), path.stat().st_mtime_ns) for path in entries]
        assert compile_module("one", board) == expected
        # Different graph row counts reuse the same projection products.
        assert compile_module("two", board) == compile_module("two")
        assert [
            (path.read_bytes(), path.stat().st_mtime_ns) for path in entries
        ] == before

        disabled = root / "disabled"
        disabled.mkdir()
        env[cache_env] = "0"
        assert compile_module("one", disabled) == expected
        assert not list(disabled.iterdir())
        for path in entries:
            os.utime(path, ns=(1_000_000_000, path.stat().st_mtime_ns))
        accesses = [path.stat().st_atime_ns for path in entries]
        assert compile_module("one", board) == expected
        assert [path.stat().st_atime_ns for path in entries] == accesses
        del env[cache_env]

        entries[0].write_bytes(b"truncated")
        entries[1].write_bytes(b"OLD MAGIC" + before[1][0][9:])
        assert compile_module("one", board) == expected
        # The raw tool manifest can retain scratch paths. The rebuilt result
        # must match the module output and remain unchanged on a warm hit.
        repaired = [(path.read_bytes(), path.stat().st_mtime_ns) for path in entries]
        assert all(data.startswith(b"LOOMRO01") for data, _ in repaired)
        assert compile_module("one", board) == expected
        assert [
            (path.read_bytes(), path.stat().st_mtime_ns) for path in entries
        ] == repaired
        # With a valid container checksum, reject both malformed JSON and a
        # well-formed launch graph that only host lowering would reject.
        for old, new in (
            (b'"schema_version"', b'!schema_version"'),
            (b"bounded-index64", b"unsupported-v01"),
        ):
            entry = entries[0].read_bytes()
            body = entry[104:]
            assert old in body and len(old) == len(new)
            bad_body = body.replace(old, new, 1)
            invalid = entry[:72] + hashlib.sha256(bad_body).digest() + bad_body
            entries[0].write_bytes(invalid)
            assert compile_module("one", board) == expected
            repaired_entry = entries[0].read_bytes()
            assert repaired_entry != invalid
            stamp = entries[0].stat().st_mtime_ns
            assert compile_module("one", board) == expected
            assert entries[0].stat().st_mtime_ns == stamp
        if os.name == "posix":
            assert all(path.stat().st_mode & 0o777 == 0o600 for path in entries)

        unavailable = root / "file"
        unavailable.touch()
        assert compile_module("one", unavailable) == expected

        if os.name == "posix":
            import fcntl

            # The Core test bounds the lock wait without tool latency.
            # Here both real invocations must compile and skip publication.
            small = (
                module_text("one", 1)
                .replace("2048", "256")
                .replace("1152", "144")
                .replace("1024", "128")
            )
            env["HIP_EP_LOOM_COMPILE_JOBS"] = "1"
            reference = compile_module("one", module=small)
            blocked = root / "blocked"
            entries_dir = blocked / "loom-cache/v1"
            entries_dir.mkdir(parents=True)
            with (entries_dir / ".publish.lock").open("wb") as held:
                fcntl.lockf(held, fcntl.LOCK_EX)
                assert compile_module("one", blocked, small) == reference
                assert not list(entries_dir.glob("*.bin"))


if __name__ == "__main__":
    main()
