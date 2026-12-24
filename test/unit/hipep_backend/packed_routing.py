#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Check which runtime wrapper the real split compiler calls for packed weights.

hipep-backend-test --compile-packed-routing compiles one projection per GGML
block encoding (M = 1 and 128) through the split capture and compiler, and
prints the encodings the compiler lowers on this device ("lowered") and the
formats the native kernels read ("native"). Every lowered encoding must be
admitted and call wrap_packed_matmul and no native wrapper; every other native
format must be admitted and call a native wrap_kquant_matmul* wrapper and not
wrap_packed_matmul; nothing else is admitted. A format both read goes to the
compiler backend first. The check reads the calls in the compiled graph, not
a definition the runtime bitcode brings along.
With --expect-backend=PROCESSORS (builds with a compiler backend that targets
those processors), a run that lowers nothing is skipped (exit code 77) only
when the current GPU is not one of them. The current GPU is read from the
kernel driver (KFD topology; on Windows, the display driver's HIP runtime), so
a supported GPU whose runtime library could not be loaded fails instead of
reading as skipped.
Usage: packed_routing.py HIPEP_BACKEND_TEST CLANG [--expect-backend=gfxA,gfxB]
"""

import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile

SKIP = 77
KFD_NODES = Path("/sys/class/kfd/kfd/topology/nodes")


def processor_name(version):
    """gfx_target_version 110501 is gfx1151; 90010 is gfx90a."""
    major, minor, stepping = version // 10000, version // 100 % 100, version % 100
    return f"gfx{major}{minor:x}{stepping:x}"


def current_windows_processor():
    """The processor of HIP device 0 on Windows, read through the display
    driver's HIP runtime (System32), which is independent of the runtime the
    tested program loads; None when no GPU is usable."""
    import ctypes

    try:
        hip = ctypes.WinDLL("amdhip64_7.dll")
    except OSError:
        return None
    count = ctypes.c_int(0)
    if hip.hipGetDeviceCount(ctypes.byref(count)) != 0 or count.value <= 0:
        return None
    # hipDeviceProp_t (R0600) is 1472 bytes with gcnArchName at byte 1160.
    properties = ctypes.create_string_buffer(4 * 1472)
    if hip.hipGetDevicePropertiesR0600(properties, 0) != 0:
        return None
    name = properties.raw[1160 : 1160 + 256].split(b"\0", 1)[0].decode()
    return name.split(":", 1)[0] or None


def current_processor():
    """The processor of HIP device 0, or None when no GPU is usable.

    GPU nodes are listed in KFD node order, which is the order HIP numbers
    devices; ROCR_VISIBLE_DEVICES and HIP_VISIBLE_DEVICES select from it.
    """
    if os.name == "nt":
        return current_windows_processor()
    if not os.access("/dev/kfd", os.R_OK | os.W_OK) or not KFD_NODES.is_dir():
        return None
    gpus = []
    for node in sorted(KFD_NODES.iterdir(), key=lambda path: int(path.name)):
        properties = dict(
            line.split(maxsplit=1)
            for line in (node / "properties").read_text().splitlines()
            if " " in line
        )
        version = int(properties.get("gfx_target_version", "0"))
        if version:
            gpus.append(processor_name(version))
    for variable in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        selected = os.environ.get(variable)
        if selected is None:
            continue
        indices = [int(i) for i in selected.split(",") if i.strip().isdigit()]
        gpus = [gpus[i] for i in indices if i < len(gpus)]
    return gpus[0] if gpus else None


def expected_processors():
    for argument in sys.argv[3:]:
        if argument.startswith("--expect-backend="):
            return set(filter(None, argument.split("=", 1)[1].split(",")))
    return None


def main():
    driver, clang = sys.argv[1], sys.argv[2]
    with tempfile.TemporaryDirectory(prefix="hipep packed routing ") as tmp:
        root = Path(tmp)
        out = subprocess.run(
            [driver, "--compile-packed-routing", root],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        lowered = {
            line.split()[1] for line in out.splitlines() if line.startswith("lowered ")
        }
        native = {
            line.split()[1] for line in out.splitlines() if line.startswith("native ")
        }
        assert native, "the driver lists no native format"
        processors = expected_processors()
        if not lowered and processors is not None:
            processor = current_processor()
            assert processor not in processors, (
                f"the compiler backend targets the current GPU ({processor}) "
                "but lowered no encoding; is the HIP runtime library loadable?"
            )
            print(f"skipped: the compiler backend does not target {processor}")
            raise SystemExit(SKIP)
        compiled = {d.name for d in root.iterdir() if d.is_dir()}
        assert compiled == lowered | native, (sorted(compiled), sorted(lowered))
        for encoding in sorted(compiled):
            for rows in ("1", "128"):
                model = root / encoding / rows / "model.bc"
                ir = subprocess.run(
                    [clang, "-S", "-emit-llvm", model, "-o", "-"],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
                calls = set(re.findall(r"\bcall\s+[^\n@]*@(wrap_\w+)\(", ir))
                packed = encoding in lowered
                kquant = {c for c in calls if c.startswith("wrap_kquant_matmul")}
                assert ("wrap_packed_matmul" in calls) == packed, (
                    encoding,
                    rows,
                    calls,
                )
                assert bool(kquant) == (not packed), (encoding, rows, calls)
                print(encoding, rows, "packed" if packed else "native")
    print(f"packed routing: {len(lowered)} lowered encodings, ok")


if __name__ == "__main__":
    main()
