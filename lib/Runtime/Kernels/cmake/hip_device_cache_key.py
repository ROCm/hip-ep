#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Run a HIP compile through a compiler launcher with the device code in its key.

sccache keys a HIP compile on the host-side preprocessed source only, and does
not pick up the --hip-device-lib-path bitcode libraries, so an edit that only
the device pass sees (code under __HIP_DEVICE_COMPILE__ or __gfx*__, or a device
library) would return a stale object. This sets SCCACHE_C_CUSTOM_CACHE_BUSTER,
which sccache hashes, to a digest of each offload arch's device-side
preprocessed source and of the device libraries, then runs the launcher.

Usage: hip_device_cache_key.py <launcher>... -- <compiler> <args>...
"""

import hashlib
import os
from pathlib import Path
import subprocess
import sys

_OUTPUT_ARGS = {"-o", "-MF", "-MT", "-MQ"}
_OUTPUT_FLAGS = {"-c", "-MD", "-MMD", "--offload-compress"}
_DEVICE_LIB_PATH = "--hip-device-lib-path="


def _preprocess_args(args):
    common, archs = [], []
    it = iter(args)
    for arg in it:
        if arg in _OUTPUT_ARGS:
            next(it, None)
        elif arg in _OUTPUT_FLAGS:
            continue
        elif arg.startswith("--offload-arch="):
            archs.append(arg)
        else:
            common.append(arg)
    return common, archs or [None]


def main(argv):
    sep = argv.index("--")
    launcher, compile_cmd = argv[:sep], argv[sep + 1 :]
    common, archs = _preprocess_args(compile_cmd[1:])

    digest = hashlib.sha256()
    for arch in archs:
        cmd = [compile_cmd[0], *common, *([arch] if arch else []), "-E", "--offload-device-only"]
        pp = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if pp.returncode != 0:
            # Compile uncached: the compiler reports the error, and nothing is stored.
            return subprocess.run(compile_cmd).returncode
        digest.update((arch or "").encode())
        digest.update(pp.stdout)

    for arg in compile_cmd[1:]:
        if arg.startswith(_DEVICE_LIB_PATH):
            for lib in sorted(Path(arg[len(_DEVICE_LIB_PATH) :]).glob("*.bc")):
                digest.update(lib.name.encode())
                digest.update(lib.read_bytes())

    env = dict(os.environ)
    env["SCCACHE_C_CUSTOM_CACHE_BUSTER"] = (
        env.get("SCCACHE_C_CUSTOM_CACHE_BUSTER", "") + digest.hexdigest()
    )
    return subprocess.run([*launcher, *compile_cmd], env=env).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
