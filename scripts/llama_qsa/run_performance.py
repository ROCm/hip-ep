#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Bounded, GPU-exclusive shape supervisor; preserves partial evidence."""

import argparse
import json
import os
import subprocess
import sys
import time
from common import ROOT, WORK, save, sha
from preflight import capture
import psutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument(
        "--prefix", nargs="+", type=int, default=[4096, 16384, 32768, 65472]
    )
    args = parser.parse_args()
    validation = json.loads((WORK / "model-validation.json").read_text())
    assert validation["state"] == "passed"
    target = WORK / "performance" / args.label
    target.mkdir(parents=True, exist_ok=False)
    lock = ROOT / "_local/qsa/gpu-stage.lock"
    with lock.open("x") as stream:
        stream.write(str(os.getpid()))
    try:
        preflight = capture()
        save(target / "preflight.json", preflight)
        assert preflight["power"]["ac_line_status"] == 1
        assert preflight["no_competing_model_observed"], (
            "Competing GPU job or unavailable GPU counters"
        )
        source = target / "source"
        source.mkdir()
        import shutil

        for path in (ROOT / "scripts/llama_qsa").glob("*.py"):
            shutil.copyfile(path, source / path.name)
        receipt = dict(
            state="running",
            commands=[],
            shapes=[],
            source_hashes={p.name: sha(p) for p in source.glob("*.py")},
            validation_sha256=sha(WORK / "model-validation.json"),
            started_unix=time.time(),
        )
        for prefix in args.prefix:
            output = target / str(prefix)
            cmd = [
                sys.executable,
                "-u",
                str(ROOT / "scripts/llama_qsa/benchmark.py"),
                "--prefix",
                str(prefix),
                "--output",
                str(output),
            ]
            receipt["commands"].append(cmd)
            save(target / "campaign.json", receipt)
            started = time.time()
            with (target / f"{prefix}.log").open("w") as log:
                process = subprocess.Popen(
                    cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
                )
                low_since = None
                reason = None
                while process.poll() is None:
                    low = psutil.virtual_memory().available < 4 * 2**30
                    low_since = (low_since or time.time()) if low else None
                    if low_since and time.time() - low_since > 5:
                        reason = "available_RAM_below_4GiB_5seconds"
                    if time.time() - started > 3600:
                        reason = "bounded_shape_timeout_3600seconds"
                    if reason:
                        try:
                            children = psutil.Process(process.pid).children(
                                recursive=True
                            )
                        except psutil.NoSuchProcess:
                            children = []
                        for child in reversed(children):
                            try:
                                child.kill()
                            except psutil.NoSuchProcess:
                                pass
                        process.kill()
                        process.wait()
                        break
                    time.sleep(1)
            receipt["shapes"].append(
                dict(
                    prefix=prefix,
                    returncode=process.returncode,
                    stop_reason=reason,
                    elapsed_seconds=time.time() - started,
                    log=str(target / f"{prefix}.log"),
                )
            )
            save(target / "campaign.json", receipt)
            if process.returncode:
                receipt["state"] = "stopped_preserved_partial"
                save(target / "campaign.json", receipt)
                raise RuntimeError(f"Shape {prefix} failed; preserved logs/rows")
        receipt.update(
            state="complete", elapsed_seconds=time.time() - receipt["started_unix"]
        )
        save(target / "campaign.json", receipt)
    finally:
        if lock.exists() and lock.read_text() == str(os.getpid()):
            lock.unlink()


if __name__ == "__main__":
    main()
