#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Serial model/variant supervisor with unchanged power and 4-GiB RAM guards."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
import psutil
from protocol import ROOT, WORK, load, save, sha, validate_inputs


def stop_owned(process):
    try:
        children = psutil.Process(process.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        children = []
    for child in reversed(children):
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    if process.poll() is None:
        process.kill()
    process.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["llama", "olmo", "qwen"])
    args = parser.parse_args()
    cfg, _ = validate_inputs()
    input_proof = load(WORK / "input-qualification.json")
    assert input_proof["state"] == "passed" and input_proof["source_token_ids_match"]
    lock = ROOT / "_local/qsa/gpu-stage.lock"
    with lock.open("x") as stream:
        stream.write(str(os.getpid()))
    source = WORK / "driver-source"
    source.mkdir(exist_ok=True)
    source_hashes = {
        p.name: sha(p)
        for p in Path(__file__).parent.glob("*.py")
        if p.name in ["protocol.py", "worker.py", "run.py", "prepare.py"]
    }
    import shutil

    for name, expected in source_hashes.items():
        target = source / name
        if target.exists():
            assert sha(target) == expected, "Preserve the frozen driver snapshot"
        else:
            shutil.copyfile(Path(__file__).parent / name, target)
    campaign = (
        load(WORK / "campaign.json")
        if (WORK / "campaign.json").exists()
        else dict(
            state="running",
            models={},
            started_unix=time.time(),
            source_hashes=source_hashes,
            protocol_sha256=sha(WORK / "protocol.json"),
            minimum_available_ram_bytes=4 * 2**30,
            execution="one resident model variant at a time; Llama then OLMo then Qwen",
        )
    )
    try:
        for model in args.models:
            assert model in cfg["execution_order"]
            model_state = campaign["models"].setdefault(
                model, dict(state="running", attempts=[])
            )
            failed = False
            for phase in ["pilot", "test"]:
                for variant in ["Original", "Changed"]:
                    prior = [
                        r
                        for r in model_state["attempts"]
                        if r["phase"] == phase
                        and r["variant"] == variant
                        and r["state"] == "complete"
                    ]
                    if prior:
                        continue
                    preflight = (
                        WORK
                        / "preflight"
                        / f"{model}-{phase}-{variant}-{len(model_state['attempts'])}.json"
                    )
                    subprocess.run(
                        [
                            sys.executable,
                            str(ROOT / "scripts/llama_qsa/preflight.py"),
                            "--output",
                            str(preflight),
                        ],
                        stdout=subprocess.DEVNULL,
                        check=True,
                    )
                    proof = load(preflight)
                    assert (
                        proof["power"]["ac_line_status"] == 1
                        and proof["available_ram_bytes"] >= 4 * 2**30
                    )
                    assert proof["no_competing_model_observed"], (
                        "Another GPU workload is active; do not start inference"
                    )
                    attempt = (
                        WORK
                        / "runs"
                        / model
                        / f"{phase}-{variant}-{len(model_state['attempts']):02d}"
                    )
                    command = [
                        sys.executable,
                        "-u",
                        str(ROOT / "scripts/longbench_hip/worker.py"),
                        "--model",
                        model,
                        "--variant",
                        variant,
                        "--phase",
                        phase,
                        "--attempt",
                        str(attempt),
                    ]
                    attempt.parent.mkdir(parents=True, exist_ok=True)
                    log_path = attempt.with_suffix(".log")
                    started = time.time()
                    reason = None
                    minimum = psutil.virtual_memory().available
                    record = dict(
                        state="running",
                        phase=phase,
                        variant=variant,
                        attempt=str(attempt),
                        command=command,
                        started_unix=started,
                        preflight=str(preflight),
                        preflight_sha256=sha(preflight),
                    )
                    model_state["attempts"].append(record)
                    save(WORK / "campaign.json", campaign)
                    with log_path.open("w", encoding="utf-8") as log:
                        process = subprocess.Popen(
                            command,
                            cwd=ROOT,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            env=os.environ | {"PYTHONUTF8": "1"},
                        )
                        record["pid"] = process.pid
                        save(WORK / "campaign.json", campaign)
                        low_since = None
                        try:
                            while process.poll() is None:
                                available = psutil.virtual_memory().available
                                minimum = min(minimum, available)
                                low_since = (
                                    (low_since or time.time())
                                    if available < 4 * 2**30
                                    else None
                                )
                                if low_since and time.time() - low_since > 5:
                                    reason = "available_RAM_below_4GiB_for_5seconds"
                                status = (
                                    load(attempt / "status.json")
                                    if (attempt / "status.json").exists()
                                    else {}
                                )
                                if (
                                    status.get("stage", "").startswith("capacity_")
                                    and time.time()
                                    - status.get("updated_unix", started)
                                    > 900
                                ):
                                    reason = (
                                        "bounded_capacity_qualification_900second_limit"
                                    )
                                if (
                                    status.get("stage") == "loading_model"
                                    and time.time()
                                    - status.get("updated_unix", started)
                                    > 900
                                ):
                                    reason = "bounded_model_load_900second_limit"
                                if time.time() - started > 21600:
                                    reason = "bounded_variant_6hour_limit"
                                if reason:
                                    stop_owned(process)
                                    break
                                save(
                                    WORK / "current.json",
                                    dict(
                                        model=model,
                                        variant=variant,
                                        phase=phase,
                                        pid=process.pid,
                                        attempt=str(attempt),
                                        status=status,
                                        available_ram_bytes=available,
                                        minimum_available_ram_bytes=minimum,
                                        elapsed_seconds=time.time() - started,
                                    ),
                                )
                                time.sleep(1)
                        except BaseException:
                            stop_owned(process)
                            raise
                    status = (
                        load(attempt / "status.json")
                        if (attempt / "status.json").exists()
                        else {}
                    )
                    complete = (
                        process.returncode == 0 and status.get("state") == "complete"
                    )
                    record.update(
                        state="complete" if complete else "stopped",
                        exit_code=process.returncode,
                        stop_reason=reason,
                        status=status,
                        elapsed_seconds=time.time() - started,
                        minimum_available_ram_bytes=minimum,
                        log=str(log_path),
                    )
                    save(WORK / "campaign.json", campaign)
                    if not complete:
                        model_state.update(
                            state="blocked_or_failed",
                            condition=reason or status.get("error", "worker failed"),
                            missing_ids=[
                                i
                                for i in cfg["question_ids"]
                                if not all(
                                    (
                                        WORK
                                        / "results"
                                        / model
                                        / v
                                        / "test"
                                        / i
                                        / "case.json"
                                    ).exists()
                                    for v in ["Original", "Changed"]
                                )
                            ],
                        )
                        failed = True
                        save(WORK / "campaign.json", campaign)
                        break
                if failed:
                    break
            if not failed:
                model_state["state"] = "generation_complete_pending_audit"
            save(WORK / "campaign.json", campaign)
        campaign.update(
            state="generation_finished_pending_audit", finished_unix=time.time()
        )
        save(WORK / "campaign.json", campaign)
    finally:
        if lock.exists() and lock.read_text() == str(os.getpid()):
            lock.unlink()


if __name__ == "__main__":
    main()
