#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Serial guarded native-OGA qualification, paired performance, then shared CoT."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

from protocol import ROOT, WORK, load, save, sha, environment, power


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--through",
        choices=["qualification", "performance", "pilots", "quality"],
        default="quality",
    )
    args = parser.parse_args()
    assert (
        load(ROOT / "_local/common-longbench/campaign.json")["state"]
        == "generation_finished_pending_audit"
    ), "Finish the isolated direct-ORT campaign first"
    for name in ["configure", "native", "install", "lit", "counter"]:
        assert load(WORK / f"build-{name}-status.json")["state"] == "passed", name
    proof = load(WORK / "build-proof.json")
    assert (
        proof["main_alignment"]["main_sha"]
        == load(WORK / "main-alignment.json")["main_sha"]
    )
    assert proof["genai_source"]["base"] == "5431cbd3129c60a882a1e19c942159735f10d287"
    assert load(WORK / "input-qualification.json")["state"] == "passed"
    lock = ROOT / "_local/qsa/gpu-stage.lock"
    with lock.open("x") as stream:
        stream.write(str(os.getpid()))
    campaign = (
        load(WORK / "campaign.json")
        if (WORK / "campaign.json").exists()
        else dict(state="running", started_unix=time.time(), stages={})
    )
    if campaign["state"] == "failed":
        campaign.setdefault("prior_conditions", []).append(campaign.get("condition"))
        campaign.pop("condition", None)
        campaign["state"] = "running"
    env = environment()
    driver = Path(__file__).parent
    critical_sources = {
        name: sha(driver / name)
        for name in [
            "protocol.py",
            "engine.py",
            "qualify.py",
            "validate_append_numpy.py",
            "worker.py",
        ]
    }
    try:

        def execute(name, command, output, timeout=6 * 3600):
            prior = campaign["stages"].get(name)
            if prior and prior["state"] == "complete":
                assert sha(prior["receipt_path"]) == prior["receipt_sha256"]
                assert prior["build_proof_sha256"] == sha(WORK / "build-proof.json"), (
                    "Preserve prior results after a build change; start an isolated campaign"
                )
                if prior["critical_source_sha256"] != critical_sources:
                    fix = load(WORK / "generation-readback-fix.json")
                    old_sources = prior["critical_source_sha256"]
                    assert (
                        fix["state"] == "passed"
                        and fix["only_post_generation_sequence_assertion_changed"]
                        and fix["build_proof_sha256"] == sha(WORK / "build-proof.json")
                        and fix["old_engine_sha256"] == old_sources["engine.py"]
                        and fix["new_engine_sha256"] == critical_sources["engine.py"]
                        and all(
                            old_sources[k] == v
                            for k, v in critical_sources.items()
                            if k != "engine.py"
                        )
                        and fix["eos_control_sha256"]
                        == sha(WORK / "eos-validation.json")
                        and load(WORK / "eos-validation.json")["state"] == "passed"
                    ), (
                        "Generation changed beyond the independently qualified EOS readback assertion"
                    )
                return load(prior["receipt_path"])
            assert not output.exists(), (
                f"Preserve failed attempt {output}; choose a fresh attempt after investigating"
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            preflight = output.with_name(output.name + "-preflight.json")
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
            observed = load(preflight)
            assert (
                observed["no_competing_model_observed"]
                and observed["power"]["ac_line_status"] == 1
            )
            assert observed["available_ram_bytes"] >= 4 * 2**30
            child_env = env.copy()
            command = [str(x) for x in command]
            start = time.time()
            with output.with_name(output.name + ".log").open(
                "w", encoding="utf-8"
            ) as log:
                process = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    env=child_env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                stage = dict(
                    state="running",
                    pid=process.pid,
                    command=command,
                    output=str(output),
                    started_unix=start,
                    preflight_sha256=sha(preflight),
                    minimum_available_ram_bytes=4 * 2**30,
                    build_proof_sha256=sha(WORK / "build-proof.json"),
                    critical_source_sha256=critical_sources,
                )
                campaign["stages"][name] = stage
                save(WORK / "campaign.json", campaign)
                low_since = None
                while process.poll() is None:
                    available = psutil.virtual_memory().available
                    low_since = (
                        (low_since or time.time()) if available < 4 * 2**30 else None
                    )
                    condition = None
                    if low_since and time.time() - low_since >= 5:
                        condition = (
                            "available RAM below unchanged 4-GiB guard for 5 seconds"
                        )
                    elif time.time() - start > timeout:
                        condition = f"bounded stage timeout {timeout}s"
                    try:
                        power()
                    except AssertionError:
                        condition = "AC power lost"
                    if condition:
                        stop_owned(process)
                        stage.update(state="failed", condition=condition)
                        save(WORK / "campaign.json", campaign)
                        raise RuntimeError(condition)
                    time.sleep(1)
                stage.update(
                    returncode=process.returncode, elapsed_seconds=time.time() - start
                )
                if process.returncode:
                    stage["state"] = "failed"
                    save(WORK / "campaign.json", campaign)
                    raise RuntimeError(
                        f"{name} exited {process.returncode}; preserved {output}"
                    )
            receipt = (
                output
                if output.suffix == ".json"
                else output
                / ("qualification.json" if name.startswith("qual-") else "receipt.json")
            )
            result = load(receipt)
            assert result["state"] in [
                "complete",
                "passed",
                "passed_pending_cross_arm_comparison",
            ]
            stage.update(
                state="complete", receipt_path=str(receipt), receipt_sha256=sha(receipt)
            )
            save(WORK / "campaign.json", campaign)
            print(name, "complete", flush=True)
            return result

        execute(
            "append-kernel",
            [sys.executable, driver / "validate_append_numpy.py"],
            WORK / "append-validation.json",
            timeout=900,
        )
        controls = {}
        for variant in ["Original", "Eight"]:
            output = WORK / "qualification" / variant
            controls[variant] = execute(
                "qual-" + variant,
                [
                    sys.executable,
                    driver / "qualify.py",
                    "--variant",
                    variant,
                    "--output",
                    output,
                ],
                output,
                timeout=1800,
            )
        import numpy as np

        arrays = {
            variant: np.load(WORK / "qualification" / variant / "control-logits.npz")
            for variant in controls
        }
        comparisons = []
        for key in arrays["Original"].files:
            before, after = arrays["Original"][key], arrays["Eight"][key]
            relative = float(
                np.sqrt(np.mean((before - after) ** 2))
                / max(np.sqrt(np.mean(before**2)), 1e-12)
            )
            full_support = key.startswith("full_") or (
                key.startswith("append_") and int(key.split("_")[1]) + 7 <= 2052
            )
            if full_support:
                assert np.array_equal(before, after), (
                    f"Full-support QSA disagrees on {key}"
                )
            comparisons.append(
                dict(
                    control=key,
                    original_vs_eight_bit_exact=bool(np.array_equal(before, after)),
                    original_vs_eight_relative_rms=relative,
                    original_vs_eight_argmax_equal=bool(
                        np.argmax(before) == np.argmax(after)
                    ),
                    original_vs_eight_full_support_bit_exact=True
                    if full_support
                    else None,
                )
            )
        save(
            WORK / "qualification/summary.json",
            dict(
                state="passed",
                comparisons=comparisons,
                controls={
                    v: sha(WORK / "qualification" / v / "qualification.json")
                    for v in controls
                },
                append_oracle_sha256=sha(WORK / "append-validation.json"),
                build_proof_sha256=sha(WORK / "build-proof.json"),
                main_alignment=load(WORK / "main-alignment.json"),
                full_support_gate="Exact equality of fresh same-build Original and Eight on every full-support shape",
                backbone_identity="Immutable released learned graph/constants; fresh pair uses identical generic kernels and options",
                shipping_runtime_activation_policy="FP16 graph I/O; default-on native DP4A may internally pack eligible GEMV activations to INT8; no override",
            ),
        )
        if args.through == "qualification":
            return
        # One resident arm per process. O/E, E/O, O/E balances trial order;
        # only the first visit to an arm/shape has its one exact-shape warmup.
        # Model/JIT reload is outside phase timers; deferred inference-time
        # allocation on later reloads remains included and is reported.
        for length in [16384, 32768, 65408]:
            for trial, order in enumerate(
                [["Original", "Eight"], ["Eight", "Original"], ["Original", "Eight"]]
            ):
                for variant in order:
                    output = WORK / "performance" / str(length) / f"{trial}-{variant}"
                    command = [
                        sys.executable,
                        driver / "worker.py",
                        "--kind",
                        "perf",
                        "--variant",
                        variant,
                        "--length",
                        length,
                        "--trial",
                        trial,
                        "--output",
                        output,
                    ]
                    if trial == 0:
                        command.append("--warmup")
                    execute(
                        f"perf-{length}-{trial}-{variant}",
                        command,
                        output,
                        timeout=1800,
                    )
        campaign.setdefault("performance_finished_unix", time.time())
        save(WORK / "campaign.json", campaign)
        subprocess.run(
            [sys.executable, driver / "report.py", "--performance-only"],
            cwd=ROOT,
            env=env,
            check=True,
        )
        if args.through == "performance":
            return
        for variant in ["Original", "Eight"]:
            output = WORK / "capacity" / variant
            execute(
                "capacity-" + variant,
                [
                    sys.executable,
                    driver / "worker.py",
                    "--kind",
                    "capacity",
                    "--variant",
                    variant,
                    "--output",
                    output,
                ],
                output,
                timeout=1200,
            )
        for variant in ["Original", "Eight"]:
            output = WORK / "pilots" / variant
            execute(
                "pilot-" + variant,
                [
                    sys.executable,
                    driver / "worker.py",
                    "--kind",
                    "pilot",
                    "--variant",
                    variant,
                    "--output",
                    output,
                ],
                output,
            )
        counts = {}
        for variant in ["Original", "Eight"]:
            receipt = load(WORK / "pilots" / variant / "receipt.json")
            assert len(receipt["rows"]) == 6
            counts[variant] = dict(
                cases=6,
                stage_count=12,
                receipt_sha256=sha(WORK / "pilots" / variant / "receipt.json"),
            )
        save(
            WORK / "pilot-audit.json",
            dict(
                state="passed",
                all_twelve_cases_complete=True,
                arms=counts,
                scorer_sha256=sha(ROOT / "_local/common-longbench/data/extractor.py"),
                controls_sha256=sha(WORK / "qualification/summary.json"),
            ),
        )
        if args.through == "pilots":
            return
        for variant in ["Original", "Eight"]:
            output = WORK / "quality" / variant
            execute(
                "quality-" + variant,
                [
                    sys.executable,
                    driver / "worker.py",
                    "--kind",
                    "quality",
                    "--variant",
                    variant,
                    "--output",
                    output,
                ],
                output,
            )
        campaign.update(
            state="generation_finished_pending_audit", finished_unix=time.time()
        )
        save(WORK / "campaign.json", campaign)
        subprocess.run(
            [sys.executable, driver / "report.py"], cwd=ROOT, env=env, check=True
        )
    except BaseException as error:
        campaign.update(state="failed", condition=str(error), updated_unix=time.time())
        save(WORK / "campaign.json", campaign)
        raise
    finally:
        assert lock.read_text().strip() == str(os.getpid())
        lock.unlink()


if __name__ == "__main__":
    main()
