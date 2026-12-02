#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Serialize AMD-export profiles: qualify all, time all, then shared CoT.

Each profile retains its own model/export/input receipts. The Qwen Original
is executed once and explicitly shared by Four and Eight. No historical
timings or scores are imported as controls for a new build.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import psutil

from protocol import ROOT, WORK, PROFILES, load, save, sha, power
from run import stop_owned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--through",
        choices=["qualification", "performance", "pilots", "quality"],
        default="performance",
    )
    args = parser.parse_args()
    settings = load(WORK / "matrix.json")
    profiles = settings["profiles"]
    assert set(profiles) == {"qwen-four", "qwen-eight", "llama-eight"}
    # Sharing Original is valid only for byte-identical release/options/inputs.
    qwen_paths = [Path(profiles[key]["models"]) for key in ["qwen-four", "qwen-eight"]]
    four_export, eight_export = [load(path / "export.json") for path in qwen_paths]
    assert (
        four_export["model"] == eight_export["model"]
        and four_export["revision"] == eight_export["revision"]
    )
    assert four_export["release_files"] == eight_export["release_files"]
    assert (qwen_paths[0] / "Original/genai_config.json").read_bytes() == (
        qwen_paths[1] / "Original/genai_config.json"
    ).read_bytes()
    assert load(Path(profiles["qwen-four"]["work"]) / "inputs.json") == load(
        Path(profiles["qwen-eight"]["work"]) / "inputs.json"
    )
    build_digest = sha(WORK / "build-proof.json")
    for mode in ["configure", "native", "install", "lit", "counter"]:
        assert load(WORK / f"build-{mode}-status.json")["state"] == "passed"
    driver = Path(__file__).parent
    sources = {
        name: sha(driver / name)
        for name in [
            "protocol.py",
            "engine.py",
            "worker.py",
            "qualify.py",
            "validate_append_numpy.py",
            "validate_eos.py",
            "matrix.py",
        ]
    }
    campaign_path = WORK / "matrix-campaign.json"
    campaign = (
        load(campaign_path)
        if campaign_path.exists()
        else dict(state="running", started_unix=time.time(), stages={})
    )
    if campaign["state"] == "failed":
        campaign.setdefault("prior_conditions", []).append(campaign.get("condition"))
        campaign.pop("condition", None)
        campaign["state"] = "running"
    lock = ROOT / "_local/qsa/gpu-stage.lock"
    with lock.open("x") as stream:
        stream.write(str(os.getpid()))

    def environment(profile):
        env = os.environ.copy()
        env.update(settings["environment"])
        env.update(
            QSA_OGA_PROFILE=profile,
            QSA_OGA_WORK_DIR=profiles[profile]["work"],
            QSA_OGA_MODEL_ROOT=profiles[profile]["models"],
        )
        # Reconstruct PATH/provider options using the profile-specific protocol.
        command = [
            sys.executable,
            "-c",
            "import json,sys;sys.path.insert(0,sys.argv[1]);from protocol import environment;print(json.dumps(environment()))",
            str(driver),
        ]
        import json

        return json.loads(
            subprocess.check_output(command, env=env, cwd=ROOT, text=True)
        )

    def execute(
        profile, name, script, output, arguments=(), receipt=None, timeout=21600
    ):
        key = profile + ":" + name
        prior = campaign["stages"].get(key)
        if prior and prior["state"] == "complete":
            assert prior["build_proof_sha256"] == build_digest
            if prior["sources"] != sources:
                compatibility = load(WORK / "source-compatibility.json")
                assert compatibility["state"] == "passed"
                assert compatibility["before"] == prior["sources"]
                assert compatibility["after"] == sources
                assert compatibility["build_proof_sha256"] == build_digest
                assert (
                    profile.startswith("qwen-") or script == "validate_append_numpy.py"
                )
                assert compatibility["qwen_execution_ast_unchanged"]
                assert compatibility["matrix_scheduling_ast_unchanged"]
            assert sha(prior["receipt"]) == prior["receipt_sha256"]
            return load(prior["receipt"])
        assert not output.exists(), (
            f"Preserve failed/incomplete attempt {output}; investigate before explicitly archiving it"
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
            check=True,
            stdout=subprocess.DEVNULL,
        )
        observed = load(preflight)
        assert (
            observed["no_competing_model_observed"]
            and observed["power"]["ac_line_status"] == 1
        )
        assert observed["available_ram_bytes"] >= 4 * 2**30
        command = [sys.executable, str(driver / script), *map(str, arguments)]
        stage = dict(
            state="running",
            command=command,
            started_unix=time.time(),
            preflight_sha256=sha(preflight),
            build_proof_sha256=build_digest,
            sources=sources,
        )
        campaign["stages"][key] = stage
        with output.with_name(output.name + ".log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=environments[profile],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            stage["pid"] = process.pid
            save(campaign_path, campaign)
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
                if time.time() - stage["started_unix"] > timeout:
                    condition = f"bounded stage timeout {timeout}s"
                try:
                    power()
                except AssertionError:
                    condition = "AC power lost"
                if condition:
                    stop_owned(process)
                    stage.update(state="failed", condition=condition)
                    save(campaign_path, campaign)
                    raise RuntimeError(condition)
                time.sleep(1)
            stage.update(
                returncode=process.returncode,
                elapsed_seconds=time.time() - stage["started_unix"],
            )
            if process.returncode:
                stage["state"] = "failed"
                save(campaign_path, campaign)
                raise RuntimeError(
                    f"{key} exited {process.returncode}; see preserved log"
                )
        receipt = receipt or output / "receipt.json"
        result = load(receipt)
        assert result["state"] in [
            "complete",
            "passed",
            "passed_pending_cross_arm_comparison",
        ]
        stage.update(
            state="complete", receipt=str(receipt), receipt_sha256=sha(receipt)
        )
        save(campaign_path, campaign)
        print(key, "complete", flush=True)
        return result

    def worker(profile, variant, kind, *, length=None, trial=None):
        base = Path(profiles[profile]["work"])
        output = (
            base
            / ("performance" if kind == "perf" else kind)
            / (str(length) if kind == "perf" else variant)
        )
        if kind == "perf":
            output /= f"{trial}-{variant}"
        command = ["--variant", variant, "--kind", kind, "--output", output]
        if kind == "perf":
            command += ["--length", length, "--trial", trial]
            if trial == 0:
                command += ["--warmup"]
        return execute(
            profile,
            f"{kind}-{length}-{trial}-{variant}",
            "worker.py",
            output,
            command,
            timeout=3600 if kind in ["perf", "capacity"] else 21600,
        )

    try:
        environments = {profile: environment(profile) for profile in profiles}
        # Native lifecycle controls plus independently computed frozen features.
        originals = {}
        for profile in ["qwen-eight", "qwen-four", "llama-eight"]:
            base = Path(profiles[profile]["work"])
            assert load(base / "input-qualification.json")["state"] == "passed"
            assert sha(base / "build-proof.json") == build_digest
            oracle = base / "append-validation.json"
            execute(
                profile,
                "append-oracle",
                "validate_append_numpy.py",
                oracle,
                receipt=oracle,
                timeout=900,
            )
            model = PROFILES[profile]["model"]
            controls = {}
            for variant in ["Original", PROFILES[profile]["variant"]]:
                output = base / "qualification" / variant
                if variant == "Original" and model in originals:
                    controls[variant] = originals[model]
                    continue
                execute(
                    profile,
                    "qual-" + variant,
                    "qualify.py",
                    output,
                    ["--variant", variant, "--output", output],
                    receipt=output / "qualification.json",
                    timeout=2400,
                )
                eos_output = base / "qualification" / ("eos-" + variant)
                execute(
                    profile,
                    "eos-" + variant,
                    "validate_eos.py",
                    eos_output,
                    [
                        "--variant",
                        variant,
                        "--output",
                        eos_output,
                        "--capacity",
                        "8192",
                    ],
                    timeout=1800,
                )
                controls[variant] = output
                if variant == "Original":
                    originals[model] = output
            variant = PROFILES[profile]["variant"]
            arrays = {v: np.load(p / "control-logits.npz") for v, p in controls.items()}
            rows = []
            for key in arrays["Original"].files:
                before, after = arrays["Original"][key], arrays[variant][key]
                full = (
                    key.startswith("full_")
                    or key.startswith("append_")
                    and int(key.split("_")[1]) + 7 <= 2052
                )
                exact = bool(np.array_equal(before, after))
                if full:
                    assert exact, f"{profile}: full-support logits disagree at {key}"
                rows.append(
                    dict(
                        control=key,
                        full_support=full,
                        bit_exact=exact,
                        relative_rms=float(
                            np.sqrt(np.mean((before - after) ** 2))
                            / max(np.sqrt(np.mean(before**2)), 1e-12)
                        ),
                    )
                )
            save(
                base / "qualification/summary.json",
                dict(
                    state="passed",
                    profile=profile,
                    comparisons=rows,
                    controls={
                        v: dict(path=str(p), sha256=sha(p / "qualification.json"))
                        for v, p in controls.items()
                    },
                    build_proof_sha256=build_digest,
                    append_oracle_sha256=sha(oracle),
                    shared_original=model == "qwen",
                ),
            )
        if args.through == "qualification":
            return

        # Three cyclic orders balance the three Qwen arms without repeating
        # their identical Original. Llama uses the established paired order.
        qwen = [
            ("qwen-eight", "Original"),
            ("qwen-four", "Four"),
            ("qwen-eight", "Eight"),
        ]
        llama = [("llama-eight", "Original"), ("llama-eight", "Eight")]
        for arms in [qwen, llama]:
            for length in [16384, 32768, 65408]:
                for trial in range(3):
                    order = (
                        arms[trial:] + arms[:trial]
                        if len(arms) == 3
                        else (arms if trial % 2 == 0 else arms[::-1])
                    )
                    for profile, variant in order:
                        worker(profile, variant, "perf", length=length, trial=trial)
        campaign["performance_finished_unix"] = time.time()
        save(campaign_path, campaign)
        subprocess.run(
            [
                sys.executable,
                str(driver / "matrix_report.py"),
                "--work",
                str(WORK),
                "--performance-only",
            ],
            check=True,
        )
        if args.through == "performance":
            return

        # Quality starts only after every intended performance row is saved.
        for profile in ["llama-eight", "qwen-eight", "qwen-four"]:
            base = Path(profiles[profile]["work"])
            variants = (
                ["Original", PROFILES[profile]["variant"]]
                if profile != "qwen-four"
                else ["Four"]
            )
            for variant in variants:
                worker(profile, variant, "capacity")
                worker(profile, variant, "pilot")
            pilot_rows = {
                v: load(base / "pilot" / v / "receipt.json") for v in variants
            }
            if profile == "qwen-four":
                pilot_rows["Original"] = load(
                    Path(profiles["qwen-eight"]["work"]) / "pilot/Original/receipt.json"
                )
            assert all(
                len(r["rows"]) == 6 and r["state"] == "complete"
                for r in pilot_rows.values()
            )
            save(
                base / "pilot-audit.json",
                dict(
                    state="passed",
                    all_twelve_cases_complete=True,
                    arms={v: dict(cases=len(r["rows"])) for v, r in pilot_rows.items()},
                    scorer_sha256=sha(
                        ROOT / "_local/common-longbench/data/extractor.py"
                    ),
                ),
            )
            if args.through != "pilots":
                for variant in variants:
                    worker(profile, variant, "quality")
        campaign.update(
            state="pilots_complete"
            if args.through == "pilots"
            else "generation_finished_pending_audit",
            finished_unix=time.time(),
        )
        save(campaign_path, campaign)
        if args.through == "quality":
            subprocess.run(
                [sys.executable, str(driver / "matrix_report.py"), "--work", str(WORK)],
                check=True,
            )
    except BaseException as error:
        campaign.update(state="failed", condition=str(error), updated_unix=time.time())
        save(campaign_path, campaign)
        raise
    finally:
        assert lock.read_text().strip() == str(os.getpid())
        lock.unlink()


if __name__ == "__main__":
    main()
