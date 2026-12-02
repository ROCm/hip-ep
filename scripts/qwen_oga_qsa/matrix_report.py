#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Export scalar-only AMD OGA matrix evidence; aggregate all three trials."""

import argparse
import json
from pathlib import Path
import shutil
import statistics

from protocol import ROOT, PROFILES, load, save, sha, module


def performance(work, settings):
    rows, summaries = [], []
    for profile, variants in [
        ("qwen-eight", ["Original", "Eight"]),
        ("qwen-four", ["Four"]),
        ("llama-eight", ["Original", "Eight"]),
    ]:
        base = Path(settings["profiles"][profile]["work"])
        for length in [16384, 32768, 65408]:
            for variant in variants:
                measured, warmups = [], []
                for trial in range(3):
                    path = (
                        base
                        / "performance"
                        / str(length)
                        / f"{trial}-{variant}"
                        / "receipt.json"
                    )
                    receipt = load(path)
                    assert receipt["state"] == "complete"
                    assert receipt["variant"] == variant and receipt["kind"] == "perf"
                    assert receipt["identity"]["build_sha256"] == sha(
                        work / "build-proof.json"
                    )
                    for raw in receipt["rows"]:
                        assert raw["prompt_tokens"] == length
                        assert (
                            raw["generated_tokens"] == 128
                            and raw["decode_model_forwards"] == 127
                        )
                        assert (
                            abs(
                                raw["decode_tokens_per_second"] * raw["decode_seconds"]
                                - 127
                            )
                            < 1e-8
                        )
                        row = dict(
                            profile=profile,
                            model=PROFILES[profile]["model"],
                            variant=variant,
                            shape=length,
                            receipt_relative_path=path.relative_to(work).as_posix(),
                            receipt_sha256=sha(path),
                            identity=receipt["identity"],
                            **raw,
                        )
                        rows.append(row)
                        (warmups if raw["label"] == "warmup" else measured).append(row)
                assert len(measured) == 3 and len(warmups) == 1
                assert sorted(r["trial"] for r in measured) == [0, 1, 2]
                assert (
                    len({r["prompt_token_ids_sha256"] for r in measured + warmups}) == 1
                )
                assert len({r["identity"]["graph_sha256"] for r in measured}) == 1
                summary = dict(
                    profile=profile,
                    model=PROFILES[profile]["model"],
                    variant=variant,
                    prompt_tokens=length,
                    generated_tokens=128,
                    measured_requests=3,
                    warmups=1,
                    aggregation="Median over all three measured requests; warmup excluded; no outlier removal",
                    prompt_token_ids_sha256=measured[0]["prompt_token_ids_sha256"],
                )
                for key in [
                    "prefill_seconds",
                    "ttft_seconds",
                    "ttft_inference_phases_seconds",
                    "decode_seconds",
                    "decode_tokens_per_second",
                    "peak_tracked_bytes",
                    "phase_peak_tracked_bytes",
                    "generator_setup_peak_bytes",
                ]:
                    summary[key] = statistics.median(r[key] for r in measured)
                summary["prefill_tokens_per_second"] = (
                    length / summary["prefill_seconds"]
                )
                summaries.append(summary)
    assert len(rows) == 60 and sum(r["label"] != "warmup" for r in rows) == 45
    comparisons = []
    for profile, spec in PROFILES.items():
        original_profile = "qwen-eight" if spec["model"] == "qwen" else profile
        for length in [16384, 32768, 65408]:
            original = next(
                r
                for r in summaries
                if r["profile"] == original_profile
                and r["variant"] == "Original"
                and r["prompt_tokens"] == length
            )
            changed = next(
                r
                for r in summaries
                if r["profile"] == profile
                and r["variant"] == spec["variant"]
                and r["prompt_tokens"] == length
            )
            assert (
                original["prompt_token_ids_sha256"]
                == changed["prompt_token_ids_sha256"]
            )
            comparisons.append(
                dict(
                    profile=profile,
                    prompt_tokens=length,
                    Original=original,
                    Changed=changed,
                    prefill_speedup=original["prefill_seconds"]
                    / changed["prefill_seconds"],
                    decode_speedup=changed["decode_tokens_per_second"]
                    / original["decode_tokens_per_second"],
                    original_shared_with=["qwen-four", "qwen-eight"]
                    if spec["model"] == "qwen"
                    else [profile],
                    comparison_scope="Same current-main runtime, unchanged AMD Original, balanced serial trial order; Qwen Original executed once",
                )
            )
    return dict(
        state="complete_audited_performance",
        build_sha256=sha(work / "build-proof.json"),
        raw_rows=rows,
        summaries=summaries,
        comparisons=comparisons,
    )


def quality(work, settings):
    result = {}
    sealed_module = module(
        ROOT / "scripts/longbench_hip/protocol.py", "matrix_sealed_audit"
    )
    sealed, extract = sealed_module.validate_inputs()
    ids = sealed["question_ids"]
    for profile, spec in PROFILES.items():
        base = Path(settings["profiles"][profile]["work"])
        original_base = (
            Path(settings["profiles"]["qwen-eight"]["work"])
            if spec["model"] == "qwen"
            else base
        )
        release = load(Path(settings["profiles"][profile]["models"]) / "export.json")
        outcomes, stages = [], []
        gold = {
            row["id"]: row["answer"]
            for row in sealed_module.items(spec["model"], "test")
        }
        native_inputs = {
            row["id"]: row
            for row in load(base / "input-qualification.json")["records"]
            if row["phase"] == "test"
        }
        for question_id in ids:
            arms = {}
            for variant, directory in [
                ("Original", original_base),
                (spec["variant"], base),
            ]:
                folder = directory / "results" / variant / "test" / question_id
                run = load(directory / "quality" / variant / "receipt.json")
                assert run["state"] == "complete" and len(run["rows"]) == 30
                assert {r["id"] for r in run["rows"]} == set(ids)
                assert run["identity"]["build_sha256"] == sha(work / "build-proof.json")
                case = load(folder / "case.json")
                assert case["identity_sha256"] == run["identity_sha256"]
                assert (
                    case["native_prompt_tokens"]
                    == native_inputs[question_id]["native_prompt_tokens"]
                )
                assert (
                    case["prompt_sha256"]
                    == native_inputs[question_id]["native_prompt_sha256"]
                )
                eos = set(load(directory / "input-qualification.json")["eos_token_ids"])
                assert case["state"] == "complete" and case["id"] == question_id
                arm = {}
                for stage, cap in [("reasoning", 4096), ("final", 128)]:
                    path = folder / (stage + ".json")
                    row = load(path)
                    assert case["stage_sha256"][stage] == sha(path)
                    assert row["state"] == "complete" and row["max_new_tokens"] == cap
                    assert row["stopped_on_eos"] != row["hit_token_cap"]
                    assert 0 < row["output_tokens"] <= cap
                    assert row["fresh_generator"] and row["finite_sampled_logits"]
                    assert row["identity_sha256"] == case["identity_sha256"]
                    assert len(row["output_token_ids"]) == row["output_tokens"]
                    assert all(
                        0 <= token < spec["vocab"] for token in row["output_token_ids"]
                    )
                    assert not set(row["output_token_ids"][:-1]) & eos
                    assert row["stopped_on_eos"] == (row["output_token_ids"][-1] in eos)
                    assert row["hit_token_cap"] == (
                        row["output_tokens"] == cap and not row["stopped_on_eos"]
                    )
                    assert row["prompt_tokens"] + cap <= row["capacity"]
                    assert row["decode_model_forwards"] == row["output_tokens"] - 1
                    pruning = max(0, row["prompt_tokens"] - 2052) + sum(
                        row["prompt_tokens"] + i - 1 >= 2052
                        for i in range(1, row["output_tokens"])
                    )
                    assert row["dispatch_counts"]["pruned_query_rows"] == (
                        0 if variant == "Original" else pruning * len(spec["layers"])
                    )
                    if stage == "final":
                        prediction = extract(row["text"].strip())
                        assert (
                            case["prediction"] == prediction
                            and case["gold"] == gold[question_id]
                        )
                        assert case["correct"] == (prediction == gold[question_id])
                    # No text, input IDs or generated tokens enter the packet.
                    scalar = {
                        k: v
                        for k, v in row.items()
                        if k not in ["text", "output_token_ids"]
                    }
                    scalar.update(profile=profile, local_raw_sha256=sha(path))
                    stages.append(scalar)
                    arm[stage] = scalar
                arms[variant] = dict(case=case, stages=arm)
            before, after = arms["Original"]["case"], arms[spec["variant"]]["case"]
            assert before["prompt_sha256"] == after["prompt_sha256"]
            assert before["native_prompt_tokens"] == after["native_prompt_tokens"]
            outcomes.append(
                dict(
                    id=question_id,
                    Original_correct=before["correct"],
                    Changed_correct=after["correct"],
                    native_prompt_tokens=before["native_prompt_tokens"],
                    prompt_sha256=before["prompt_sha256"],
                    shared_bin=before["shared_bin"],
                    source_prompt_sha256=native_inputs[question_id][
                        "source_prompt_sha256"
                    ],
                    source_wrapper_equal_native=native_inputs[question_id][
                        "source_wrapper_equal_native"
                    ],
                    Original_prediction=before["prediction"],
                    Changed_prediction=after["prediction"],
                    Original_final_cap=arms["Original"]["stages"]["final"][
                        "hit_token_cap"
                    ],
                    Changed_final_cap=arms[spec["variant"]]["stages"]["final"][
                        "hit_token_cap"
                    ],
                )
            )
        assert len(outcomes) == 30 and len(stages) == 120
        result[profile] = dict(
            state="complete_audited",
            execution_stack="native_oga_amd_release",
            released_model=release["model"],
            release_revision=release["revision"],
            prompt_contract="Same sealed question/document bodies and IDs; preserve released native templates/tokenization and record differences from source runtime",
            native_prompt_metadata_sha256=sha(base / "input-qualification.json"),
            model="meta-llama/Llama-3.1-8B-Instruct"
            if spec["model"] == "llama"
            else "Qwen/Qwen3.8-27B",
            mode="cot",
            layers=spec["layers"],
            build_sha256=sha(work / "build-proof.json"),
            Original_correct=sum(r["Original_correct"] for r in outcomes),
            Changed_correct=sum(r["Changed_correct"] for r in outcomes),
            losses=sum(
                r["Original_correct"] and not r["Changed_correct"] for r in outcomes
            ),
            gains=sum(
                not r["Original_correct"] and r["Changed_correct"] for r in outcomes
            ),
            question_outcomes=outcomes,
            stages=stages,
            context_bucket_scope="shared_bin is cohort membership, native_prompt_tokens is actual native reasoning input; do not conflate them",
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--performance-only", action="store_true")
    args = parser.parse_args()
    settings = load(args.work / "matrix.json")
    packet = ROOT / "docs/reproducibility/amd-oga-qsa-matrix"
    packet.mkdir(parents=True, exist_ok=True)
    perf = performance(args.work, settings)
    save(packet / "performance.json", perf)
    shutil.copyfile(args.work / "build-proof.json", packet / "build-proof.json")
    # Portable scalar evidence only: no model files, prompt bodies, token IDs
    # or generations. Keep the original per-request receipts beside aggregates.
    for name in [
        "main-alignment.json",
        "llvm-dependency.json",
        "oga-dependency.json",
        "ort-dependency.json",
        "therock-dependency.json",
        "input-preparation-complete.json",
        "cpu-final-tests.json",
    ]:
        source = args.work / name
        if source.exists():
            shutil.copyfile(source, packet / name)
    for profile, spec in settings["profiles"].items():
        base = Path(spec["work"])
        for source in (base / "performance").glob("*/*/*.json"):
            assert source.name in ["receipt.json", "engine.json"]
            destination = packet / "raw" / profile / source.relative_to(base)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        for source in (base / "qualification").glob("*/*.json"):
            if source.name not in ["qualification.json", "engine.json", "receipt.json"]:
                continue
            destination = packet / "raw" / profile / source.relative_to(base)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
    source_directory = packet / "source"
    source_directory.mkdir(exist_ok=True)
    for source in Path(__file__).parent.glob("*.py"):
        shutil.copyfile(source, source_directory / source.name)
    for profile, spec in settings["profiles"].items():
        destination = packet / profile
        destination.mkdir(exist_ok=True)
        shutil.copyfile(
            Path(spec["work"]) / "protocol.json", destination / "protocol.json"
        )
        for name in [
            "input-qualification.json",
            "append-validation.json",
            "qualification/summary.json",
        ]:
            shutil.copyfile(Path(spec["work"]) / name, destination / Path(name).name)
        shutil.copyfile(
            Path(spec["models"]) / "export.json", destination / "export.json"
        )
    lines = [
        "# AMD-export native OGA QSA matrix",
        "",
        "Fresh same-build B1 controls. OLMo 3–7B is skipped because no matching AMD export is available.",
        "",
        "| Configuration | Input | Original prefill s | QSA prefill s | Original decode TPS | QSA decode TPS |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in perf["comparisons"]:
        a, b = r["Original"], r["Changed"]
        lines.append(
            f"| {r['profile']} | {r['prompt_tokens']} | {a['prefill_seconds']:.3f} | {b['prefill_seconds']:.3f} | {a['decode_tokens_per_second']:.3f} | {b['decode_tokens_per_second']:.3f} |"
        )
    lines += [
        "",
        "All entries aggregate all three measured requests, with one exact-shape warmup excluded. Raw rows and aggregation are in `performance.json`. The Qwen Original is shared between Four and Eight under exact build/graph/input identity. Timers are synchronized CPU wall phases; 128 emissions imply 127 logical decode forwards. Allocation memory is a scoped requested-byte counter, not physical GPU residency.",
        "",
        "Source/main/dependencies and loaded binary hashes are retained in `build-proof.json` and per-run receipts. Earlier measurements use different runtimes and remain historical.",
    ]
    if not args.performance_only:
        for profile, report in quality(args.work, settings).items():
            save(packet / profile / "quality.json", report)
            lines += [
                "",
                f"{profile}: Original {report['Original_correct']}/30, QSA {report['Changed_correct']}/30; losses {report['losses']}, gains {report['gains']}.",
            ]
    else:
        lines += [
            "",
            "New-build LongBench v2 is pending. No accuracy conclusion follows from these timings.",
        ]
    lines += [
        "",
        "Llama transfer retains the unresolved source cached-runtime logit discrepancy as a limitation. Its selector RoPE tables are a lossless FP16-to-FP32 promotion of the AMD release's native table prefix; ordinary attention tables and learned backbone constants remain unchanged.",
        "",
    ]
    (packet / "README.md").write_text("\n".join(lines), encoding="utf-8")
    save(
        packet / "manifest.json",
        dict(
            state="performance_complete_quality_pending"
            if args.performance_only
            else "complete_audited",
            files={
                p.relative_to(packet).as_posix(): sha(p)
                for p in packet.rglob("*")
                if p.is_file() and p.name != "manifest.json"
            },
            report_source_sha256=sha(__file__),
        ),
    )
    print(
        json.dumps(
            dict(
                packet=str(packet),
                state="performance_complete"
                if args.performance_only
                else "complete_audited",
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
