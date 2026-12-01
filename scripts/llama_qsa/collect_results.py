#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Audit saved phase medians, publish a portable packet and estimate CoT cost."""

import argparse
import json
import shutil
import statistics
from pathlib import Path
from common import LAYERS, MODEL, REVISION, ROOT, WORK, save, sha

PACKET = ROOT / "docs/reproducibility/llama-eight-hip-ep"


def load(path):
    return json.loads(Path(path).read_text())


def interpolate(points, x):
    points = sorted(points)
    if x <= points[0][0]:
        return points[0][1] * x / points[0][0] if points[0][0] else points[0][1]
    for (left, a), (right, b) in zip(points, points[1:]):
        if x <= right:
            return a + (b - a) * (x - left) / (right - left)
    (left, a), (right, b) = points[-2:]
    return b + (b - a) * (x - right) / (right - left)


def estimate(summaries, runtimes, campaign):
    cohort_path = PACKET / "cohort-source-statistics.json"
    if cohort_path.exists():
        cohort = load(cohort_path)
    else:
        source = ROOT.parent / "sparse-attn/docs/reproducibility"
        resultfile = source / "common-longbench-results.json"
        promptfile = source / "common-longbench-prompt-lengths.json"
        data = load(resultfile)
        outcomes = [
            r for r in data["question_outcomes"] if r["group"] == "llama:eight:cot"
        ]
        ids = {r["id"] for r in outcomes}
        prompts = [
            r
            for r in load(promptfile)["rows"]
            if r["model"] == "llama"
            and r["mode"] == "cot"
            and r["stage"] == "reasoning"
            and r["id"] in ids
        ]
        cohort = dict(
            source_backend="MI355X; planning inputs only, no HIP-EP quality run",
            detail=data["groups"]["llama:eight:cot"],
            ids=sorted(ids),
            reasoning_prompts=prompts,
            source_files={
                p.name: sha(p)
                for p in [
                    resultfile,
                    promptfile,
                    source / "common-longbench-manifest.json",
                ]
            },
        )
        save(cohort_path, cohort)
    detail = cohort["detail"]
    prompts = cohort["reasoning_prompts"]
    expected = set(cohort["ids"])
    assert (
        len(prompts) == len(expected) == 30 and {r["id"] for r in prompts} == expected
    )
    assert (
        sum(r["native_prompt_tokens"] for r in prompts)
        == detail["all"]["lengths"]["Original"]["stages"]["reasoning"]["prompt_tokens"][
            "total"
        ]
    )
    estimates = {}
    stages = {}
    for native, remote in [("Original", "Original"), ("Eight", "Changed")]:
        prefill_points = [(0, 0)] + [
            (n, s["variants"][native]["prefill_seconds_median"])
            for n, s in summaries.items()
        ]
        # Extrapolate decode below 4K using the observed 4K per-token time.
        decode_points = [
            (0, summaries[4096]["variants"][native]["decode_seconds_median"] / 64)
        ] + [
            (n + 32, s["variants"][native]["decode_seconds_median"] / 64)
            for n, s in summaries.items()
        ]
        prefill = decode = final_prefill = final_decode = 0.0
        for bucket in [16384, 32768, 65536]:
            group = detail[f"bin:{bucket}"]["lengths"][remote]["stages"]
            these = [r for r in prompts if r["shared_bin"] == bucket]
            assert len(these) == 10
            assert (
                sum(r["native_prompt_tokens"] for r in these)
                == group["reasoning"]["prompt_tokens"]["total"]
            )
            reason = group["reasoning"]
            final = group["final"]
            prefill += sum(
                interpolate(prefill_points, r["native_prompt_tokens"]) for r in these
            )
            decode += (reason["output_tokens"]["total"] - len(these)) * interpolate(
                decode_points,
                reason["prompt_tokens"]["mean"] + reason["output_tokens"]["mean"] / 2,
            )
            final_prefill += len(these) * interpolate(
                prefill_points, final["prompt_tokens"]["mean"]
            )
            final_decode += (
                final["output_tokens"]["total"] - len(these)
            ) * interpolate(
                decode_points,
                final["prompt_tokens"]["mean"] + final["output_tokens"]["mean"] / 2,
            )
        rows = [
            json.loads(line)
            for n in summaries
            for line in (campaign / str(n) / "requests.jsonl").read_text().splitlines()
        ]
        extraction_per_token = statistics.median(
            r["greedy_argmax_seconds_64"] / 64
            for r in rows
            if r["variant"] == native and r["kind"] == "measured"
        )
        lengths = detail["all"]["lengths"][remote]["stages"]
        output_count = sum(v["output_tokens"]["total"] for v in lengths.values())
        cold = max(r["cold_load_seconds"][native] for r in runtimes.values())
        binding_per_token = statistics.median(
            r["binding_seconds"] / 130 for r in runtimes.values()
        )
        generation_overhead = (
            output_count * (extraction_per_token + binding_per_token) + 60
        )  # allowance: tokenization, cache reset and filesystem
        warmup = max(
            s["variants"][native]["prefill_seconds_median"]
            + s["variants"][native]["decode_seconds_median"]
            for n, s in summaries.items()
            if n <= 32768
        )
        total = (
            prefill
            + decode
            + final_prefill
            + final_decode
            + generation_overhead
            + cold
            + warmup
        )
        estimates[native] = dict(
            expected_seconds=total,
            expected_minutes=total / 60,
            conservative_minutes=[total * 0.75 / 60, total * 2 / 60],
            reasoning_prefill_seconds=prefill,
            reasoning_decode_seconds=decode,
            final_prefill_seconds=final_prefill,
            final_decode_seconds=final_decode,
            cold_load_seconds=cold,
            warmup_allowance_seconds=warmup,
            client_overhead_allowance_seconds=generation_overhead,
            measured_binding_seconds_per_token=binding_per_token,
            measured_argmax_seconds_per_token=extraction_per_token,
            source_output_tokens=output_count,
            source_stage_distributions=lengths,
        )
        stages[native] = lengths
    expected_seconds = sum(v["expected_seconds"] for v in estimates.values())
    maxprompt = max(r["native_prompt_tokens"] for r in prompts)
    return dict(
        state="estimate_only_quality_not_started",
        model=MODEL,
        mode="cot",
        layers=LAYERS,
        cases=30,
        model_case_evaluations=60,
        generation_stages=120,
        estimated_variants=estimates,
        paired_expected_minutes=expected_seconds / 60,
        paired_conservative_minutes=[
            expected_seconds * 0.75 / 60,
            expected_seconds * 2 / 60,
        ],
        source_files=cohort["source_files"],
        reasoning_prompts=prompts,
        native_reasoning_prompt_min=min(r["native_prompt_tokens"] for r in prompts),
        native_reasoning_prompt_max=maxprompt,
        reasoning_cap=4096,
        answer_cap=128,
        max_reasoning_reserved_tokens=maxprompt + 4096,
        capacity=65536,
        all_reasoning_cases_fit_capacity=maxprompt + 4096 <= 65536,
        final_answer_cache="Fresh prefill at past=0 with upstream document-omitting prompt; do not reuse reasoning KV. Native reset tested, quality driver/template/extractor integration still requires implementation if authorized.",
        method="Per-case native reasoning prompt interpolation on independently measured prefill wall time. Per-shared-bin actual MI355X reasoning/final output totals and final prompt means; interpolate decode seconds/token at stage mean context including half its output. Subtract first generated token already included in prefill. Separately add measured argmax and binding costs, cold session load/compile, one warmup and 60 seconds/variant other client overhead.",
        short_prompt_limit="Final prompts below 4K use linear-to-zero prefill interpolation and constant 4K decode time; their small cost is approximate.",
        uncertainty="75%-200% planning range, not a confidence interval. Fresh W4A16/FP16 trajectories and stopping lengths can differ from source MXFP4/BF16. Per-bin averages hide prompt/output covariance. Actual failures and capped outcomes must remain in denominators. Runtime estimate excludes implementation/debugging, native rebuild and model download.",
        all_caps_decode_only_scenario_minutes=60
        * (4095 + 127)
        * max(
            s["variants"][v]["decode_seconds_median"] / 64
            for s in summaries.values()
            for v in ["Original", "Eight"]
        )
        / 60,
        accuracy_run_authorized=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()
    campaign = load(args.campaign / "campaign.json")
    assert campaign["state"] == "complete"
    summaries = {}
    runtimes = {}
    PACKET.mkdir(exist_ok=True, parents=True)
    artifacts = PACKET / "raw"
    artifacts.mkdir(exist_ok=True)
    declared = artifacts / "protocol-predeclared.json"
    if not declared.exists():
        shutil.copyfile(PACKET / "protocol.json", declared)
    protocol = load(PACKET / "protocol.json")
    protocol.update(
        state="complete_audited",
        predeclared_protocol_sha256=sha(declared),
        accuracy_campaign_authorized=False,
    )
    save(PACKET / "protocol.json", protocol)
    measured_source = artifacts / "measured-source"
    measured_source.mkdir(exist_ok=True)
    for path in (args.campaign / "source").glob("*.py"):
        assert sha(path) == campaign["source_hashes"][path.name]
        shutil.copyfile(path, measured_source / (path.name + ".txt"))
    for name in ["runtime.py", "selector_assets.py", "selector_assets.json"]:
        shutil.copyfile(
            ROOT / "scripts/qsa" / name, measured_source / ("shared-" + name + ".txt")
        )
    shutil.copyfile(WORK / "build_native.py", artifacts / "build_native.py.txt")
    import gzip
    from fixture import load_timing_fixture

    _, raw_fixture, _ = load_timing_fixture()

    with gzip.GzipFile(
        filename="",
        mode="wb",
        fileobj=(artifacts / "timing-input-ids.json.gz").open("wb"),
        mtime=0,
    ) as stream:
        stream.write(raw_fixture)
    for n in [4096, 16384, 32768, 65472]:
        folder = args.campaign / str(n)
        saved = load(folder / "summary.json")
        runtime = load(folder / "runtime.json")
        assert saved["state"] == runtime["state"] == "complete"
        rows = [
            json.loads(line)
            for line in (folder / "requests.jsonl").read_text().splitlines()
        ]
        assert (
            len(rows) == 8
            and sha(folder / "requests.jsonl") == saved["raw_rows_sha256"]
        )
        for variant in ["Original", "Eight"]:
            group = [
                r for r in rows if r["variant"] == variant and r["kind"] == "measured"
            ]
            assert len(group) == 3
            assert (
                len(set(r["output_sha256"] for r in rows if r["variant"] == variant))
                == 1
            )
            for phase in ["prefill", "decode"]:
                median = statistics.median(r[phase + "_seconds"] for r in group)
                assert median == saved["variants"][variant][phase + "_seconds_median"]
        destination = artifacts / str(n)
        destination.mkdir(exist_ok=True)
        for name in [
            "requests.jsonl",
            "summary.json",
            "runtime.json",
            "input-identity.json",
        ]:
            shutil.copyfile(folder / name, destination / name)
        summaries[n] = saved
        runtimes[n] = runtime
    for name in ["campaign.json", "preflight.json"]:
        shutil.copyfile(args.campaign / name, artifacts / name)
    for name in [
        "kernel-validation.json",
        "model-validation.json",
        "guard-validation.json",
        "frozen-postrun-audit.json",
        "source-verification.json",
        "source-sync.json",
    ]:
        shutil.copyfile(WORK / name, artifacts / name)
    assert all(
        r["build_hashes"] == runtimes[4096]["build_hashes"] for r in runtimes.values()
    )
    measured_build = {
        k.replace("\\", "/"): v for k, v in runtimes[4096]["build_hashes"].items()
    }
    assert (
        load(WORK / "kernel-validation.json")["kernel_sha256"]
        == measured_build["bin/custom_kernels_gfx1151.dll"]
    )
    for mode in ["configure", "native", "install", "lit"]:
        for kind in ["command", "status"]:
            name = f"build-{mode}-{kind}.json"
            shutil.copyfile(WORK / name, artifacts / name)
    for variant in ["Original", "Eight"]:
        shutil.copyfile(
            WORK / "models" / variant / "export.json",
            artifacts / f"{variant}-export.json",
        )
    for variant, record in load(WORK / "model-validation.json")["profiles"].items():
        path = Path(record["path"])
        profile = load(path)
        events = [
            e
            for e in profile
            if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")
        ]
        assert len(events) == 15 and len({e["name"] for e in events}) == 1
        assert sha(path) == record["sha256"]
        (artifacts / "profiles").mkdir(exist_ok=True)
        shutil.copyfile(path, artifacts / "profiles" / (variant + ".json"))
        save(
            artifacts / f"{variant}-dispatch-audit.json",
            dict(
                forward_calls=15,
                ep_kernel_dispatches=len(events),
                dispatches_per_forward=1,
                source_profile_sha256=sha(path),
                cpu_fallback=False,
            ),
        )
    report = dict(
        state="complete_audited",
        model=MODEL,
        revision=REVISION,
        layers=LAYERS,
        batch=1,
        phase_aggregate="median seconds of all three measured requests; TPS=tokens/median_seconds",
        controls="fresh paired Original/Eight on same new runtime; previous OLMo/Qwen data not rerun or changed",
        shapes={str(n): s["variants"] for n, s in summaries.items()},
        accuracy_measured=False,
        source_discrepancy_resolved=False,
        source_cached_hip_training_relative_rms=0.241799548,
        measured_python_source="raw/measured-source/; byte-preserved exact timing sources. Published entrypoints additionally resolve the bundled byte-identical timing fixture; clocks and native kernels are unchanged.",
        metadata_corrections={
            "raw/model-validation.json:elapsed_seconds": "The original field measures the final independent reference call only, not total validation duration. Kept verbatim; excluded from all performance/estimate calculations."
        },
    )
    save(PACKET / "performance.json", report)
    import csv

    with (PACKET / "performance.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "model",
                "variant",
                "batch",
                "prompt_tokens",
                "decode_tokens",
                "capacity",
                "prefill_seconds_median",
                "decode_seconds_median",
                "prefill_tps",
                "decode_tps",
            ],
        )
        writer.writeheader()
        for n, s in summaries.items():
            for variant in ["Original", "Eight"]:
                row = s["variants"][variant]
                writer.writerow(
                    dict(
                        model=MODEL,
                        variant=variant,
                        batch=1,
                        prompt_tokens=n,
                        decode_tokens=64,
                        capacity=n + 64,
                        **{
                            k: row[k]
                            for k in [
                                "prefill_seconds_median",
                                "decode_seconds_median",
                                "prefill_tps",
                                "decode_tps",
                            ]
                        },
                    )
                )
    forecast = estimate(summaries, runtimes, args.campaign)
    save(PACKET / "longbench-runtime-estimate.json", forecast)
    lines = [
        "<!--\nCopyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.\nLicensed under the MIT License.\n-->",
        "# Llama Eight on HIP-EP: fresh paired B1 performance",
        "",
        f"Model `{MODEL}` at `{REVISION}`; direct ORT with custom RTN W4A16 group128, FP16 activations/KV/head, unchanged BF16 selectors at zero-based `{LAYERS}`. Selectors remain under the Llama 3.1 license. This performance snapshot at commit `953c019` preceded task accuracy; the subsequent [shared LongBench v2 CoT packet](../common-longbench-hip-ep/README.md) records the fresh paired client outcomes. No training.",
        "",
        "| Prompt + decode reserve | Original prefill TPS | Eight prefill TPS | Prefill ratio | Original decode TPS | Eight decode TPS | Decode ratio |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for n, s in summaries.items():
        a, b, r = [s["variants"][key] for key in ["Original", "Eight", "speedup"]]
        lines.append(
            f"| {n:,} +64 | {a['prefill_tps']:.2f} | {b['prefill_tps']:.2f} | {r['prefill']:.3f}x | {a['decode_tps']:.2f} | {b['decode_tps']:.2f} | {r['decode']:.3f}x |"
        )
    lines += [
        "",
        "One exact-shape warmup per variant, then three paired repetitions. Pair order alternates AB/BA/AB, with the starting variant alternating across shapes. Values use saved medians over all three requests, with 64 identical teacher-forced decode inputs and the same last-position output head. CPU-wall timers independently measure prefill and decode; runtime synchronization and dispatch overhead are included. Binding/allocation and cold load are excluded. One full-model EP dispatch per forward; no CPU fallback. Both variants retain the complete native KV cache.",
        "",
        "Fresh controls apply to this runtime; historical OLMo/Qwen builds remain preserved. AC was connected throughout and the settled preflight had no active GPU samples/competing model, CPU 4.9%. Charger wattage was not instrumented. The 64K label means 65,472 prompt tokens plus 64 reserve, capacity 65,536.",
        "",
        "## Validation and interpretation",
        "",
        "All 24 selector tensors are byte-exact; unchanged backbone nodes/constants were verified. Independent feature/ranking/selected-attention controls include incremental 137-step append, stable ties and position 65,535. Full-support logits are bit-exact between variants through position 2,051. Native vs independent Torch logits relative RMS: Original 0.001871 and Eight 0.001511 at 4K; full-vs-cached maximum 0.001815. Exact request replays and persistent KV pointers passed. Invalid transitions/positions reject and fresh-prefill recovery passes. 780 compiler tests passed, 9 unsupported; all 22 OLMo/Qwen selector/export and private-download compatibility tests passed.",
        "",
        "These destination numerical controls do not resolve the source MI355X cached HIP-versus-training discrepancy (relative RMS 0.241799548). There is no accepted long-context accuracy claim. Controlled timing does not predict task quality or natural-generation speedups.",
        "",
        "## Historical prospective shared 30-case CoT runtime",
        "",
        f"Expected runtime: **Original {forecast['estimated_variants']['Original']['expected_minutes']:.1f} min; Eight {forecast['estimated_variants']['Eight']['expected_minutes']:.1f} min; paired {forecast['paired_expected_minutes']:.1f} min**, planning range **{forecast['paired_conservative_minutes'][0]:.0f}–{forecast['paired_conservative_minutes'][1]:.0f} min**. This was the pre-campaign estimate at commit `953c019`. The later authorized campaign has its own [audited packet](../common-longbench-hip-ep/README.md).",
        "",
        f"The same 30 IDs imply 60 model-case evaluations and 120 generation stages. Native reasoning prompts span {forecast['native_reasoning_prompt_min']:,}–{forecast['native_reasoning_prompt_max']:,}; maximum prompt +4,096 reserve is {forecast['max_reasoning_reserved_tokens']:,}, within 65,536. Shared DIRECT-prompt cohort buckets are 10/10/10; actual native Llama DIRECT-prompt bins are 11/10/9. Preserve stage-native lengths separately.",
        "",
        "The estimate combines per-case native reasoning prefill lengths, actual source per-bin reasoning/final generation totals and final-prompt lengths, measured client prefill/decode curves, measured argmax, cold loads and startup allowances. It does not apply a single decode-TPS multiplier. W4A16 generation trajectories can differ from source MXFP4/BF16, including EOS/cap frequency; the range is a planning allowance, not a confidence interval. All-caps runtime can exceed this range. At this performance snapshot, the quality driver had not yet integrated the pinned templates/extractor and fresh document-omitting final-answer prefill at past=0. That integration and its qualification are recorded in the subsequent quality packet. No truncation or dropped failures. Estimate excludes implementation/debugging, build and downloads.",
        "",
        "## Inspect and reproduce",
        "",
        "- [Phase medians and ratios](performance.json), [paper CSV](performance.csv); [CoT assumptions and stage distributions](longbench-runtime-estimate.json).",
        "- Raw 8 request rows per shape, including 2 warmups: [4K](raw/4096/requests.jsonl), [16K](raw/16384/requests.jsonl), [32K](raw/32768/requests.jsonl), [65,472](raw/65472/requests.jsonl). Adjacent summary/runtime files bind raw rows, aggregation source, input IDs, official weights, selector export and binaries by SHA256.",
        "- [Campaign commands](raw/campaign.json), [power/GPU preflight](raw/preflight.json), [kernel controls](raw/kernel-validation.json), [model controls](raw/model-validation.json), [invalid-transition controls](raw/guard-validation.json), dispatch audits and exact build commands are in `raw/`.",
        "- [Artifact hash manifest](manifest.json). Complete local logs, native graph/weight exports and preserved previous binaries remain in `_local/llama-qsa/`; model weights and private selectors are not committed.",
        "",
        "```text",
        "python scripts/llama_qsa/prepare_base.py",
        "python scripts/qsa/selector_assets.py --variant llama-eight",
        "python scripts/llama_qsa/export_original.py",
        "python scripts/llama_qsa/export_eight.py",
        "# Build/install HIP-EP with the normal project instructions, then set LLAMA_QSA_INSTALL.",
        "python scripts/llama_qsa/validate_kernels.py",
        "python scripts/llama_qsa/validate_model.py",
        "python scripts/llama_qsa/validate_guards.py",
        "python scripts/llama_qsa/run_performance.py --label NEW_UNIQUE_LABEL",
        "python scripts/llama_qsa/collect_results.py --campaign _local/llama-qsa/performance/NEW_UNIQUE_LABEL",
        "python scripts/llama_qsa/audit_results.py",
        "```",
        "",
        "The official Instruct base is gated and the pinned selector repository is private; authenticate Hugging Face with suitable access. Public OLMo/Qwen assets and their default download-all workflow do not require this private package. Native Llama support is B1, gfx1151/wave32, full-prefill then contiguous single-token decode, capacity≤65,536. Rollback/continuous batching/arbitrary geometries are unsupported. See [combined PR coverage](../../design/qsa-support.md).",
        "",
    ]
    (PACKET / "README.md").write_text("\n".join(lines), encoding="utf-8")
    files = {
        str(p.relative_to(PACKET)).replace("\\", "/"): sha(p)
        for p in PACKET.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    save(
        PACKET / "manifest.json",
        dict(
            state="complete",
            files_sha256=files,
            aggregation_script="scripts/llama_qsa/collect_results.py",
            aggregation_script_sha256=sha(Path(__file__)),
        ),
    )
    print(json.dumps(report["shapes"], indent=2))
    print("Paired CoT estimate minutes", forecast["paired_expected_minutes"])


if __name__ == "__main__":
    main()
