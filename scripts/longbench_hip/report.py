#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Audit native CoT results and export scalar-only portable paper evidence."""

import argparse
import hashlib
import json
import random
import shutil
import statistics
import struct
from pathlib import Path
from protocol import (
    ROOT,
    WORK,
    PACKET,
    items,
    layout,
    load,
    save,
    sha,
    text_sha,
    final_prompt,
    validate_inputs,
)


def bucket(n):
    return 16384 if n <= 16384 else 32768 if n <= 32768 else 65536


def score(outcomes):
    n = len(outcomes)
    if not n:
        return dict(cases=0)
    a = sum(r["Original_correct"] for r in outcomes)
    b = sum(r["Changed_correct"] for r in outcomes)
    lost = sum(r["Original_correct"] and not r["Changed_correct"] for r in outcomes)
    gained = sum(r["Changed_correct"] and not r["Original_correct"] for r in outcomes)
    rng = random.Random(42)
    deltas = [int(r["Changed_correct"]) - int(r["Original_correct"]) for r in outcomes]
    draws = sorted(100 * sum(rng.choices(deltas, k=n)) / n for _ in range(10000))
    return dict(
        cases=n,
        Original=a,
        Changed=b,
        Original_percent=100 * a / n,
        Changed_percent=100 * b / n,
        delta_pp=100 * (b - a) / n,
        original_only_lost=lost,
        qsa_only_gained=gained,
        both_correct=a - lost,
        both_wrong=n - a - gained,
        paired_bootstrap_95pp=[draws[249], draws[9749]],
        interval_method="10000 paired percentile bootstrap draws; seed42; exploratory; no multiplicity adjustment",
    )


def scalar(stage):
    return {k: v for k, v in stage.items() if k not in ["tokens", "text"]} | dict(
        output_text_sha256=text_sha(stage["text"]),
        output_token_ids_sha256=hashlib.sha256(
            struct.pack("<" + "q" * len(stage["tokens"]), *stage["tokens"])
        ).hexdigest(),
    )


def pilot_estimate(model):
    cfg, _ = validate_inputs()
    est = {}
    for variant in ["Original", "Changed"]:
        proof = WORK / "qualification" / model / (variant + ".json")
        if not proof.exists():
            return None
        rows = []
        for item in items(model, "pilot"):
            folder = WORK / "results" / model / variant / "pilot" / item["id"]
            if not (folder / "case.json").exists():
                return None
            rows.append(
                {
                    stage: load(folder / (stage + ".json"))
                    for stage in ["reasoning", "final"]
                }
            )
        observed = load(proof)["capacity"]
        prefill_points = (
            [(0, 0)]
            + [
                (r["reasoning"]["prompt_tokens"], r["reasoning"]["prefill_seconds"])
                for r in rows
            ]
            + [(observed["prompt_tokens"], observed["prefill_seconds"])]
        )
        prefill_points = sorted(prefill_points)

        def prefill(n):
            for (x, a), (y, b) in zip(prefill_points, prefill_points[1:]):
                if n <= y:
                    return a + (b - a) * (n - x) / (y - x)
            return prefill_points[-1][1] * n / prefill_points[-1][0]

        reasoning_prefill = sum(
            prefill(i["prompt_tokens"]["reasoning"]) for i in items(model, "test")
        )
        reasoning_decode = 0
        for item in items(model, "test"):
            local = [
                r["reasoning"]
                for r in rows
                if bucket(r["reasoning"]["prompt_tokens"])
                == bucket(item["prompt_tokens"]["reasoning"])
            ] or [r["reasoning"] for r in rows]
            mean_output = statistics.mean(r["completion_tokens"] for r in local)
            cost = statistics.median(
                r["decode_seconds"] / (r["completion_tokens"] - 1)
                for r in local
                if r["completion_tokens"] > 1
            )
            reasoning_decode += max(0, mean_output - 1) * cost
        final_cost = 30 * statistics.mean(r["final"]["total_seconds"] for r in rows)
        # New resident sessions for scored work plus tokenizer/hash/audit overhead.
        overhead = 60
        total = reasoning_prefill + reasoning_decode + final_cost + overhead
        est[variant] = dict(
            expected_minutes=total / 60,
            reasoning_prefill_seconds=reasoning_prefill,
            reasoning_decode_seconds=reasoning_decode,
            final_stage_seconds=final_cost,
            load_hash_and_audit_allowance_seconds=overhead,
            pilot_reasoning_outputs=[r["reasoning"]["completion_tokens"] for r in rows],
            pilot_final_outputs=[r["final"]["completion_tokens"] for r in rows],
        )
    minutes = sum(r["expected_minutes"] for r in est.values())
    return dict(
        state="pilot_based_estimate",
        model=model,
        variants=est,
        paired_expected_minutes=minutes,
        planning_range_minutes=[0.75 * minutes, 2 * minutes],
        method="Per-case sealed native test prompt interpolation over native pilot/max-capacity prefill times. Within native context buckets, actual pilot output means and per-token decode wall costs. Final stage uses actual pilot full-stage mean. Excludes already completed driver/pilot prep. This is a planning range, not a confidence interval; capped/degenerated trajectories can exceed it.",
    )


def audit_model(model, campaign):
    cfg, extract = validate_inputs()
    state = campaign.get("models", {}).get(model, {})
    missing = [
        i
        for i in cfg["question_ids"]
        if not all(
            (WORK / "results" / model / v / "test" / i / "case.json").exists()
            for v in ["Original", "Changed"]
        )
    ]
    if missing or state.get("state") != "generation_complete_pending_audit":
        return dict(
            state="pending"
            if not state
            else "running"
            if state.get("state") != "blocked_or_failed"
            else "blocked_or_failed",
            model=cfg["models"][model]["name"],
            mode="cot",
            layers=cfg["models"][model]["layers"],
            completed_pairs=30 - len(missing),
            completed_cases_by_variant={
                v: sum(
                    (WORK / "results" / model / v / "test" / i / "case.json").exists()
                    for i in cfg["question_ids"]
                )
                for v in ["Original", "Changed"]
            },
            expected_pairs=30,
            missing_ids=missing,
            condition=state.get("condition"),
            question_outcomes=[],
        )
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        layout(model, "Original")["tokenizer"],
        local_files_only=True,
        trust_remote_code=False,
    )
    assert (
        text_sha(tok.chat_template or "")
        == cfg["models"][model]["tokenizer_chat_template_sha256"]
    )
    identities = {
        v: load(WORK / "identities" / model / (v + ".json"))
        for v in ["Original", "Changed"]
    }
    assert (
        identities["Original"]["binary_sha256"]
        == identities["Changed"]["binary_sha256"]
    )
    assert (
        identities["Original"]["source_sha256"]
        == identities["Changed"]["source_sha256"]
    )
    identity_hash = {
        v: text_sha(json.dumps(z, sort_keys=True)) for v, z in identities.items()
    }
    common = set(identities["Original"]["artifacts_sha256"]) & set(
        identities["Changed"]["artifacts_sha256"]
    ) - {"qsa.selectors.bin"}
    assert common and all(
        identities["Original"]["artifacts_sha256"][p]
        == identities["Changed"]["artifacts_sha256"][p]
        for p in common
    )
    inputs = load(WORK / "input-qualification.json")
    outcomes = []
    scalars = []
    files = {}
    for variant in ["Original", "Changed"]:
        assert (
            load(WORK / "qualification" / model / (variant + ".json"))["state"]
            == "passed"
        )
        for item in items(model, "test"):
            folder = WORK / "results" / model / variant / "test" / item["id"]
            case = load(folder / "case.json")
            assert (
                case["id"] == item["id"]
                and case["model"] == model
                and case["variant"] == variant
                and case["phase"] == "test"
            )
            stages = {s: load(folder / (s + ".json")) for s in ["reasoning", "final"]}
            assert case["identity_sha256"] == identity_hash[variant]
            assert case["gold"] == item["answer"] and case["shared_bin"] == item["bin"]
            for stage, limit in [("reasoning", 4096), ("final", 128)]:
                result = stages[stage]
                assert (
                    result["case_id"],
                    result["model"],
                    result["variant"],
                    result["phase"],
                    result["stage"],
                ) == (item["id"], model, variant, "test", stage)
                prompt = (
                    item["prompts"]["reasoning"]
                    if stage == "reasoning"
                    else final_prompt(model, tok, item, stages["reasoning"]["text"])
                )
                ids = tok.encode(prompt, add_special_tokens=False)
                assert result["identity_sha256"] == identity_hash[variant]
                assert result["prompt_sha256"] == text_sha(prompt) and result[
                    "prompt_tokens"
                ] == len(ids)
                assert (
                    result["input_token_ids_sha256"]
                    == hashlib.sha256(
                        struct.pack("<" + "q" * len(ids), *ids)
                    ).hexdigest()
                )
                assert (
                    result["max_new_tokens"] == limit
                    and not result["context_budget_reduced"]
                )
                assert result["text"] == tok.decode(
                    result["tokens"],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                assert (
                    1 <= len(result["tokens"]) == result["completion_tokens"] <= limit
                )
                assert result["stopped_on_eos"] == (
                    result["tokens"][-1] in result["eos_token_ids"]
                )
                assert not any(
                    t in result["eos_token_ids"] for t in result["tokens"][:-1]
                )
                assert result["hit_token_cap"] == (
                    len(result["tokens"]) == limit and not result["stopped_on_eos"]
                )
                assert result["stopped_on_eos"] or result["hit_token_cap"]
                assert (
                    len(ids) + limit <= result["capacity"]
                    and result["finite"]
                    and result["cache_pointers_unchanged"]
                )
                threshold = layout(model, variant)["threshold"]
                assert result["pruning_active"] == (
                    variant == "Changed"
                    and len(ids) + len(result["tokens"]) - 1 > threshold
                )
                assert case["stage_sha256"][stage] == sha(folder / (stage + ".json"))
                files[
                    str((folder / (stage + ".json")).relative_to(ROOT)).replace(
                        "\\", "/"
                    )
                ] = sha(folder / (stage + ".json"))
                scalars.append(scalar(result))
            expected = next(
                r
                for r in inputs["rows"]
                if r["model"] == model
                and r["phase"] == "test"
                and r["id"] == item["id"]
            )
            assert (
                stages["reasoning"]["prompt_tokens"] == expected["native_prompt_tokens"]
                and stages["reasoning"]["prompt_sha256"] == expected["prompt_sha256"]
            )
            prediction = extract(stages["final"]["text"].strip())
            assert case["prediction"] == prediction and case["correct"] == (
                prediction == item["answer"]
            )
            files[str((folder / "case.json").relative_to(ROOT)).replace("\\", "/")] = (
                sha(folder / "case.json")
            )
    for item in items(model, "test"):
        pair = {
            v: load(WORK / "results" / model / v / "test" / item["id"] / "case.json")
            for v in ["Original", "Changed"]
        }
        outcomes.append(
            dict(
                id=item["id"],
                Original_correct=pair["Original"]["correct"],
                Changed_correct=pair["Changed"]["correct"],
                Original_final_parse_status="parsed"
                if pair["Original"]["prediction"] is not None
                else "unparseable",
                Changed_final_parse_status="parsed"
                if pair["Changed"]["prediction"] is not None
                else "unparseable",
                native_prompt_tokens=item["prompt_tokens"]["reasoning"],
                prompt_sha256=item["prompt_sha256"]["reasoning"],
                native_direct_prompt_tokens=item["prompt_tokens"]["direct"],
                native_reasoning_bucket=bucket(item["prompt_tokens"]["reasoning"]),
                native_direct_bucket=bucket(item["prompt_tokens"]["direct"]),
                shared_bucket=item["bin"],
                domain=item["domain"],
                difficulty=item["difficulty"],
                outcome="lost"
                if pair["Original"]["correct"] and not pair["Changed"]["correct"]
                else "gained"
                if pair["Changed"]["correct"] and not pair["Original"]["correct"]
                else "both_correct"
                if pair["Original"]["correct"]
                else "both_wrong",
            )
        )
    assert len(outcomes) == 30 and {r["id"] for r in outcomes} == set(
        cfg["question_ids"]
    )
    report = dict(
        state="complete_audited",
        backend="Strix Halo / hip-ep / direct ORT / custom RTN W4A16",
        execution_stack="direct_ort_custom_rtn",
        native_oga_measured=False,
        amd_released_quantized_backbone=False,
        model=cfg["models"][model]["name"],
        model_key=model,
        mode="cot",
        layers=cfg["models"][model]["layers"],
        question_outcomes=outcomes,
        scores=score(outcomes),
        final_parse_counts={
            variant: {
                status: sum(
                    r[variant + "_final_parse_status"] == status for r in outcomes
                )
                for status in ["parsed", "unparseable"]
            }
            for variant in ["Original", "Changed"]
        },
        native_reasoning_buckets={
            str(b): score([r for r in outcomes if r["native_reasoning_bucket"] == b])
            for b in [16384, 32768, 65536]
        },
        native_direct_buckets={
            str(b): score([r for r in outcomes if r["native_direct_bucket"] == b])
            for b in [16384, 32768, 65536]
        },
        shared_buckets={
            str(b): score([r for r in outcomes if r["shared_bucket"] == b])
            for b in [16384, 32768, 65536]
        },
        generation_stages=120,
        generation_summary={
            variant: {
                stage: dict(
                    cases=len(group),
                    prompt_tokens_total=sum(r["prompt_tokens"] for r in group),
                    completion_tokens_total=sum(r["completion_tokens"] for r in group),
                    native_eos_stops=sum(r["stopped_on_eos"] for r in group),
                    token_caps=sum(r["hit_token_cap"] for r in group),
                    pruning_active_stages=sum(r["pruning_active"] for r in group),
                )
                for stage in ["reasoning", "final"]
                for group in [
                    [
                        r
                        for r in scalars
                        if r["variant"] == variant and r["stage"] == stage
                    ]
                ]
            }
            for variant in ["Original", "Changed"]
        },
        stages=scalars,
        identities=identities,
        runs=[
            dict(
                phase=a["phase"],
                variant=a["variant"],
                command=a["command"],
                state=a["state"],
                elapsed_seconds=a["elapsed_seconds"],
                minimum_available_ram_bytes=a["minimum_available_ram_bytes"],
                preflight=load(a["preflight"]),
                runtime=load(Path(a["attempt"]) / "runtime.json"),
                status=a["status"],
            )
            for a in state["attempts"]
            if a["state"] == "complete"
        ],
        raw_local_file_sha256=files,
        realized_seconds={
            "scored_worker_elapsed": sum(
                a["elapsed_seconds"]
                for a in state["attempts"]
                if a["phase"] == "test" and a["state"] == "complete"
            ),
            "pilot_worker_elapsed": sum(
                a["elapsed_seconds"]
                for a in state["attempts"]
                if a["phase"] == "pilot" and a["state"] == "complete"
            ),
            "scored_generation": sum(r["total_seconds"] for r in scalars),
        },
        source_manifest_sha256=cfg["source_manifest_sha256"],
        source_token_qualification_sha256=sha(WORK / "source-token-qualification.json"),
        native_kv_cache="Fresh logical cache at past=0 for every question/stage; same allocated buffers. Native long-to-short exact reset and excluded-pilot replays qualified before scoring.",
        limits=[
            "Shared 30-question subset, not official full LongBench v2 or general-agent accuracy.",
            "Source MI355X Llama cached HIP/training-runtime logit discrepancy remains unresolved.",
            "W4A16 destination precision differs from source MXFP4/BF16 or BF16; compare each backend against its own Original.",
            "Natural generation durations include driver checks and durable progress; no controlled speed claim.",
            "CPU-only preparation/build for the separate AMD-release OGA integration overlapped late Qwen runs; Qwen wall times include that background CPU load.",
        ],
    )
    save(PACKET / (model + "-stage-scalars.json"), scalars)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["llama", "olmo", "qwen"])
    parser.add_argument(
        "--reaudit",
        action="store_true",
        help="Recheck completed models against local raw stages and identities.",
    )
    args = parser.parse_args()
    cfg, _ = validate_inputs()
    campaign = load(WORK / "campaign.json")
    PACKET.mkdir(parents=True, exist_ok=True)
    save(
        PACKET / "campaign-receipt.json",
        {
            k: campaign[k]
            for k in [
                "state",
                "started_unix",
                "finished_unix",
                "source_hashes",
                "protocol_sha256",
                "minimum_available_ram_bytes",
                "execution",
            ]
            if k in campaign
        },
    )
    shutil.copyfile(WORK / "protocol.json", PACKET / "protocol.json")
    shutil.copyfile(
        WORK / "input-qualification.json", PACKET / "input-qualification.json"
    )
    shutil.copyfile(
        WORK / "source-token-qualification.json",
        PACKET / "source-token-qualification.json",
    )
    source = PACKET / "driver-source"
    source.mkdir(exist_ok=True)
    for p in (WORK / "driver-source").glob("*.py"):
        shutil.copyfile(p, source / (p.name + ".txt"))
    reports = {}
    for model in args.models:
        previous = PACKET / (model + "-results.json")
        if (
            not args.reaudit
            and previous.exists()
            and load(previous)["state"] == "complete_audited"
        ):
            report = load(previous)
        else:
            report = audit_model(model, campaign)
            save(previous, report)
        reports[model] = report
        estimate = pilot_estimate(model)
        if estimate:
            save(PACKET / (model + "-pilot-runtime-estimate.json"), estimate)
            pilots = []
            for variant in ["Original", "Changed"]:
                proof = WORK / "qualification" / model / (variant + ".json")
                shutil.copyfile(
                    proof, PACKET / (model + "-" + variant + "-qualification.json")
                )
                for item in items(model, "pilot"):
                    for stage in ["reasoning", "final"]:
                        pilots.append(
                            scalar(
                                load(
                                    WORK
                                    / "results"
                                    / model
                                    / variant
                                    / "pilot"
                                    / item["id"]
                                    / (stage + ".json")
                                )
                            )
                        )
            save(PACKET / (model + "-pilot-stage-scalars.json"), pilots)
        print(model, report["state"], report.get("scores", {}), flush=True)
    all_reports = {
        m: load(PACKET / (m + "-results.json"))
        for m in cfg["execution_order"]
        if (PACKET / (m + "-results.json")).exists()
    }
    complete = len(all_reports) == 3 and all(
        r["state"] == "complete_audited" for r in all_reports.values()
    )
    packet_state = (
        "complete_audited"
        if complete
        else "finished_with_missing_outcomes"
        if campaign["state"] == "generation_finished_pending_audit"
        else "partial_or_running"
    )
    save(
        PACKET / "status.json",
        dict(
            state=packet_state,
            models={
                m: {
                    k: v
                    for k, v in r.items()
                    if k
                    in [
                        "state",
                        "scores",
                        "completed_pairs",
                        "completed_cases_by_variant",
                        "missing_ids",
                        "condition",
                    ]
                }
                for m, r in all_reports.items()
            },
            campaign_state=campaign["state"],
        ),
    )
    lines = [
        "<!--\nCopyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.\nLicensed under the MIT License.\n-->",
        "# Shared LongBench v2 CoT: direct ORT / custom RTN on HIP-EP",
        "",
        "These measurements use direct ORT sessions and custom RTN W4A16 exports, not native OGA or the AMD released quantized backbone. The separate AMD-release/OGA integration is tracked in [its design and status](../../design/qwen-qsa-native-oga.md). Historical results remain valid for this stack.",
        "",
        "B1, fresh native Original versus Llama Eight, OLMo Four and Qwen Eight; same 30 scored IDs as the sealed MI355X shared cohort. Greedy/native EOS, 4096 reasoning and 128 final caps, no truncation. Six excluded pilots per variant qualify capacity, tokenization, cache reset, EOS/scorer and prefix replay before scoring. One resident variant at a time; unchanged 4 GiB available-RAM guard and AC requirement.",
        "",
        "| Model | State | Original | QSA | Lost / gained |",
        "|---|---|---:|---:|---:|",
    ]
    for model in cfg["execution_order"]:
        r = all_reports.get(model, {"state": "pending"})
        s = r.get("scores")
        lines.append(
            f"| {model} | {r['state']} | {str(s['Original']) + '/30' if s else 'unmeasured'} | {str(s['Changed']) + '/30' if s else 'unmeasured'} | {str(s['original_only_lost']) + ' / ' + str(s['qsa_only_gained']) if s else '—'} |"
        )
    for model, r in all_reports.items():
        if r["state"] != "complete_audited":
            continue
        lines += [
            "",
            f"## {model}: native reasoning contexts",
            "",
            "These bins use actual native reasoning prompts, independently of the shared cohort labels. Scores are descriptive; small bucket counts do not establish a context-dependent effect.",
            "",
            "| Native reasoning prompt | Cases | Original | QSA | Lost / gained |",
            "|---|---:|---:|---:|---:|",
        ]
        for upper, label in [
            (16384, "≤16,384"),
            (32768, "16,385–32,768"),
            (65536, "32,769–65,536"),
        ]:
            s = r["native_reasoning_buckets"][str(upper)]
            lines.append(
                f"| {label} | {s['cases']} | {s.get('Original', 0)} | {s.get('Changed', 0)} | {s.get('original_only_lost', 0)} / {s.get('qsa_only_gained', 0)} |"
            )
        timing = r["realized_seconds"]
        lines += [
            "",
            f"Scored worker time: {timing['scored_worker_elapsed'] / 60:.1f} min; excluded pilot worker time: {timing['pilot_worker_elapsed'] / 60:.1f} min. Includes startup, checks and durable writes within workers; excludes earlier driver preparation and between-worker preflights. Natural trajectories differ, so this is not a controlled throughput comparison.",
            "",
            "| Variant / stage | Output tokens | Native EOS stops | Token caps | Pruning-active stages |",
            "|---|---:|---:|---:|---:|",
        ]
        for variant, stages in r.get("generation_summary", {}).items():
            for stage, s in stages.items():
                lines.append(
                    f"| {variant} / {stage} | {s['completion_tokens_total']} | {s['native_eos_stops']} | {s['token_caps']} | {s['pruning_active_stages']} |"
                )
        if "final_parse_counts" in r:
            counts = r["final_parse_counts"]
            lines += [
                "",
                f"Unparseable final answers: Original {counts['Original']['unparseable']}/30; QSA {counts['Changed']['unparseable']}/30. These remain scored outcomes.",
            ]
    lines += [
        "",
        "Only `complete_audited` model exports contain audited paired outcomes. Software/capacity failures remain missing outcomes, never incorrect answers. Capped and unparseable completed answers remain in denominators.",
        "",
        "- Per-model exports: `llama-results.json`, `olmo-results.json`, `qwen-results.json`. Exactly 30 question outcomes are emitted only after full variant integrity checks and both 30-case scored runs. Each exports the paper-compatible `model`, `mode`, `layers`, `question_outcomes`, exact reasoning prompt hashes/native lengths and paired correctness.",
        "- `*-stage-scalars.json` retains actual stage input/output counts, EOS/cap state, pruning exposure, output hashes, phase wall time and identities. Raw text/token generations and dataset/tokenizer payloads stay only in `_local/common-longbench/`, outside Git.",
        "- Shared buckets use cross-model maximum native DIRECT lengths (10/10/10). Native reasoning and native DIRECT buckets are reported separately. Do not substitute shared labels for stage-native context lengths.",
        "- `*-pilot-runtime-estimate.json` uses measured native pilot prefills, context-specific decode costs and natural pilot outputs. These are planning estimates, not confidence intervals or a speed benchmark.",
        "- CPU-only preparation/build for the separate AMD-release OGA integration overlapped late Qwen runs. Qwen wall times include that background CPU load; no additional GPU job was scheduled.",
        "",
        "The tokenizer configuration version used for the sealed source cohort is pinned separately from backbone weights. Every one of 108 pilot/scored reasoning prompt token sequences was checked against source CPU tokenization; the official Instruct W4A16 Llama weights remain unchanged. Every final prompt uses that variant's reasoning and the upstream document-omitting answer template, with a fresh logical cache at past=0.",
        "",
        "Source MI355X Llama cached HIP-versus-training-runtime discrepancy remains unresolved. Destination numerical/control checks and these subset outcomes do not establish accepted general long-context quality. Each backend needs its own Original control; destination native W4A16/FP16 differs from source precision. Exploratory paired bootstrap intervals use 10000 draws, seed42; small native buckets are descriptive and have no multiplicity correction.",
        "",
        "```text",
        "python scripts/longbench_hip/prepare.py",
        "python scripts/longbench_hip/run.py",
        "python scripts/longbench_hip/report.py",
        "python scripts/longbench_hip/audit_packet.py",
        "```",
        "",
        "`protocol.json` preserves the frozen authorization; `status.json` records current execution. The sealed files named in `protocol.json` and the exact source tokenizer assets must first be mirrored into `_local/common-longbench/data` and `tokenizers/<model>` via authorized read-only access. No training, base-weight change, Qwen Four campaign or direct-answer campaign is part of this run.",
        "",
        "`campaign-receipt.json` binds the supervisor and worker sources to the byte-preserved `driver-source/*.py.txt` snapshots. These retain the exact measured bytes independently of Git source-file line-ending conversion. Per-model identities additionally bind native inference code, runtime binaries, graphs, backbone constants and frozen selectors.",
        "",
        "The portable packet audit requires only the committed evidence; use `--partial` while a campaign is still running. Full `report.py --reaudit` additionally requires the private raw stages, sealed inputs and tokenizer assets. Completed model exports are otherwise reused without re-tokenizing them during progress refreshes.",
        "",
        "`report-source.py.txt` preserves the report generator's exact bytes. Its byte hash and the current entrypoint's normalized LF hash are both recorded, so a clean checkout can verify the generator across Git line-ending conversion.",
        "",
    ]
    (PACKET / "README.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    shutil.copyfile(Path(__file__), PACKET / "report-source.py.txt")
    files = {
        str(p.relative_to(PACKET)).replace("\\", "/"): sha(p)
        for p in PACKET.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    save(
        PACKET / "manifest.json",
        dict(
            state=packet_state,
            files_sha256=files,
            report_script_sha256=sha(Path(__file__)),
            report_script_normalized_lf_sha256=text_sha(
                Path(__file__).read_text(encoding="utf-8")
            ),
        ),
    )


if __name__ == "__main__":
    main()
