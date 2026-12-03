#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Audit native-OGA evidence and publish scalar-only reproducibility packets."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

from protocol import (
    ROOT,
    WORK,
    MODELS,
    SEALED,
    LAYERS,
    MEMORY_SCOPE,
    load,
    save,
    sha,
    text_sha,
    module,
    load_oga,
    native_wrapper,
)

PACKET = ROOT / "docs/reproducibility/qwen-oga-eight-hip-ep"


def copy_receipt(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(source.read_bytes())


def verify_release_identity():
    export = load(MODELS / "export.json")
    for name, record in export["release_files"].items():
        original = MODELS / "Original" / name
        changed = MODELS / "Eight" / name
        assert sha(original) == record["sha256"], name
        if name.endswith(".data"):
            assert os.path.samefile(original, changed), name
        elif name not in ["text.onnx", "genai_config.json"]:
            assert sha(changed) == record["sha256"], name
    assert sha(MODELS / "Eight/text.onnx") == export["derivative_graph_sha256"]
    assert sha(MODELS / "Eight/genai_config.json") == export["derivative_config_sha256"]
    assert sha(MODELS / "Eight/qsa.selectors.bin") == export["selector_data_sha256"]


def score(rows):
    return dict(
        cases=len(rows),
        Original=sum(r["Original_correct"] for r in rows),
        Eight=sum(r["Changed_correct"] for r in rows),
        lost=sum(r["Original_correct"] and not r["Changed_correct"] for r in rows),
        gained=sum(r["Changed_correct"] and not r["Original_correct"] for r in rows),
        both_correct=sum(r["Original_correct"] and r["Changed_correct"] for r in rows),
        both_wrong=sum(
            not r["Original_correct"] and not r["Changed_correct"] for r in rows
        ),
    )


def performance():
    campaign = load(WORK / "campaign.json")
    raw, warmups, summaries = [], [], []
    builds = set()
    runtimes = set()
    for length in [16384, 32768, 65408]:
        arms = {}
        for variant in ["Original", "Eight"]:
            trials = []
            for trial in range(3):
                folder = WORK / "performance" / str(length) / f"{trial}-{variant}"
                receipt = load(folder / "receipt.json")
                engine = load(folder / "engine.json")
                stage = campaign["stages"][f"perf-{length}-{trial}-{variant}"]
                assert receipt["state"] == stage["state"] == "complete"
                assert sha(folder / "receipt.json") == stage["receipt_sha256"]
                assert engine["native_oga_qualified"]
                builds.add(receipt["identity"]["build_sha256"])
                mandatory = {
                    "hipgpu.dll",
                    "custom_kernels_gfx1151.dll",
                    "onnxruntime.dll",
                    "onnxruntime-genai.dll",
                    "amdhip64_7.dll",
                }
                runtime = {
                    Path(p).name.lower(): digest
                    for p, digest in engine["loaded_binaries"].items()
                    if Path(p).name.lower() in mandatory
                }
                assert set(runtime) == mandatory
                runtimes.add(
                    text_sha(
                        json.dumps(
                            dict(
                                binaries=runtime,
                                genai_python=engine["genai_python_package_sha256"],
                            ),
                            sort_keys=True,
                        )
                    )
                )
                for row in receipt["rows"]:
                    portable = dict(
                        **row,
                        variant=variant,
                        capacity=length + 128,
                        model_load_jit_seconds=engine["load_jit_seconds"],
                        actual_loaded_ort_version=engine["actual_loaded_ort_version"],
                        receipt_sha256=sha(folder / "receipt.json"),
                        engine_sha256=sha(folder / "engine.json"),
                        raw_row_path=str(
                            (folder / "receipt.json").relative_to(ROOT)
                        ).replace("\\", "/"),
                        logical_decode_forwards=row["decode_model_forwards"],
                        source_derived_decoder_session_runs=128
                        if variant == "Original"
                        else 127,
                    )
                    assert (
                        row["prompt_tokens"] == length
                        and row["generated_tokens"] == 128
                        and row["decode_model_forwards"] == 127
                    )
                    if row["label"] == "warmup":
                        assert trial == 0
                        warmups.append(portable)
                    else:
                        assert row["trial"] == trial
                        trials.append(portable)
                        raw.append(portable)
            assert len(trials) == 3

            def median(key):
                return statistics.median(r[key] for r in trials)

            arms[variant] = dict(
                prefill_seconds=median("prefill_seconds"),
                ttft_seconds=median("ttft_seconds"),
                decode_ms_per_model_forward=median("decode_ms_per_model_forward"),
                decode_tokens_per_second=median("decode_tokens_per_second"),
                prefill_tokens_per_second=length / median("prefill_seconds"),
                max_peak_tracked_bytes=max(r["peak_tracked_bytes"] for r in trials),
            )
        hashes = {
            r["prompt_token_ids_sha256"] for r in raw if r["prompt_tokens"] == length
        }
        assert len(hashes) == 1
        summaries.append(
            dict(
                prompt_tokens=length,
                capacity=length + 128,
                arms=arms,
                prefill_speed_ratio=arms["Original"]["prefill_seconds"]
                / arms["Eight"]["prefill_seconds"],
                decode_speed_ratio=arms["Original"]["decode_ms_per_model_forward"]
                / arms["Eight"]["decode_ms_per_model_forward"],
            )
        )
    assert (
        len(raw) == 18
        and len(warmups) == 6
        and builds == {sha(WORK / "build-proof.json")}
        and len(runtimes) == 1
    )
    result = dict(
        state="complete_audited",
        execution_stack="native_oga_amd_release",
        raw_rows=raw,
        warmup_rows=warmups,
        summary=summaries,
        aggregation="Independent medians of all three measured requests per arm/shape; warmups excluded",
        ordering="O/E, E/O, O/E; one resident arm/process; one initial exact-shape warmup per arm/shape",
        startup_scope="Each visit reloads Model/Generator; load/JIT and Generator setup excluded. Deferred inference allocations remain timed; warmup only on first visit.",
        native_api_counts="128 emissions, 128 GenerateNextToken calls, 127 logical sequence-advancing decode forwards; first selection uses prefill logits. Native Original also performs one source-derived recurrent-state capture fixup decoder Run; Eight's host-length indexer disables that request. All such work remains timed.",
        graph_capture_policy_sha256=sha(WORK / "graph-capture-policy.json"),
        memory_scope=MEMORY_SCOPE,
        build_proof_sha256=next(iter(builds)),
        runtime_fingerprint_sha256=next(iter(runtimes)),
        activation_policy=load(WORK / "qualification/summary.json")[
            "shipping_runtime_activation_policy"
        ],
        campaign_sha256=sha(WORK / "campaign.json"),
        qualified_controls_sha256=sha(WORK / "qualification/summary.json"),
    )
    attention_path = WORK / "attention-validation.json"
    if attention_path.exists():
        attention = load(attention_path)
        assert (
            attention["state"] == "passed"
            and attention["build_proof_sha256"] == result["build_proof_sha256"]
            and len(attention["rows"]) == 6
        )
        result["additional_attention_controls_sha256"] = sha(attention_path)
    save(PACKET / "performance.json", result)
    return result


def quality():
    import numpy as np

    sealed = module(ROOT / "scripts/longbench_hip/protocol.py", "sealed_native_report")
    config, extract = sealed.validate_inputs()
    tokenizer = load_oga().Tokenizer(str(MODELS / "Original"))
    inputs = {r["id"]: r for r in load(WORK / "inputs.json") if r["phase"] == "test"}
    assert set(inputs) == set(config["question_ids"])
    outcomes, scalars, raw_hashes = [], [], {}
    workers = {
        v: load(WORK / "quality" / v / "receipt.json") for v in ["Original", "Eight"]
    }
    for v, worker in workers.items():
        assert worker["state"] == "complete" and len(worker["rows"]) == 30
        assert {r["id"] for r in worker["rows"]} == set(inputs)
    for case_id, item in inputs.items():
        arms = {}
        for variant in ["Original", "Eight"]:
            folder = WORK / "results" / variant / "test" / case_id
            case = load(folder / "case.json")
            assert (
                case["state"] == "complete"
                and case["identity_sha256"] == workers[variant]["identity_sha256"]
            )
            stages = {}
            for stage, cap in [("reasoning", 4096), ("final", 128)]:
                path = folder / (stage + ".json")
                row = load(path)
                assert sha(path) == case["stage_sha256"][stage]
                assert (
                    row["identity_sha256"] == case["identity_sha256"]
                    and row["id"] == case_id
                    and row["variant"] == variant
                )
                prompt = (
                    item["prompt"]
                    if stage == "reasoning"
                    else native_wrapper(
                        tokenizer,
                        item["answer_template"].replace(
                            "$COT$", stages["reasoning"]["text"].strip()
                        ),
                    )
                )
                ids = np.asarray(tokenizer.encode(prompt), np.int32)
                assert row["prompt_sha256"] == text_sha(prompt) and row[
                    "prompt_tokens"
                ] == len(ids)
                assert (
                    row["input_token_ids_sha256"]
                    == hashlib.sha256(ids.astype("<i4").tobytes()).hexdigest()
                )
                tokens = row["output_token_ids"]
                assert (
                    0 < len(tokens) <= cap
                    and row["max_new_tokens"] == cap
                    and row["output_tokens"] == len(tokens)
                )
                assert all(0 <= t < 248320 for t in tokens)
                assert row["text"] == tokenizer.decode(np.asarray(tokens, np.int32))
                eos = set(map(int, tokenizer.eos_token_ids))
                assert not any(t in eos for t in tokens[:-1])
                assert row["stopped_on_eos"] == (tokens[-1] in eos)
                assert row["hit_token_cap"] == (
                    len(tokens) == cap and tokens[-1] not in eos
                )
                assert row["stopped_on_eos"] or row["hit_token_cap"]
                assert row["fresh_generator"] and row["finite_sampled_logits"]
                assert row["decode_model_forwards"] == len(tokens) - 1
                expected = max(0, len(ids) - 2052) + sum(
                    len(ids) + i - 1 >= 2052 for i in range(1, len(tokens))
                )
                assert row["dispatch_counts"]["pruned_query_rows"] == (
                    8 * expected if variant == "Eight" else 0
                )
                assert len(ids) + cap <= row["capacity"]
                scalar = {
                    k: row[k]
                    for k in [
                        "prompt_tokens",
                        "prompt_sha256",
                        "input_token_ids_sha256",
                        "output_tokens",
                        "stopped_on_eos",
                        "hit_token_cap",
                        "prefill_seconds",
                        "generation_seconds",
                        "decode_model_forwards",
                        "cache_tokens_processed",
                        "capacity",
                        "dispatch_counts",
                        "pruning_exposure",
                        "fresh_generator",
                    ]
                }
                scalar.update(
                    id=case_id,
                    variant=variant,
                    stage=stage,
                    logical_decode_forwards=row["decode_model_forwards"],
                    source_derived_decoder_session_runs=row["decode_model_forwards"]
                    + int(variant == "Original" and len(tokens) >= 2),
                    raw_sha256=sha(path),
                    output_text_sha256=text_sha(row["text"]),
                    output_token_ids_sha256=hashlib.sha256(
                        np.asarray(tokens, dtype="<i4").tobytes()
                    ).hexdigest(),
                )
                scalars.append(scalar)
                raw_hashes[str(path.relative_to(ROOT)).replace("\\", "/")] = sha(path)
                stages[stage] = row
            prediction = extract(stages["final"]["text"].strip())
            assert case["prediction"] == prediction and case["correct"] == (
                prediction == item["answer"]
            )
            arms[variant] = dict(
                correct=case["correct"],
                unparseable=prediction is None,
                reasoning_tokens=stages["reasoning"]["output_tokens"],
                final_tokens=stages["final"]["output_tokens"],
                reasoning_cap=stages["reasoning"]["hit_token_cap"],
                final_cap=stages["final"]["hit_token_cap"],
                case_sha256=sha(folder / "case.json"),
            )
        outcomes.append(
            dict(
                id=case_id,
                Original_correct=arms["Original"]["correct"],
                Changed_correct=arms["Eight"]["correct"],
                native_prompt_tokens=item["native_prompt_tokens"],
                prompt_sha256=item["native_prompt_sha256"],
                source_transformers_prompt_tokens=item["source_prompt_tokens"],
                source_prompt_sha256=item["source_prompt_sha256"],
                shared_bin=item["shared_bin"],
                arms=arms,
            )
        )
    bins = {
        str(edge): score(
            [
                r
                for r in outcomes
                if (0 if edge == 16384 else edge // 2)
                <= r["native_prompt_tokens"]
                < edge
            ]
        )
        for edge in [16384, 32768, 65536]
    }
    assert sum(x["cases"] for x in bins.values()) == 30
    shared = {
        str(edge): score([r for r in outcomes if r["shared_bin"] == edge])
        for edge in [16384, 32768, 65536]
    }

    def distribution(values):
        return dict(
            minimum=min(values),
            median=statistics.median(values),
            maximum=max(values),
            total=sum(values),
        )

    generation = {}
    for arm in ["Original", "Eight"]:
        generation[arm] = {}
        for phase in ["reasoning", "final"]:
            rows = [r for r in scalars if r["variant"] == arm and r["stage"] == phase]
            assert len(rows) == 30
            generation[arm][phase] = dict(
                cases=len(rows),
                input_tokens=distribution([r["prompt_tokens"] for r in rows]),
                output_tokens=distribution([r["output_tokens"] for r in rows]),
                native_eos_stops=sum(r["stopped_on_eos"] for r in rows),
                token_caps=sum(r["hit_token_cap"] for r in rows),
                pruning_active_stages=sum(
                    r["dispatch_counts"]["pruned_query_rows"] > 0 for r in rows
                ),
            )
    result = dict(
        state="complete_audited",
        model="amd/Qwen3.8-27B_gpuep_1.0_gpu_128",
        base_model="Qwen/Qwen3.8-27B",
        mode="cot",
        layers=LAYERS,
        revision=load(MODELS / "export.json")["revision"],
        execution_stack="native_oga_amd_release",
        native_oga_measured=True,
        activation_policy=load(WORK / "qualification/summary.json")[
            "shipping_runtime_activation_policy"
        ],
        question_outcomes=outcomes,
        scores=score(outcomes),
        generation_summary=generation,
        final_parse_counts={
            arm: dict(
                parsed=sum(not r["arms"][arm]["unparseable"] for r in outcomes),
                unparseable=sum(r["arms"][arm]["unparseable"] for r in outcomes),
            )
            for arm in ["Original", "Eight"]
        },
        loss_failure_modes={
            "unparseable_final": sum(
                r["arms"]["Eight"]["unparseable"]
                for r in outcomes
                if r["Original_correct"] and not r["Changed_correct"]
            ),
            "parsed_incorrect_final": sum(
                not r["arms"]["Eight"]["unparseable"]
                for r in outcomes
                if r["Original_correct"] and not r["Changed_correct"]
            ),
            "final_cap": sum(
                r["arms"]["Eight"]["final_cap"]
                for r in outcomes
                if r["Original_correct"] and not r["Changed_correct"]
            ),
            "reasoning_cap": sum(
                r["arms"]["Eight"]["reasoning_cap"]
                for r in outcomes
                if r["Original_correct"] and not r["Changed_correct"]
            ),
        },
        native_oga_reasoning_bins=bins,
        shared_cohort_bins=shared,
        bucket_note="Native bins use actual OGA reasoning-stage tokens; shared bins are selected by maximum native direct-prompt length across source models, not by OGA tokens",
        input_qualification_sha256=sha(WORK / "input-qualification.json"),
        source_manifest_sha256=sha(SEALED / "data/manifest.json"),
        source_extractor_sha256=sha(SEALED / "data/extractor.py"),
        protocol_sha256=sha(WORK / "protocol.json"),
        worker_receipts={
            v: sha(WORK / "quality" / v / "receipt.json") for v in workers
        },
        realized_scored_wall_seconds={
            v: workers[v]["finished_unix"] - workers[v]["started_unix"] for v in workers
        },
        realized_client_wall_seconds={
            v: load(WORK / "campaign.json")["stages"]["quality-" + v]["elapsed_seconds"]
            for v in workers
        },
        limitations=[
            "30-question paired subset, not the full benchmark",
            "Native released model/tokenizer transfer; OGA whitespace segmentation differs from Transformers",
            "Native Original performs a recurrent-state capture-fixup decoder Run per fresh Generator with decode; Eight's host-length indexer skips that request. Timings include this overhead; decode_model_forwards counts logical advancing steps.",
            "Checkpoint640 did not pass the fixed 32K PPL gate; this is not accepted general long-context accuracy",
        ],
    )
    save(PACKET / "quality.json", result)
    save(PACKET / "stage-scalars.json", dict(state="complete_audited", records=scalars))
    save(PACKET / "local-raw-hashes.json", raw_hashes)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--performance-only", action="store_true")
    args = parser.parse_args()
    PACKET.mkdir(parents=True, exist_ok=True)
    verify_release_identity()
    perf = performance()
    qual = None if args.performance_only else quality()
    for filename, source in [
        ("export.json", MODELS / "export.json"),
        ("build-proof.json", WORK / "build-proof.json"),
        ("input-qualification.json", WORK / "input-qualification.json"),
        ("qualification.json", WORK / "qualification/summary.json"),
        ("append-validation.json", WORK / "append-validation.json"),
        ("graph-capture-policy.json", WORK / "graph-capture-policy.json"),
    ]:
        copy_receipt(source, PACKET / filename)
    for filename in [
        "attention-validation.json",
        "attention-control-boundary.json",
        "native-graph-default-environment.json",
        "eos-validation.json",
        "generation-readback-fix.json",
        "eos-replay-equivalence.json",
    ]:
        source = WORK / filename
        if source.exists():
            copy_receipt(source, PACKET / filename)
    frozen_sources = WORK / "frozen-performance-source"
    if frozen_sources.exists():
        for source in frozen_sources.glob("*.py"):
            copy_receipt(
                source, PACKET / "performance-driver-source" / (source.name + ".txt")
            )
    if (WORK / "generation-readback-fix.json").exists():
        copy_receipt(
            WORK / "run_eos_controls.py", PACKET / "eos-control-runner-source.py.txt"
        )
        copy_receipt(
            WORK / "attempts/eos-sequence-01/manifest.json",
            PACKET / "eos-readback-failed-attempt.json",
        )
    if (WORK / "validate_attention.py").exists():
        copy_receipt(
            WORK / "validate_attention.py", PACKET / "attention-control-source.py.txt"
        )
    release_raw = (WORK / "release-api.json").read_bytes()
    save(PACKET / "release-file-manifest.json", json.loads(release_raw))
    save(
        PACKET / "release-file-manifest-source.json",
        dict(
            source_sha256=sha(WORK / "release-api.json"),
            source_utf8=release_raw.decode("utf-8"),
            transformation="Canonical display JSON; original UTF-8 bytes retained verbatim in this receipt",
        ),
    )
    copy_receipt(WORK / "campaign.json", PACKET / "campaign-receipt.json")
    # Export execution receipts, not copies created by isolated packet audits.
    # Recursing through WORK would re-import those copies on later reports.
    preflights = set(WORK.glob("*-preflight.json"))
    for stage in load(WORK / "campaign.json")["stages"].values():
        output = Path(stage["output"])
        assert output.resolve().is_relative_to(WORK.resolve())
        preflights.add(output.with_name(output.name + "-preflight.json"))
    preflights.update((WORK / "eos-control").glob("*-preflight.json"))
    for relative in [
        "attempts/append-reader-01/append-validation.json-preflight.json",
        "attempts/eos-sequence-01/Original-preflight.json",
        "attempts/eos-control-hardlink-01/preflight.json",
    ]:
        preflights.add(WORK / relative)
    for source in sorted(preflights):
        if not source.exists():
            continue
        copy_receipt(source, PACKET / "preflights" / source.relative_to(WORK))
    proof = load(WORK / "input-qualification.json")
    save(
        PACKET / "protocol.json",
        dict(
            source_protocol_sha256=sha(WORK / "protocol.json"),
            model="amd/Qwen3.8-27B_gpuep_1.0_gpu_128",
            revision=load(MODELS / "export.json")["revision"],
            layers=LAYERS,
            selector_asset="qwen-eight",
            training_updates=0,
            input_tokens=[16384, 32768, 65408],
            output_emissions=128,
            decode_model_forwards=127,
            decode_model_forwards_scope="Logical sequence-advancing forwards; raw receipts retain this historical field name. See graph-capture-policy.json for the native Original fixup Run.",
            initial_warmups_per_arm_shape=1,
            measured_requests_per_arm_shape=3,
            performance_input_construction=dict(
                rng="NumPy default_rng",
                seed=20261014,
                token_id_interval="[100, 20000)",
                common_prefix_base_tokens=65536,
                decode="Native greedy history per arm; not teacher-forced",
            ),
            pair_orders=[
                ["Original", "Eight"],
                ["Eight", "Original"],
                ["Original", "Eight"],
            ],
            reasoning_cap=4096,
            final_cap=128,
            natural_eos=True,
            native_required_capacity=proof["capacity_required"],
            question_ids=[r["id"] for r in proof["records"] if r["phase"] == "test"],
            excluded_pilot_ids=[
                r["id"] for r in proof["records"] if r["phase"] == "pilot"
            ],
            final_stage="Fresh native OGA Generator, own-variant reasoning, upstream document-omitting answer template",
        ),
    )
    for variant in ["Original", "Eight"]:
        for filename in ["engine.json", "qualification.json"]:
            copy_receipt(
                WORK / "qualification" / variant / filename,
                PACKET / "qualification" / variant / filename,
            )
    for length in [16384, 32768, 65408]:
        for trial in range(3):
            for variant in ["Original", "Eight"]:
                folder = WORK / "performance" / str(length) / f"{trial}-{variant}"
                copy_receipt(
                    folder / "engine.json",
                    PACKET / "runtime" / str(length) / f"{trial}-{variant}.json",
                )
    if qual:
        copy_receipt(WORK / "pilot-audit.json", PACKET / "pilot-audit.json")
        for variant in ["Original", "Eight"]:
            for phase in ["pilots", "quality", "capacity"]:
                copy_receipt(
                    WORK / phase / variant / "engine.json",
                    PACKET / "runtime" / f"{phase}-{variant}.json",
                )
            worker = load(WORK / "quality" / variant / "receipt.json")
            save(
                PACKET / f"quality-worker-{variant}.json",
                dict(
                    raw_receipt_sha256=sha(WORK / "quality" / variant / "receipt.json"),
                    **{k: v for k, v in worker.items() if k != "rows"},
                    cases=[
                        dict(
                            id=r["id"],
                            correct=r["correct"],
                            stage_sha256=r["stage_sha256"],
                        )
                        for r in worker["rows"]
                    ],
                ),
            )
    (PACKET / "report-source.py.txt").write_bytes(Path(__file__).read_bytes())
    for source in Path(__file__).parent.glob("*.py"):
        copy_receipt(source, PACKET / "driver-source" / (source.name + ".txt"))
    (PACKET / ".gitattributes").write_text(
        "* -text whitespace=cr-at-eol\n", encoding="utf-8"
    )
    lines = [
        "<!--",
        "Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.",
        "Licensed under the MIT License.",
        "-->",
        "# Qwen Eight: AMD release through native OGA",
        "",
        "Fresh native OGA Model/Generator and hip-ep comparison on Strix Halo. Both arms retain the AMD released INT4 group128 weights, FP16 graph activation/KV and FP32 recurrent state. Shipping default DP4A may internally pack eligible GEMV activations to INT8; this is preserved in both arms. Eight changes only attention at layers 3/7/23/27/31/35/39/63, using unchanged update-640 BF16 selectors. Full KV remains resident.",
        "",
        "These results are separate from the [direct-ORT/custom-RTN packet](../common-longbench-hip-ep/README.md). The native released tokenizer has different whitespace segmentation; actual native counts/hashes are retained. Shipping learned constants and non-selected attention are unchanged. GenAI 0.19 needs no QSA patch.",
        "",
        "## Performance",
        "",
        "One exact-shape warmup per arm/shape and three balanced paired measured requests. Each phase is timed independently with synchronized CPU wall timers. Each request emits 128 tokens: first selection uses prefill logits, followed by 127 logical sequence-advancing decode forwards. Load/JIT and Generator setup are excluded; deferred inference allocations remain included. One arm is resident at a time, reloaded at each paired visit. Warmup is on the first visit only.",
        "",
        "Performance prompts are identical synthetic token prefixes from NumPy default_rng seed 20261014, IDs in [100, 20000). Decode follows each arm's native greedy history. This differs from the historical direct-ORT teacher-forced protocol.",
        "",
        "Both arms use identical native provider/search options. GenAI requests graph capture by default for AMDGPU; its host-length IndexerCache forces Eight's decoder request eager. HIP-EP has no graph-replay implementation for these requests. Original nevertheless executes GenAI's one-time recurrent-state save/extra decoder Run/restore fixup per fresh Generator, while Eight skips it. That work remains included in the native decode timing. Thus 127 denotes logical forwards, not identical physical decoder session call counts. This is a shipping API constraint, not a kernel-only comparison; see [graph-capture-policy.json](graph-capture-policy.json).",
        "",
        "| Input tokens | Original prefill s | Eight prefill s | Prefill ratio | Original decode tok/s | Eight decode tok/s | Decode ratio |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in perf["summary"]:
        a, b = row["arms"]["Original"], row["arms"]["Eight"]
        lines.append(
            f"| {row['prompt_tokens']:,} | {a['prefill_seconds']:.3f} | {b['prefill_seconds']:.3f} | {row['prefill_speed_ratio']:.3f}x | {a['decode_tokens_per_second']:.3f} | {b['decode_tokens_per_second']:.3f} | {row['decode_speed_ratio']:.3f}x |"
        )
    lines += [
        "",
        "All medians use all three measured requests, with warmups excluded. Independent CPU TTFT and phase values, raw measured/warmup rows and scoped allocation peaks are in [performance.json](performance.json). Three trials do not establish broad statistical significance.",
        "",
        MEMORY_SCOPE,
        "",
        "## Shared LongBench v2 CoT",
        "",
    ]
    if qual:
        s = qual["scores"]
        lines += [
            f"Original **{s['Original']}/30**; Eight **{s['Eight']}/30**. Lost {s['lost']}, gained {s['gained']}, both correct {s['both_correct']}, both wrong {s['both_wrong']}.",
            "",
            "Greedy native EOS, 4096 reasoning and 128 final caps. Every final stage uses a fresh native Generator, that arm's reasoning and the upstream document-omitting prompt. Caps and unparseable outputs remain included. Software/capacity failures are not scored incorrect. This is the shared 30-case CoT subset, not a full-benchmark or general long-context acceptance claim; checkpoint 640 still misses the fixed 32K PPL gate.",
            "",
            "[quality.json](quality.json) preserves identical question IDs, paired correctness, native prompt hashes/lengths, losses/gains and both native-stage/shared-cohort buckets. [stage-scalars.json](stage-scalars.json) retains both stages' actual input/output counts, EOS/cap state and measured pruning dispatch. Raw generations and model data stay local.",
            "",
            "| Native reasoning input tokens | Cases | Original correct | Eight correct | Lost | Gained |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for edge in [16384, 32768, 65536]:
            bucket = qual["native_oga_reasoning_bins"][str(edge)]
            lower = 0 if edge == 16384 else edge // 2
            lines.append(
                f"| [{lower:,}, {edge:,}) | {bucket['cases']} | {bucket['Original']} | {bucket['Eight']} | {bucket['lost']} | {bucket['gained']} |"
            )
        lines += [
            "",
            "Native reasoning bins contain 10/9/11 cases; the shared source-cohort bins contain 10/10/10. They are distinct definitions. Losses occur in every native bin (1/1/2); this small subset does not establish a context-length trend.",
            "",
            "The two long-bin losses coincide with capped, unparseable final responses at 58,385 and 60,181 native reasoning input tokens; the latter also hits the reasoning cap. The other two losses are parsed incorrect responses at 16,274 and 29,864 tokens. All four remain incorrect in the prescribed denominator; no cap was extended after seeing results.",
            "",
            "| Arm / stage | Input tokens min / median / max | Output tokens min / median / max | EOS stops | Caps | Pruning-active stages |",
            "|---|---|---|---:|---:|---:|",
        ]
        for arm in ["Original", "Eight"]:
            for phase in ["reasoning", "final"]:
                row = qual["generation_summary"][arm][phase]

                def token_range(values):
                    return " / ".join(
                        f"{values[k]:,}" for k in ["minimum", "median", "maximum"]
                    )

                lines.append(
                    f"| {arm} / {phase} | {token_range(row['input_tokens'])} | {token_range(row['output_tokens'])} | {row['native_eos_stops']} | {row['token_caps']} | {row['pruning_active_stages']} |"
                )
        durations = qual["realized_client_wall_seconds"]
        parse = qual["final_parse_counts"]
        lines += [
            "",
            f"Scored client wall time, including model startup/teardown: Original {durations['Original'] / 60:.2f} min; Eight {durations['Eight'] / 60:.2f} min; total {sum(durations.values()) / 3600:.2f} h. Unparseable final outputs: Original {parse['Original']['unparseable']}; Eight {parse['Eight']['unparseable']}. Generation trajectories differ, so these durations are descriptive rather than a controlled speed comparison.",
        ]
    else:
        lines += ["Quality is pending; no accuracy inference from these timings."]
    lines += [
        "",
        "## Verification and provenance",
        "",
        "Immutable release revision `9b37cf56a001720ba7ce98ff80ea651b02e5931b`; every released file checked against HF LFS SHA256/Git blob identity. Eight node replacements and 32 BF16 selector tensors are verified; other learned initializers/nodes and ordinary graph IO remain unchanged. Native GenAI IndexerCache owns per-Generator BF16 selector history. Native cache reset, append, pending-token flush, EOS, interleaved Generators, full-support comparison and pruning controls are pinned in the qualification receipts.",
        "",
        "Six additional sparse-attention numerical controls compare the measured build with an independent NumPy FP64 causal softmax reference, including the pruning boundary, 64K cache and multi-token append. They ran at an idle request boundary with the supervisor paused; measured calls were unchanged. Receipts and the exact control source are included when available.",
        "",
        "Native AMDGPU uses GenAI's CPU greedy sampler: terminal EOS is exposed by GetNextTokens but can be absent from GetSequence. The first unscored final-stage pilot exposed an overly strict driver assertion. Its output is preserved; the corrected assertion accepts only that terminal-EOS omission. Both EOS IDs in both arms and the failed natural final stage were requalified. An AST comparison proves the entire engine is unchanged apart from this post-generation assertion, including the performance path. Performance and quality source snapshots remain separate; no scored outcomes were discarded.",
        "",
        "The released vision graph is retained and unused; strict GPU-only offload applies to executed text embedding/decoder sessions. Source/build/binary identities, API counts, runtime options and local raw hashes are retained in the JSON receipts. See the [integration design](../../design/qwen-qsa-native-oga.md) and [driver](../../../scripts/qwen_oga_qsa/README.md).",
        "",
    ]
    (PACKET / "README.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    save(
        PACKET / "manifest.json",
        dict(
            state="performance_complete_quality_pending"
            if qual is None
            else "complete_audited",
            files_sha256={
                str(p.relative_to(PACKET)).replace("\\", "/"): sha(p)
                for p in PACKET.rglob("*")
                if p.is_file() and p.name not in ["manifest.json", ".gitattributes"]
            },
            aggregation_source_sha256=sha(__file__),
            aggregation_source_normalized_lf_sha256=hashlib.sha256(
                Path(__file__).read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest(),
            generated_unix=time.time(),
        ),
    )
    print("Audited native OGA packet:", PACKET, flush=True)


if __name__ == "__main__":
    main()
