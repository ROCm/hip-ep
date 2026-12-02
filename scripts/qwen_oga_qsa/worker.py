#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""One resident native OGA arm; durable timing rows and local-only generations."""

import argparse
import json
from pathlib import Path
import time

from protocol import (
    ROOT,
    WORK,
    MODELS,
    SPEC,
    load,
    save,
    sha,
    text_sha,
    module,
    native_wrapper,
)
from engine import Engine


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant", choices=["Original", "Four", "Eight"], required=True
    )
    parser.add_argument(
        "--kind", choices=["perf", "pilot", "quality", "capacity"], required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--length", type=int)
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--warmup", action="store_true")
    args = parser.parse_args()
    assert not args.output.exists()
    proof = load(WORK / "input-qualification.json")
    assert proof["state"] == "passed" and proof["native_ids_reconstruct_exact_prompt"]
    qualification = load(WORK / "qualification/summary.json")
    assert qualification["state"] == "passed"
    capacity = args.length + 128 if args.kind == "perf" else proof["capacity_required"]
    engine = Engine(args.variant, args.output, capacity)
    engine.receipt.update(
        native_oga_qualified=True,
        qualification_sha256=sha(WORK / "qualification/summary.json"),
        state="native_oga_qualified",
    )
    engine.checkpoint()
    identity = dict(
        graph_sha256=engine.receipt["graph_sha256"],
        build_sha256=sha(WORK / "build-proof.json"),
        input_qualification_sha256=sha(WORK / "input-qualification.json"),
        export_sha256=sha(MODELS / "export.json"),
        sources={
            p.name: sha(p)
            for p in [
                Path(__file__),
                Path(__file__).with_name("engine.py"),
                Path(__file__).with_name("protocol.py"),
            ]
        },
        protocol_sha256=sha(WORK / "protocol.json"),
    )
    identity_sha = text_sha(json.dumps(identity, sort_keys=True))
    report = dict(
        state="running",
        variant=args.variant,
        kind=args.kind,
        identity=identity,
        identity_sha256=identity_sha,
        started_unix=time.time(),
        rows=[],
    )
    receipt = args.output / "receipt.json"
    save(receipt, report)

    def status(**values):
        save(
            WORK / "current.json",
            dict(
                variant=args.variant, kind=args.kind, attempt=str(args.output), **values
            ),
        )

    if args.kind == "perf":
        engine.audit(False, reset=True)
        tokens = (
            np.random.default_rng(20261014)
            .integers(100, 20000, size=65536, dtype=np.int32)[: args.length]
            .copy()
        )
        if args.warmup:
            status(stage="exact_shape_warmup", length=args.length)
            row = engine.performance(tokens, "warmup")
            report["rows"].append(row)
            save(receipt, report)
        status(stage="measurement", length=args.length, trial=args.trial)
        row = engine.performance(tokens, f"trial-{args.trial}")
        row["trial"] = args.trial
        report["rows"].append(row)
        assert not any(engine.audit(False).values()), (
            "Audit counters must remain disabled during timing"
        )
        save(receipt, report)
    elif args.kind == "capacity":
        item = max(
            (r for r in load(WORK / "inputs.json") if r["phase"] == "test"),
            key=lambda x: x["native_prompt_tokens"],
        )
        assert item["native_prompt_tokens"] + 4096 == capacity
        engine.audit(True, reset=True)
        status(
            stage="capacity_prefill", id=item["id"], length=item["native_prompt_tokens"]
        )
        gen = engine.generator(suppress_eos=True)
        start = time.perf_counter()
        gen.append_tokens(np.asarray(item["token_ids"], np.int32))
        engine.sync()
        prefill = time.perf_counter() - start
        engine.logits(gen)
        for _ in range(32):
            gen.generate_next_token()
        engine.sync()
        engine.logits(gen)
        report["capacity_control"] = dict(
            capacity=capacity,
            prompt_tokens=item["native_prompt_tokens"],
            reserved_reasoning_tokens=4096,
            generated_tokens=32,
            decode_model_forwards=31,
            finite=True,
            prefill_seconds=prefill,
            dispatch=engine.audit(False),
            memory=engine.memory.read(),
        )
        assert (report["capacity_control"]["dispatch"]["pruned_query_rows"] > 0) == (
            args.variant != "Original"
        )
        del gen
        save(receipt, report)
    else:
        qualification = load(WORK / "qualification/summary.json")
        assert qualification["state"] == "passed"
        capacity_proof = load(WORK / f"capacity/{args.variant}/receipt.json")
        assert capacity_proof["state"] == "complete"
        phase = "pilot" if args.kind == "pilot" else "test"
        if phase == "test":
            pilots = load(WORK / "pilot-audit.json")
            assert pilots["state"] == "passed" and pilots["all_twelve_cases_complete"]
        source = module(
            ROOT / "scripts/longbench_hip/protocol.py", "sealed_oga_quality"
        )
        cfg, extract = source.validate_inputs()
        items = [r for r in load(WORK / "inputs.json") if r["phase"] == phase]
        assert len(items) == (6 if phase == "pilot" else 30)
        assert {r["id"] for r in items} == set(
            cfg["excluded_pilot_ids"] if phase == "pilot" else cfg["question_ids"]
        )
        engine.audit(True, reset=True)
        for item in items:
            folder = WORK / "results" / args.variant / phase / item["id"]
            stages = {}
            for stage, limit in [("reasoning", 4096), ("final", 128)]:
                prompt = (
                    item["prompt"]
                    if stage == "reasoning"
                    else native_wrapper(
                        engine.tokenizer,
                        item["answer_template"].replace(
                            "$COT$", stages["reasoning"]["text"].strip()
                        ),
                    )
                )
                path = folder / (stage + ".json")
                if path.exists():
                    row = load(path)
                    assert row["identity_sha256"] == identity_sha and row[
                        "prompt_sha256"
                    ] == text_sha(prompt)
                else:
                    before = engine.audit(True)
                    status(
                        stage=stage,
                        id=item["id"],
                        completed=len(report["rows"]),
                        generated=0,
                    )
                    row = engine.generate(
                        prompt,
                        limit,
                        lambda n: status(
                            stage=stage,
                            id=item["id"],
                            completed=len(report["rows"]),
                            generated=n,
                        ),
                    )
                    after = engine.audit(True)
                    row.update(
                        state="complete",
                        id=item["id"],
                        variant=args.variant,
                        phase=phase,
                        stage=stage,
                        max_new_tokens=limit,
                        identity_sha256=identity_sha,
                        dispatch_counts={k: after[k] - before[k] for k in before},
                    )
                    if stage == "reasoning":
                        assert row["prompt_sha256"] == item["native_prompt_sha256"]
                        assert (
                            row["input_token_ids_sha256"]
                            == item["native_token_ids_sha256"]
                        )
                    save(path, row)
                assert row["state"] == "complete" and row["max_new_tokens"] == limit
                assert row["stopped_on_eos"] or row["hit_token_cap"]
                assert row["text"] == engine.tokenizer.decode(
                    np.asarray(row["output_token_ids"], np.int32)
                )
                expected_pruning = (
                    row["pruning_exposure"]["prefill_query_positions"]
                    + row["pruning_exposure"]["decode_forward_query_positions"]
                )
                assert row["dispatch_counts"][
                    "pruned_query_rows"
                ] == expected_pruning * len(SPEC["layers"])
                stages[stage] = row
            prediction = extract(stages["final"]["text"].strip())
            row = dict(
                state="complete",
                id=item["id"],
                variant=args.variant,
                phase=phase,
                identity_sha256=identity_sha,
                native_prompt_tokens=stages["reasoning"]["prompt_tokens"],
                prompt_sha256=stages["reasoning"]["prompt_sha256"],
                shared_bin=item["shared_bin"],
                prediction=prediction,
                correct=prediction == item["answer"],
                gold=item["answer"],
                stage_sha256={
                    stage: sha(folder / (stage + ".json")) for stage in stages
                },
            )
            save(folder / "case.json", row)
            report["rows"].append(row)
            save(receipt, report)
            print(args.variant, phase, len(report["rows"]), item["id"], flush=True)
        engine.audit(False)
    assert identity["sources"] == {
        p.name: sha(p)
        for p in [
            Path(__file__),
            Path(__file__).with_name("engine.py"),
            Path(__file__).with_name("protocol.py"),
        ]
    }, "Execution source changed while resident"
    assert identity["graph_sha256"] == sha(MODELS / args.variant / SPEC["filename"])
    report.update(
        state="complete", finished_unix=time.time(), memory=engine.memory.read()
    )
    save(receipt, report)
    status(stage="complete", completed=len(report["rows"]))
    print(args.kind, args.variant, "complete", flush=True)


if __name__ == "__main__":
    main()
