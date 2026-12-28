#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Bounded paired KV quality checks, separate from synthetic timing.

Three fixed-token probes (512/4096/8192-token contexts, 32 scored tokens each)
and 12 deterministic access-code retrieval cases (2K/8K, early/middle/late,
single request or append after an eight-token acknowledgement). All modes
use the same authored fixture token IDs, weights and GPU execution provider.
Criteria are written before model evaluation; this is not a LongBench score.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

CRITERIA = {
    "fixed_token_samples": 3,
    "scored_tokens_per_sample": 32,
    "retrieval_samples": 12,
    "minimum_stock_retrieval_correct": 10,
    "maximum_retrieval_correct_drop": 1,
    "maximum_mean_nll_increase_nats": 0.10,
    "maximum_mean_kl_nats": 0.02,
    "maximum_centered_logit_relative_l2": 0.05,
}
PASSAGES = [
    "A cache retains data that will be needed again. A smaller cache can reduce memory traffic, but encoding must preserve the information required by later requests. Repeated appends test whether old entries remain intact while new entries are stored.",
    "The observatory records the position of each star at a fixed time. Researchers compare repeated measurements before drawing a conclusion. Every observation includes an identifier, a date, and an estimate of measurement uncertainty.",
    "A library catalog assigns each volume a stable identifier. Readers can retrieve a volume by that identifier even when similar titles appear nearby. The catalog keeps the original record and adds new records without changing earlier entries.",
]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def token_hash(ids):
    return hashlib.sha256(np.asarray(ids, np.int32).tobytes()).hexdigest()


def fixtures(tokenizer, extra_contexts=()):
    """Authored, deterministic textual fixtures; no random vocabulary tokens."""

    def enc(text):
        return list(map(int, tokenizer.encode(text)))

    header = enc(
        "<|im_start|>system\nFollow the user's instructions. Retrieve records exactly.\n<|im_end|>\n<|im_start|>user\n"
    )
    assistant = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
    filler = enc(
        "".join(
            f"Record D{i:04d} has access code {10000 + i:05d}.\n"
            for i in range(15000 if extra_contexts else 1500)
        )
    )
    records = []
    for context in (2048, 8192, *extra_contexts):
        for position in (0.1, 0.5, 0.9):
            for append in (False, True):
                index = len(records)
                key, answer = f"A{index + 7}", str(80000 + 137 * index)
                target = enc(f"Record {key} has access code {answer}.\n")
                query = f"What is the access code for record {key}? Return only the five-digit code."
                ending = enc(
                    ("Acknowledge these records with OK." if append else query)
                    + assistant
                )
                count = context - len(header) - len(target) - len(ending)
                at = int(count * position)
                ids = header + filler[:at] + target + filler[at:count] + ending
                assert len(ids) == context
                query_ids = (
                    enc("<|im_end|>\n<|im_start|>user\n" + query + assistant)
                    if append
                    else []
                )
                records.append(
                    {
                        "id": f"retrieval-{index}",
                        "context": context,
                        "position": position,
                        "append": append,
                        "record": key,
                        "answer": answer,
                        "ids": ids,
                        "query_ids": query_ids,
                        "prompt_sha256": token_hash(ids),
                        "query_sha256": token_hash(query_ids),
                    }
                )
    probes = []
    for index, context in enumerate((512, 4096, 8192)):
        reference = enc(PASSAGES[index])[:32]
        assert len(reference) == 32
        introduction = enc(
            "<|im_start|>user\nContinue the following technical passage.\n"
        )
        passage = enc(PASSAGES[index] + "\n")
        ending = enc(assistant)
        count = context - len(introduction) - len(ending)
        ids = introduction + (passage * (count // len(passage) + 1))[:count] + ending
        probes.append(
            {
                "id": f"fixed-{context}",
                "context": context,
                "ids": ids,
                "targets": reference,
                "reference_text": PASSAGES[index],
                "prompt_sha256": token_hash(ids),
                "targets_sha256": token_hash(reference),
            }
        )
    return {
        "schema_version": 1,
        "description": __doc__,
        "criteria": CRITERIA,
        "fixed_token": probes,
        "retrieval": records,
    }


def evaluate_mode(args):
    os.environ.pop("HIPDNN_EP_USE_RING_ATTENTION", None)
    os.environ.pop("HIPDNN_EP_USE_KV_PARETO", None)
    if args.mode == "ring":
        os.environ["HIPDNN_EP_USE_RING_ATTENTION"] = "1"
    if args.mode == "k8v8":
        os.environ["HIPDNN_EP_USE_KV_PARETO"] = "1"
    os.environ.setdefault("AMDGPU_EP_PATH", os.environ["HIPEP_EP_LIBRARY"])
    os.environ["HIPDNN_EP_STRICT"] = "1"
    if args.native_genai:
        build_info = (
            "sha256:"
            + hashlib.sha256(Path(os.environ["ORT_LIB_PATH"]).read_bytes()).hexdigest()
        )
    else:
        import onnxruntime as ort

        build_info = ort.get_build_info()
    import onnxruntime_genai as og

    model = og.Model(str(args.model))
    tokenizer = og.Tokenizer(model)
    cfg = json.loads((args.model / "genai_config.json").read_text())
    capacity, vocab = cfg["search"]["max_length"], cfg["model"]["vocab_size"]
    fixture_path = args.work / "fixtures.json"
    if args.mode == "stock":
        write_json(fixture_path, fixtures(tokenizer, args.extra_contexts))
    data = json.loads(fixture_path.read_text())
    assert data["criteria"] == CRITERIA

    def generator(length, minimum=None):
        assert length <= capacity
        params = og.GeneratorParams(model)
        options = {"max_length": length, "do_sample": False}
        if minimum is not None:
            options["min_length"] = minimum
        params.set_search_options(**options)
        return og.Generator(model, params)

    result = {
        "mode": args.mode,
        "model": str(args.model),
        "ort_build_info": build_info,
        "genai_version": getattr(og, "__version__", None),
        "binaries": {
            key: {
                "path": os.environ[key],
                "sha256": hashlib.sha256(
                    Path(os.environ[key]).read_bytes()
                ).hexdigest(),
            }
            for key in ("HIPEP_EP_LIBRARY", "HIPEP_KERNEL_LIBRARY")
        },
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "genai_commit": getattr(og, "__commit__", None),
        "fixture_sha256": hashlib.sha256(fixture_path.read_bytes()).hexdigest(),
        "fixed_token": [],
        "retrieval": [],
    }
    for probe in data["fixed_token"]:
        assert token_hash(probe["ids"]) == probe["prompt_sha256"]
        gen = generator(len(probe["ids"]) + len(probe["targets"]) + 1)
        gen.append_tokens(np.array([probe["ids"]], np.int32))
        rows, nll = [], []
        for target in probe["targets"]:
            logits = (
                np.asarray(gen.get_logits())
                .reshape(-1, vocab)[-1]
                .astype(np.float32)
                .copy()
            )
            assert np.isfinite(logits).all()
            rows.append(logits)
            shifted = logits.astype(np.float64) - float(logits.max())
            nll.append(float(np.log(np.exp(shifted).sum()) - shifted[target]))
            gen.append_tokens(np.array([[target]], np.int32))
        del gen
        path = args.work / f"{args.mode}-{probe['id']}-logits.npz"
        np.savez_compressed(
            path,
            logits=np.asarray(rows),
            targets=np.asarray(probe["targets"], np.int32),
        )
        result["fixed_token"].append(
            {
                "id": probe["id"],
                "context": probe["context"],
                "prompt_sha256": probe["prompt_sha256"],
                "nll_nats": nll,
                "logits_file": path.name,
                "logits_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
        print("FIXED", args.mode, probe["id"], float(np.mean(nll)), flush=True)
    for sample in data["retrieval"]:
        if sample["context"] > 8192 and len(result["retrieval"]) % 6 == 0:
            write_json(args.work / f"partial-{args.mode}.json", result)
        assert token_hash(sample["ids"]) == sample["prompt_sha256"]
        limit = len(sample["ids"]) + len(sample["query_ids"]) + 48
        gen = generator(limit, len(sample["ids"]) + 8 if sample["append"] else None)
        gen.append_tokens(np.array([sample["ids"]], np.int32))
        acknowledgement = []
        if sample["append"]:
            for _ in range(8):
                gen.generate_next_token()
                acknowledgement.append(int(gen.get_next_tokens()[0]))
            # The eighth generated token is pending: append must flush it.
            gen.append_tokens(np.array([sample["query_ids"]], np.int32))
        tokens = []
        for _ in range(32):
            if gen.is_done():
                break
            gen.generate_next_token()
            tokens.append(int(gen.get_next_tokens()[0]))
        text = tokenizer.decode(np.asarray(tokens, np.int32))
        matches = re.findall(r"(?<!\d)\d{5}(?!\d)", text)
        correct = bool(matches and matches[0] == sample["answer"])
        result["retrieval"].append(
            {
                k: sample[k]
                for k in (
                    "id",
                    "context",
                    "position",
                    "append",
                    "answer",
                    "prompt_sha256",
                    "query_sha256",
                )
            }
            | {
                "correct": correct,
                "text": text,
                "tokens": tokens,
                "acknowledgement_tokens": acknowledgement,
            }
        )
        del gen
        print("RETRIEVAL", args.mode, sample["id"], correct, repr(text), flush=True)
    write_json(args.work / f"quality-{args.mode}.json", result)


def compare_modes(work, mode="k8v8"):
    stock, packed = [
        json.loads((work / f"quality-{name}.json").read_text())
        for name in ("stock", mode)
    ]
    assert stock["fixture_sha256"] == packed["fixture_sha256"]
    assert stock["binaries"] == packed["binaries"]
    assert stock["driver_sha256"] == packed["driver_sha256"]
    metrics, nll_deltas, divergences, relative_errors = [], [], [], []
    for a, b in zip(stock["fixed_token"], packed["fixed_token"], strict=True):
        assert a["id"] == b["id"] and a["prompt_sha256"] == b["prompt_sha256"]
        x, y = [np.load(work / r["logits_file"]) for r in (a, b)]
        np.testing.assert_array_equal(x["targets"], y["targets"])
        probe = []
        for index, (l0, l1) in enumerate(zip(x["logits"], y["logits"], strict=True)):
            l0, l1 = l0.astype(np.float64), l1.astype(np.float64)
            c0, c1 = l0 - l0.mean(), l1 - l1.mean()
            rel = float(np.linalg.norm(c1 - c0) / max(np.linalg.norm(c0), 1e-12))
            s0, s1 = l0 - l0.max(), l1 - l1.max()
            logp0 = s0 - np.log(np.exp(s0).sum())
            logp1 = s1 - np.log(np.exp(s1).sum())
            kl = float(np.sum(np.exp(logp0) * (logp0 - logp1)))
            delta = b["nll_nats"][index] - a["nll_nats"][index]
            relative_errors.append(rel)
            divergences.append(kl)
            nll_deltas.append(delta)
            probe.append(
                {
                    "token": index,
                    "centered_logit_relative_l2": rel,
                    "max_logit_abs_error": float(np.max(np.abs(l1 - l0))),
                    "kl_nats": kl,
                    "stock_nll_nats": a["nll_nats"][index],
                    "kv_nll_nats": b["nll_nats"][index],
                }
            )
        metrics.append({"id": a["id"], "context": a["context"], "tokens": probe})
    assert len(nll_deltas) == 96
    assert (
        len(stock["retrieval"])
        == len(packed["retrieval"])
        >= CRITERIA["retrieval_samples"]
    )
    for a, b in zip(stock["retrieval"], packed["retrieval"], strict=True):
        assert (a["id"], a["prompt_sha256"], a["query_sha256"]) == (
            b["id"],
            b["prompt_sha256"],
            b["query_sha256"],
        )
    extended = {}
    for n in sorted({r["context"] for r in stock["retrieval"] if r["context"] > 8192}):
        extended[n] = {
            name: sum(r["correct"] for r in run["retrieval"] if r["context"] == n)
            for name, run in (("stock", stock), (mode, packed))
        }
    counts = {
        "stock": sum(r["correct"] for r in stock["retrieval"] if r["context"] <= 8192),
        mode: sum(r["correct"] for r in packed["retrieval"] if r["context"] <= 8192),
    }
    mean_nll, mean_kl, max_rel = (
        float(np.mean(nll_deltas)),
        float(np.mean(divergences)),
        max(relative_errors),
    )
    checks = {
        "baseline_retrieval": counts["stock"]
        >= CRITERIA["minimum_stock_retrieval_correct"],
        "paired_retrieval": counts["stock"] - counts[mode]
        <= CRITERIA["maximum_retrieval_correct_drop"],
        "fixed_token_nll": mean_nll <= CRITERIA["maximum_mean_nll_increase_nats"],
        "fixed_token_kl": mean_kl <= CRITERIA["maximum_mean_kl_nats"],
        "fixed_token_logits": max_rel <= CRITERIA["maximum_centered_logit_relative_l2"],
    }
    result = {
        "schema_version": 1,
        "provenance": json.loads((work / "provenance.json").read_text()),
        "binaries": stock["binaries"],
        "status": "passed" if all(checks.values()) else "failed",
        "criteria": CRITERIA,
        "checks": checks,
        "criterion_origin": "Provisional thresholds chosen by Codex before this campaign; not requirements from Rajeev, hip-ep or the paper",
        "logit_artifacts": {
            variant: [
                {key: record[key] for key in ("id", "logits_file", "logits_sha256")}
                for record in result["fixed_token"]
            ]
            for variant, result in (("stock", stock), (mode, packed))
        },
        "fixture_sha256": stock["fixture_sha256"],
        "scored_tokens": 96,
        "mean_nll_increase_nats": mean_nll,
        "mean_kl_nats": mean_kl,
        "maximum_centered_logit_relative_l2": max_rel,
        "retrieval_correct": counts,
        "extended_retrieval_correct": extended,
        "retrieval_losses_vs_stock": [
            a["id"]
            for a, b in zip(stock["retrieval"], packed["retrieval"], strict=True)
            if a["correct"] and not b["correct"]
        ],
        "fixed_token": metrics,
        "retrieval": {"stock": stock["retrieval"], mode: packed["retrieval"]},
        "scope": "Authored 2K/8K retrieval and 512/4K/8K fixed-token probes on one model export. Not general answer quality, LongBench, or a Pareto frontier. Append conversations have mode-generated acknowledgement tokens; fixed-token probes have identical teacher-forced histories.",
    }
    write_json(
        work
        / (
            "quality-summary.json" if mode == "k8v8" else f"quality-summary-{mode}.json"
        ),
        result,
    )
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "status",
                    "checks",
                    "retrieval_correct",
                    "mean_nll_increase_nats",
                    "mean_kl_nats",
                    "maximum_centered_logit_relative_l2",
                )
            }
        ),
        flush=True,
    )
    return all(checks.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp16-model", type=Path)
    parser.add_argument("--k8v8-model", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--mode", choices=("stock", "ring", "k8v8", "tq4"), help=argparse.SUPPRESS
    )
    parser.add_argument("--model", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--work", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--ring", action="store_true", help="Also check Ring with the FP16 model"
    )
    parser.add_argument("--tq4-model", type=Path)
    parser.add_argument("--native-genai", action="store_true")
    parser.add_argument(
        "--extra-contexts",
        type=int,
        choices=[32768, 65536, 131072],
        nargs="*",
        default=[],
    )
    args = parser.parse_args()
    if args.mode:
        return evaluate_mode(args)
    if not (args.fp16_model and args.k8v8_model and args.out):
        parser.error("provide --fp16-model, --k8v8-model and a fresh --out")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "acceptance-criteria.json", CRITERIA)
    import onnx

    modes = {"stock": args.fp16_model, "k8v8": args.k8v8_model}
    if args.ring:
        modes["ring"] = args.fp16_model
    if args.tq4_model:
        modes["tq4"] = args.tq4_model
    prepared = []
    reference_nodes, reference_weights = None, None
    for mode, directory in modes.items():
        directory = directory.resolve()
        cfg = json.loads((directory / "genai_config.json").read_text())
        decoder = cfg["model"]["decoder"]
        assert decoder["head_size"] == 256
        graph_path = directory / decoder["filename"]
        graph = onnx.load(graph_path, load_external_data=False).graph
        nodes = [node.SerializeToString() for node in graph.node]
        weights = {
            path.name: (path.stat().st_dev, path.stat().st_ino, path.stat().st_size)
            for path in directory.glob("*.data")
        }
        assert weights, "Prepared models must share hard-linked external weights"
        if reference_nodes is None:
            reference_nodes, reference_weights = nodes, weights
        assert nodes == reference_nodes and weights == reference_weights
        prepared.append(
            {
                "mode": mode,
                "path": str(directory),
                "weights": weights,
                "graph_sha256": hashlib.sha256(graph_path.read_bytes()).hexdigest(),
                "config_sha256": hashlib.sha256(
                    (directory / "genai_config.json").read_bytes()
                ).hexdigest(),
            }
        )
    write_json(
        args.out / "provenance.json",
        {
            "prepared_models": prepared,
            "same_nodes": True,
            "same_weight_inodes": True,
            "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "package_provenance": json.loads(
                Path(os.environ["HIPEP_BENCH_PROVENANCE"]).read_text()
            )
            if os.environ.get("HIPEP_BENCH_PROVENANCE")
            else {},
        },
    )
    for mode, model in modes.items():
        command = [
            sys.executable,
            __file__,
            "--mode",
            mode,
            "--model",
            str(model.resolve()),
            "--work",
            str(args.out),
        ]
        if args.native_genai:
            command.append("--native-genai")
        command.extend(["--extra-contexts", *map(str, args.extra_contexts)])
        with (args.out / f"{mode}.log").open("w") as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    checks = [compare_modes(args.out, mode) for mode in modes if mode != "stock"]
    if not all(checks):
        raise SystemExit(
            "Bounded quality acceptance criteria failed; inspect quality-summary.json"
        )


if __name__ == "__main__":
    main()
