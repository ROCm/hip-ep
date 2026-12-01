#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Recompute portable native-OGA aggregates without models, data or GPU access."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import statistics


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--packet",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "docs/reproducibility/qwen-oga-eight-hip-ep",
    )
    parser.add_argument("--performance-only", action="store_true")
    args = parser.parse_args()
    packet = args.packet
    manifest = load(packet / "manifest.json")
    assert manifest["state"] == (
        "performance_complete_quality_pending"
        if args.performance_only
        else "complete_audited"
    )
    files = {
        str(p.relative_to(packet)).replace("\\", "/")
        for p in packet.rglob("*")
        if p.is_file() and p.name not in ["manifest.json", ".gitattributes"]
    }
    assert files == set(manifest["files_sha256"])
    for name, expected in manifest["files_sha256"].items():
        assert digest(packet / name) == expected, name
    assert (
        digest(packet / "report-source.py.txt") == manifest["aggregation_source_sha256"]
    )
    assert (
        hashlib.sha256(
            (packet / "report-source.py.txt").read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        == manifest["aggregation_source_normalized_lf_sha256"]
    )
    protocol = load(packet / "protocol.json")
    export = load(packet / "export.json")
    assert (
        protocol["revision"]
        == export["revision"]
        == "9b37cf56a001720ba7ce98ff80ea651b02e5931b"
    )
    layers = [3, 7, 23, 27, 31, 35, 39, 63]
    assert protocol["layers"] == export["layers"] == layers
    assert (
        export["backbone_initializers_unchanged"]
        and export["non_selected_nodes_unchanged"]
        and export["ordinary_graph_inputs_outputs_unchanged"]
    )
    assert len(export["selector_tensors"]) == 32 and set(export["boundaries"]) == set(
        map(str, layers)
    )
    release_source = load(packet / "release-file-manifest-source.json")
    assert (
        hashlib.sha256(release_source["source_utf8"].encode("utf-8")).hexdigest()
        == release_source["source_sha256"]
        == export["release_manifest_sha256"]
    )
    assert json.loads(release_source["source_utf8"]) == load(
        packet / "release-file-manifest.json"
    )
    assert export["genai_qsa_patch_required"] is False
    qualification = load(packet / "qualification.json")
    assert (
        qualification["state"] == "passed"
        and load(packet / "append-validation.json")["state"] == "passed"
    )
    for arm, expected in qualification["controls"].items():
        assert digest(packet / "qualification" / arm / "qualification.json") == expected
    proof = load(packet / "input-qualification.json")
    assert proof["state"] == "passed" and proof["native_ids_reconstruct_exact_prompt"]
    assert (
        len(protocol["question_ids"]) == 30 and len(set(protocol["question_ids"])) == 30
    )
    assert not set(protocol["question_ids"]) & set(protocol["excluded_pilot_ids"])
    perf = load(packet / "performance.json")
    if (packet / "generation-readback-fix.json").exists():
        fix = load(packet / "generation-readback-fix.json")
        eos = load(packet / "eos-validation.json")
        assert fix["state"] == eos["state"] == "passed"
        assert fix["only_post_generation_sequence_assertion_changed"]
        assert (
            fix["build_proof_sha256"]
            == eos["build_proof_sha256"]
            == perf["build_proof_sha256"]
        )
        assert fix["eos_control_sha256"] == digest(packet / "eos-validation.json")
        old_path = packet / "performance-driver-source/engine.py.txt"
        new_path = packet / "driver-source/engine.py.txt"
        assert digest(old_path) == fix["old_engine_sha256"]
        assert digest(new_path) == fix["new_engine_sha256"]
        tests = [
            "assert sequence[len(ids):].tolist() == tokens",
            "assert sequence[len(ids):].tolist() == tokens or (tokens[-1] in self.eos and gen.is_done() and sequence[len(ids):].tolist() == tokens[:-1])",
        ]

        class NormalizeReadbackAssertion(ast.NodeTransformer):
            def __init__(self, test):
                self.expected = ast.dump(ast.parse(test).body[0].test)
                self.count = 0

            def visit_Assert(self, node):
                if ast.dump(node.test) == self.expected:
                    self.count += 1
                    return ast.Assert(test=ast.Constant(True), msg=None)
                return self.generic_visit(node)

        normalized = []
        for path, test in zip([old_path, new_path], tests):
            normalizer = NormalizeReadbackAssertion(test)
            normalized.append(
                ast.dump(normalizer.visit(ast.parse(path.read_text(encoding="utf-8"))))
            )
            assert normalizer.count == 1
        assert normalized[0] == normalized[1]
        for arm in ["Original", "Eight"]:
            control = eos["arms"][arm]["receipt"]
            assert control["state"] == "passed"
            assert control["engine_source_sha256"] == fix["new_engine_sha256"]
            forced = [
                r
                for r in control["rows"]
                if r["control"] == "forced_native_eos_readback"
            ]
            assert {r["eos_token_id"] for r in forced} == {248044, 248046}
            assert all(
                r["passed"] and r["terminal_eos_omitted_from_sequence"] for r in forced
            )
    if "additional_attention_controls_sha256" in perf:
        attention_path = packet / "attention-validation.json"
        assert digest(attention_path) == perf["additional_attention_controls_sha256"]
        attention = load(attention_path)
        assert attention["state"] == "passed" and len(attention["rows"]) == 6
        assert attention["build_proof_sha256"] == perf["build_proof_sha256"]
        assert (
            digest(packet / "attention-control-source.py.txt")
            == attention["source_sha256"]
        )
        assert all(
            r["finite"]
            and r["future_kv_poisoned"]
            and r["relative_rms"] < 0.003
            and r["max_abs"] < 0.005
            for r in attention["rows"]
        )
    assert perf["graph_capture_policy_sha256"] == digest(
        packet / "graph-capture-policy.json"
    )
    assert (
        perf["state"] == "complete_audited"
        and len(perf["raw_rows"]) == 18
        and len(perf["warmup_rows"]) == 6
    )
    for summary in perf["summary"]:
        length = summary["prompt_tokens"]
        common_hashes = set()
        for variant in ["Original", "Eight"]:
            rows = [
                r
                for r in perf["raw_rows"]
                if r["variant"] == variant and r["prompt_tokens"] == length
            ]
            assert len(rows) == 3 and sorted(r["trial"] for r in rows) == [0, 1, 2]
            arm = summary["arms"][variant]
            for key in [
                "prefill_seconds",
                "ttft_seconds",
                "decode_ms_per_model_forward",
                "decode_tokens_per_second",
            ]:
                assert statistics.median(r[key] for r in rows) == arm[key]
            assert length / arm["prefill_seconds"] == arm["prefill_tokens_per_second"]
            assert (
                max(r["peak_tracked_bytes"] for r in rows)
                == arm["max_peak_tracked_bytes"]
            )
            for row in rows:
                assert (
                    row["generated_tokens"] == 128
                    and row["decode_model_forwards"] == 127
                )
                assert row["capacity"] == length + 128
                assert row["logical_decode_forwards"] == 127
                assert row["source_derived_decoder_session_runs"] == (
                    128 if variant == "Original" else 127
                )
                assert (
                    abs(row["decode_tokens_per_second"] * row["decode_seconds"] - 127)
                    < 1e-9
                )
                engine = load(
                    packet / "runtime" / str(length) / f"{row['trial']}-{variant}.json"
                )
                assert (
                    digest(
                        packet
                        / "runtime"
                        / str(length)
                        / f"{row['trial']}-{variant}.json"
                    )
                    == row["engine_sha256"]
                )
                assert engine["native_oga_qualified"] and engine[
                    "actual_loaded_ort_version"
                ].startswith("1.31.0")
                assert (
                    engine["genai_version"] == "0.19.0"
                    and engine["genai_qsa_patch_applied"] is False
                )
                assert engine["graph_sha256"] == (
                    export["release_files"]["text.onnx"]["sha256"]
                    if variant == "Original"
                    else export["derivative_graph_sha256"]
                )
                common_hashes.add(row["prompt_token_ids_sha256"])
        assert len(common_hashes) == 1
        a, b = summary["arms"]["Original"], summary["arms"]["Eight"]
        assert (
            summary["prefill_speed_ratio"]
            == a["prefill_seconds"] / b["prefill_seconds"]
        )
        assert (
            summary["decode_speed_ratio"]
            == a["decode_ms_per_model_forward"] / b["decode_ms_per_model_forward"]
        )
    if not args.performance_only:
        quality = load(packet / "quality.json")
        assert quality["state"] == "complete_audited" and quality["layers"] == layers
        outcomes = quality["question_outcomes"]
        assert len(outcomes) == 30 and {r["id"] for r in outcomes} == set(
            protocol["question_ids"]
        )
        scores = quality["scores"]
        assert scores["cases"] == 30
        assert scores["Original"] == sum(r["Original_correct"] for r in outcomes)
        assert scores["Eight"] == sum(r["Changed_correct"] for r in outcomes)
        assert scores["lost"] == sum(
            r["Original_correct"] and not r["Changed_correct"] for r in outcomes
        )
        assert scores["gained"] == sum(
            r["Changed_correct"] and not r["Original_correct"] for r in outcomes
        )
        assert (
            scores["both_correct"]
            + scores["both_wrong"]
            + scores["lost"]
            + scores["gained"]
            == 30
        )
        lost = [
            r for r in outcomes if r["Original_correct"] and not r["Changed_correct"]
        ]
        modes = quality["loss_failure_modes"]
        assert modes["unparseable_final"] == sum(
            r["arms"]["Eight"]["unparseable"] for r in lost
        )
        assert modes["parsed_incorrect_final"] == sum(
            not r["arms"]["Eight"]["unparseable"] for r in lost
        )
        assert modes["final_cap"] == sum(r["arms"]["Eight"]["final_cap"] for r in lost)
        assert modes["reasoning_cap"] == sum(
            r["arms"]["Eight"]["reasoning_cap"] for r in lost
        )
        stages = load(packet / "stage-scalars.json")["records"]
        assert len(stages) == 120
        assert len({(r["id"], r["variant"], r["stage"]) for r in stages}) == 120
        expected = {r["id"]: r for r in proof["records"] if r["phase"] == "test"}
        for row in stages:
            assert (
                row["fresh_generator"] and row["stopped_on_eos"] != row["hit_token_cap"]
            )
            assert (
                0
                < row["output_tokens"]
                <= (4096 if row["stage"] == "reasoning" else 128)
            )
            assert row["decode_model_forwards"] == row["output_tokens"] - 1
            assert row["logical_decode_forwards"] == row["decode_model_forwards"]
            assert row["source_derived_decoder_session_runs"] == (
                row["decode_model_forwards"]
                + int(row["variant"] == "Original" and row["output_tokens"] >= 2)
            )
            if row["stage"] == "reasoning":
                assert (
                    row["prompt_sha256"] == expected[row["id"]]["native_prompt_sha256"]
                )
                assert (
                    row["prompt_tokens"] == expected[row["id"]]["native_prompt_tokens"]
                )
            exposure = row["pruning_exposure"]
            assert row["dispatch_counts"]["pruned_query_rows"] == 8 * (
                exposure["prefill_query_positions"]
                + exposure["decode_forward_query_positions"]
            )
        assert (
            sum(b["cases"] for b in quality["native_oga_reasoning_bins"].values()) == 30
        )
        assert [b["cases"] for b in quality["shared_cohort_bins"].values()] == [
            10,
            10,
            10,
        ]
        for arm in ["Original", "Eight"]:
            parse = quality["final_parse_counts"][arm]
            assert parse["parsed"] + parse["unparseable"] == 30
            assert parse["unparseable"] == sum(
                r["arms"][arm]["unparseable"] for r in outcomes
            )
            for phase in ["reasoning", "final"]:
                rows = [
                    r for r in stages if r["variant"] == arm and r["stage"] == phase
                ]
                summary = quality["generation_summary"][arm][phase]
                assert summary["cases"] == len(rows) == 30
                for name, key in [
                    ("input_tokens", "prompt_tokens"),
                    ("output_tokens", "output_tokens"),
                ]:
                    values = [r[key] for r in rows]
                    assert summary[name] == dict(
                        minimum=min(values),
                        median=statistics.median(values),
                        maximum=max(values),
                        total=sum(values),
                    )
                assert summary["native_eos_stops"] == sum(
                    r["stopped_on_eos"] for r in rows
                )
                assert summary["token_caps"] == sum(r["hit_token_cap"] for r in rows)
                assert summary["native_eos_stops"] + summary["token_caps"] == 30
                assert summary["pruning_active_stages"] == sum(
                    r["dispatch_counts"]["pruned_query_rows"] > 0 for r in rows
                )
        for edge in [16384, 32768, 65536]:
            lower = 0 if edge == 16384 else edge // 2
            for group, selected in [
                (
                    "native_oga_reasoning_bins",
                    [r for r in outcomes if lower <= r["native_prompt_tokens"] < edge],
                ),
                (
                    "shared_cohort_bins",
                    [r for r in outcomes if r["shared_bin"] == edge],
                ),
            ]:
                bucket = quality[group][str(edge)]
                assert bucket["cases"] == len(selected)
                assert bucket["Original"] == sum(
                    r["Original_correct"] for r in selected
                )
                assert bucket["Eight"] == sum(r["Changed_correct"] for r in selected)
                assert bucket["lost"] == sum(
                    r["Original_correct"] and not r["Changed_correct"] for r in selected
                )
                assert bucket["gained"] == sum(
                    r["Changed_correct"] and not r["Original_correct"] for r in selected
                )
    # These forbidden payload fields must never reach the portable packet.
    forbidden = {"text", "prompt", "token_ids", "output_token_ids", "answer_template"}

    def visit(value):
        if isinstance(value, dict):
            assert not forbidden.intersection(value), forbidden.intersection(value)
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for path in packet.rglob("*.json"):
        if path.name != "release-file-manifest.json":
            visit(load(path))
    print(
        "Portable native OGA packet verified: all hashes, phase medians, identities and paired outcomes",
        flush=True,
    )


if __name__ == "__main__":
    main()
