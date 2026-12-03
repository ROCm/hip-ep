#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Independent scalar/hash audit; rejects raw text and incomplete final receipts."""

import argparse
from protocol import PACKET, load, sha, text_sha


def inspect(value, path=""):
    if isinstance(value, dict):
        assert not set(value) & {
            "text",
            "tokens",
            "prompt",
            "prompts",
            "answer_template",
            "input_ids",
            "generated_token_ids",
        }, path
        for key, item in value.items():
            inspect(item, path + "/" + key)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            inspect(item, path + "/" + str(index))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    manifest = load(PACKET / "manifest.json")
    assert manifest["report_script_sha256"] == sha(PACKET / "report-source.py.txt")
    assert manifest["report_script_normalized_lf_sha256"] == text_sha(
        (PACKET.parents[2] / "scripts/longbench_hip/report.py").read_text(
            encoding="utf-8"
        )
    )
    cfg = load(PACKET / "protocol.json")
    campaign = load(PACKET / "campaign-receipt.json")
    assert campaign["protocol_sha256"] == sha(PACKET / "protocol.json")
    for name, digest in campaign["source_hashes"].items():
        assert sha(PACKET / "driver-source" / (name + ".txt")) == digest
    assert set(manifest["files_sha256"]) == {
        p.relative_to(PACKET).as_posix()
        for p in PACKET.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    for name, digest in manifest["files_sha256"].items():
        assert sha(PACKET / name) == digest, name
    for path in PACKET.rglob("*.json"):
        inspect(load(path), str(path))
    states = {}
    for model in cfg["execution_order"]:
        report = load(PACKET / (model + "-results.json"))
        states[model] = report["state"]
        if report["state"] == "complete_audited":
            outcomes = report["question_outcomes"]
            assert len(outcomes) == 30 and {r["id"] for r in outcomes} == set(
                cfg["question_ids"]
            )
            assert (
                report["layers"] == cfg["models"][model]["layers"]
                and report["model"] == cfg["models"][model]["name"]
            )
            assert report["scores"]["Original"] == sum(
                r["Original_correct"] for r in outcomes
            )
            assert report["scores"]["Changed"] == sum(
                r["Changed_correct"] for r in outcomes
            )
            assert (
                sum(
                    report["scores"][k]
                    for k in [
                        "original_only_lost",
                        "qsa_only_gained",
                        "both_correct",
                        "both_wrong",
                    ]
                )
                == 30
            )
            assert len(report["stages"]) == 120
            assert report["stages"] == load(PACKET / (model + "-stage-scalars.json"))
            for variant in ["Original", "Changed"]:
                for name in ["worker.py", "protocol.py"]:
                    assert (
                        report["identities"][variant]["source_sha256"][
                            "scripts/longbench_hip/" + name
                        ]
                        == campaign["source_hashes"][name]
                    )
                for row in outcomes:
                    status = row[variant + "_final_parse_status"]
                    assert status in ["parsed", "unparseable"]
                    assert status == "parsed" or not row[variant + "_correct"]
                assert report["final_parse_counts"][variant] == {
                    status: sum(
                        r[variant + "_final_parse_status"] == status for r in outcomes
                    )
                    for status in ["parsed", "unparseable"]
                }
                stages = [r for r in report["stages"] if r["variant"] == variant]
                assert len(stages) == 60
                for question in cfg["question_ids"]:
                    assert {r["stage"] for r in stages if r["case_id"] == question} == {
                        "reasoning",
                        "final",
                    }
            assert len(report["runs"]) == 4 and all(
                r["status"]["integrity"] == "passed" for r in report["runs"]
            )
        elif not args.partial:
            assert report["state"] == "blocked_or_failed" and report["missing_ids"]
            assert not report.get("scores") and not report["question_outcomes"]
    if not args.partial:
        assert campaign["state"] == "generation_finished_pending_audit"
    print("Scalar packet verified", states)


if __name__ == "__main__":
    main()
