#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Frozen shared CoT inputs, local-only generations and atomic receipts."""

import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "_local/common-longbench"
DATA = WORK / "data"
PACKET = ROOT / "docs/reproducibility/common-longbench-hip-ep"


def load(path):
    for attempt in range(100):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except PermissionError:
            if attempt == 99:
                raise
            time.sleep(0.05)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=True, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    for attempt in range(100):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 99:
                raise
            time.sleep(0.05)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def wrapper(model, tokenizer, text):
    if model == "olmo":
        return "User:\n" + text + "\n\nAssistant:\n"
    return tokenizer.apply_chat_template(
        [dict(role="user", content=text)],
        tokenize=False,
        add_generation_prompt=True,
        **({"enable_thinking": False} if model == "qwen" else {}),
    )


def final_prompt(model, tokenizer, item, reasoning):
    return wrapper(
        model, tokenizer, item["answer_template"].replace("$COT$", reasoning.strip())
    )


def items(model, phase):
    return load(DATA / model / ("pilot.json" if phase == "pilot" else "cot.json"))


def config():
    return load(WORK / "protocol.json")


def layout(model, variant):
    if model == "llama":
        return dict(
            install=ROOT / "_local/llama-qsa/install",
            tokenizer=WORK / "tokenizers/llama",
            folder=ROOT
            / "_local/llama-qsa/models"
            / ("Original" if variant == "Original" else "Eight"),
            graph="original.onnx",
            asset="llama-eight",
            threshold=2052,
        )
    if model == "olmo":
        return dict(
            install=ROOT / "_local/qsa/native-gqa/install",
            tokenizer=WORK / "tokenizers/olmo",
            folder=ROOT
            / "_local/qsa/native-gqa/models"
            / ("Original" if variant == "Original" else "Changed"),
            graph="original.onnx",
            asset="olmo-four",
            threshold=515,
        )
    return dict(
        install=ROOT / "_local/qwen-qsa/native-gqa/install",
        tokenizer=WORK / "tokenizers/qwen",
        folder=ROOT
        / (
            "_local/qwen-qsa/native-gqa/models/Original"
            if variant == "Original"
            else "_local/qwen-qsa/eight-qsa-v1/models/Eight"
        ),
        graph="default.onnx",
        asset="qwen-eight",
        threshold=2052,
    )


def validate_inputs():
    cfg = config()
    manifest = load(DATA / "manifest.json")
    assert sha(DATA / "manifest.json") == cfg["source_manifest_sha256"]
    for name, expected in manifest["sha256"].items():
        if (DATA / name).exists():
            assert sha(DATA / name) == expected, name
    for name, expected in cfg["source_dataset_files_sha256"].items():
        assert sha(DATA / name) == expected, name
    for model in cfg["execution_order"]:
        assert {r["id"] for r in items(model, "pilot")} == set(
            cfg["excluded_pilot_ids"]
        )
        assert {r["id"] for r in items(model, "test")} == set(cfg["question_ids"])
        assert not set(cfg["question_ids"]) & set(cfg["excluded_pilot_ids"])
    spec = importlib.util.spec_from_file_location(
        "pinned_longbench_extract", DATA / "extractor.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    extract = module.extract_answer
    for text, expected in [
        ("The correct answer is (A)", "A"),
        ("**The correct answer is B**", "B"),
        ("A", None),
        ("the correct answer is (D)", None),
        ("The correct answer is (C). The correct answer is (D)", "C"),
    ]:
        assert extract(text) == expected
    return cfg, extract
