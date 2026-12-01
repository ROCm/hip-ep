#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""CPU-only tokenizer, sealed-prompt and source-ID qualification."""

import hashlib
import struct
from protocol import (
    ROOT,
    WORK,
    DATA,
    items,
    layout,
    load,
    save,
    sha,
    text_sha,
    wrapper,
    validate_inputs,
)
from transformers import AutoTokenizer


def main():
    cfg, extract = validate_inputs()
    rows = []
    tokenizers = {}
    metadata = load(
        ROOT.parent
        / "sparse-attn/docs/reproducibility/common-longbench-prompt-lengths.json"
    )
    assert (
        sha(
            ROOT.parent
            / "sparse-attn/docs/reproducibility/common-longbench-prompt-lengths.json"
        )
        == cfg["source_prompt_metadata_sha256"]
    )
    for model in cfg["execution_order"]:
        folder = layout(model, "Original")["tokenizer"]
        tok = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False
        )
        template = tok.chat_template or ""
        assert (
            text_sha(template) == cfg["models"][model]["tokenizer_chat_template_sha256"]
        ), model
        tokenizers[model] = dict(
            folder=str(folder),
            chat_template_sha256=text_sha(template),
            files_sha256={
                p.name: sha(p)
                for p in folder.iterdir()
                if p.is_file()
                and (
                    p.name.startswith("tokenizer")
                    or p.name in ["special_tokens_map.json", "generation_config.json"]
                )
            },
        )
        for phase in ["pilot", "test"]:
            for item in items(model, phase):
                prompt = item["prompts"]["reasoning"]
                assert text_sha(prompt) == item["prompt_sha256"]["reasoning"]
                marker = "HIP_EP_UNIQUE_PROMPT_MARKER_20261130"
                prefix, suffix = wrapper(model, tok, marker).split(marker)
                assert prompt.startswith(prefix) and prompt.endswith(suffix)
                body = prompt[
                    len(prefix) : len(prompt) - len(suffix) if suffix else None
                ]
                assert wrapper(model, tok, body) == prompt
                ids = tok.encode(prompt, add_special_tokens=False)
                assert len(ids) == item["prompt_tokens"]["reasoning"]
                if phase == "test":
                    expected = next(
                        r
                        for r in metadata["rows"]
                        if r["model"] == model
                        and r["mode"] == "cot"
                        and r["stage"] == "reasoning"
                        and r["id"] == item["id"]
                    )
                    assert expected["prompt_sha256"] == text_sha(prompt) and expected[
                        "native_prompt_tokens"
                    ] == len(ids)
                assert len(ids) + 4096 <= 65536
                rows.append(
                    dict(
                        model=model,
                        phase=phase,
                        id=item["id"],
                        shared_bin=item["bin"],
                        native_prompt_tokens=len(ids),
                        prompt_sha256=text_sha(prompt),
                        input_token_ids_sha256=hashlib.sha256(
                            struct.pack("<" + "q" * len(ids), *ids)
                        ).hexdigest(),
                    )
                )
        print(
            model,
            "tokenized36; largest",
            max(r["native_prompt_tokens"] for r in rows if r["model"] == model),
            flush=True,
        )
    remote = load(WORK / "source-token-qualification.json")
    assert remote["manifest_sha256"] == cfg["source_manifest_sha256"]
    assert len(remote["rows"]) == len(rows) == 108
    for row in rows:
        other = next(
            r
            for r in remote["rows"]
            if (r["model"], r["phase"], r["id"])
            == (row["model"], row["phase"], row["id"])
        )
        assert all(row[k] == v for k, v in other.items()), (row["model"], row["id"])
    save(
        WORK / "input-qualification.json",
        dict(
            state="passed",
            source_token_ids_match=True,
            source_token_receipt_sha256=sha(WORK / "source-token-qualification.json"),
            rows=rows,
            tokenizers=tokenizers,
            source_protocol_sha256=sha(WORK / "protocol.json"),
            source_manifest_sha256=sha(DATA / "manifest.json"),
            extractor_sha256=sha(DATA / "extractor.py"),
            gpu_initialized=False,
        ),
    )


if __name__ == "__main__":
    main()
