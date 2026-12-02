#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Qualify the released native tokenizer/template against sealed source inputs."""

import os

from protocol import (
    ROOT,
    WORK,
    MODELS,
    SEALED,
    save,
    sha,
    text_sha,
    module,
    load_oga,
    native_wrapper,
    native_template,
    SPEC,
)


def main():
    # Every source is pinned and local; avoid background HF network/telemetry
    # work keeping an otherwise completed CPU preparation process alive.
    for name in [
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "HF_HUB_DISABLE_TELEMETRY",
        "ORT_DISABLE_TELEMETRY",
    ]:
        os.environ[name] = "1"
    import hashlib
    import numpy as np
    from transformers import AutoTokenizer

    sealed = module(ROOT / "scripts/longbench_hip/protocol.py", "sealed_longbench")
    cfg, _ = sealed.validate_inputs()
    og = load_oga()
    tokenizer = og.Tokenizer(str(MODELS / "Original"))
    source_tokenizer = AutoTokenizer.from_pretrained(
        SEALED / "tokenizers" / SPEC["model"], local_files_only=True
    )
    release_tokenizer = AutoTokenizer.from_pretrained(
        MODELS / "Original", local_files_only=True
    )
    marker = "QSA_SEALED_BODY_20261130"
    wrapped = sealed.wrapper(SPEC["model"], source_tokenizer, marker)
    prefix, suffix = wrapped.split(marker)
    records, private = [], []
    for phase in ["pilot", "test"]:
        for item in sealed.items(SPEC["model"], phase):
            assert item["answer_template"].count("$COT$") == 1
            prompt = item["prompts"]["reasoning"]
            assert text_sha(prompt) == item["prompt_sha256"]["reasoning"]
            assert prompt.startswith(prefix) and prompt.endswith(suffix)
            body = prompt[len(prefix) : len(prompt) - len(suffix)]
            assert sealed.wrapper(SPEC["model"], source_tokenizer, body) == prompt
            native = native_wrapper(tokenizer, body)
            expected = release_tokenizer.apply_chat_template(
                [dict(role="user", content=body)],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            assert native == expected, (
                "Native template rendering disagrees with released Jinja"
            )
            ids = np.asarray(tokenizer.encode(native), dtype=np.int32)
            expected_ids = release_tokenizer.encode(expected, add_special_tokens=False)
            # The shipped OGA tokenizer splits some whitespace runs differently
            # from Transformers. Preserve that native behavior, and prove that
            # the emitted IDs still reconstruct the exact released prompt.
            assert (
                release_tokenizer.decode(
                    ids.tolist(),
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                == native
            )
            assert tokenizer.encode(native).tolist() == ids.tolist()
            row = dict(
                id=item["id"],
                phase=phase,
                shared_bin=item["bin"],
                source_prompt_sha256=text_sha(prompt),
                native_prompt_sha256=text_sha(native),
                native_prompt_tokens=len(ids),
                source_prompt_tokens=item["prompt_tokens"]["reasoning"],
                native_token_ids_sha256=hashlib.sha256(
                    ids.astype("<i4").tobytes()
                ).hexdigest(),
                source_wrapper_equal_native=(native == prompt),
                native_encoding_equal_transformers=ids.tolist() == expected_ids,
                released_transformers_prompt_tokens=len(expected_ids),
                native_ids_reconstruct_exact_prompt=True,
            )
            records.append(row)
            private.append(
                dict(
                    **row,
                    prompt=native,
                    token_ids=ids.tolist(),
                    answer_template=item["answer_template"],
                    answer=item["answer"],
                )
            )
    assert len(records) == 36
    assert {r["id"] for r in records if r["phase"] == "test"} == set(
        cfg["question_ids"]
    )
    save(WORK / "inputs.json", private)
    save(
        WORK / "input-qualification.json",
        dict(
            state="passed",
            gpu_model_loaded=False,
            records=records,
            source_manifest_sha256=sha(SEALED / "data/manifest.json"),
            sealed_protocol_sha256=sha(SEALED / "protocol.json"),
            native_protocol_sha256=sha(WORK / "protocol.json"),
            native_template_sha256=text_sha(native_template()),
            native_tokenizer_sha256=sha(MODELS / "Original/tokenizer.json"),
            thinking_policy=(
                "GenAI template_str sets enable_thinking=false before unchanged released Jinja"
                if SPEC["model"] == "qwen"
                else "Released Llama template unchanged; no model-specific thinking switch"
            ),
            native_rendering_equal_released_transformers=True,
            native_ids_reconstruct_exact_prompt=True,
            native_encoding_equal_transformers=all(
                r["native_encoding_equal_transformers"] for r in records
            ),
            tokenizer_difference="Native OGA splits some whitespace runs differently; retain shipping encoding, record each actual native count/hash; no tokenizer fix",
            eos_token_ids=[int(x) for x in tokenizer.eos_token_ids],
            capacity_required=max(
                r["native_prompt_tokens"] for r in records if r["phase"] == "test"
            )
            + 4096,
            driver_sha256=sha(__file__),
            helper_sha256=sha(ROOT / "scripts/qwen_oga_qsa/protocol.py"),
        ),
    )
    print(
        "Qualified native OGA template and token IDs for all 36 sealed cases; no Model/GPU work",
        flush=True,
    )


if __name__ == "__main__":
    main()
