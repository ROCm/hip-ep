#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Qualify native EOS readback, including AMDGPU's omitted terminal sequence EOS."""

import argparse
from pathlib import Path

from engine import Engine
from protocol import WORK, load, save, sha, native_wrapper, SPEC


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant", choices=["Original", "Four", "Eight"], required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay-pilot-final", action="store_true")
    parser.add_argument("--capacity", type=int, default=64277)
    args = parser.parse_args()
    engine = Engine(args.variant, args.output, args.capacity)
    np = engine.np
    factory = engine.generator
    rows = []
    for eos in sorted(engine.eos):
        captured = {}

        class ForcedEOS:
            def __init__(self):
                self.native = factory()

            def append_tokens(self, ids):
                self.native.append_tokens(ids)
                forced = np.full((1, SPEC["vocab"]), -1000, dtype=np.float32)
                forced[0, eos] = 1000
                self.native.set_logits(forced)

            def get_sequence(self, index):
                result = self.native.get_sequence(index)
                captured["sequence_tokens"] = len(result)
                return result

            def __getattr__(self, name):
                return getattr(self.native, name)

        engine.generator = lambda: ForcedEOS()
        row = engine.generate("Return one letter.", 3)
        assert row["output_token_ids"] == [eos] and row["stopped_on_eos"]
        assert not row["hit_token_cap"] and row["decode_model_forwards"] == 0
        assert captured["sequence_tokens"] == row["prompt_tokens"]
        rows.append(
            dict(
                control="forced_native_eos_readback",
                eos_token_id=eos,
                prompt_tokens=row["prompt_tokens"],
                emitted_tokens=row["output_tokens"],
                native_sequence_tokens=captured["sequence_tokens"],
                terminal_eos_omitted_from_sequence=True,
                passed=True,
            )
        )
    engine.generator = factory
    if args.replay_pilot_final:
        case_id = "66f0ed5a821e116aacb265ab"
        source = (
            WORK
            / "attempts/eos-sequence-01/results/Original/pilot"
            / case_id
            / "reasoning.json"
        )
        reasoning = load(source)
        item = next(r for r in load(WORK / "inputs.json") if r["id"] == case_id)
        prompt = native_wrapper(
            engine.tokenizer,
            item["answer_template"].replace("$COT$", reasoning["text"].strip()),
        )
        row = engine.generate(prompt, 128)
        save(args.output / "replayed-final-local.json", row)
        assert row["stopped_on_eos"] and not row["hit_token_cap"]
        rows.append(
            dict(
                control="failed_pilot_final_replay",
                id=case_id,
                reasoning_source_sha256=sha(source),
                prompt_sha256=row["prompt_sha256"],
                prompt_tokens=row["prompt_tokens"],
                output_tokens=row["output_tokens"],
                stopped_on_eos=True,
                passed=True,
                local_row_sha256=sha(args.output / "replayed-final-local.json"),
            )
        )
    save(
        args.output / "receipt.json",
        dict(
            state="passed",
            variant=args.variant,
            rows=rows,
            build_proof_sha256=sha(WORK / "build-proof.json"),
            engine_source_sha256=sha(Path(__file__).with_name("engine.py")),
            control_source_sha256=sha(__file__),
            source_contract="Pinned GenAI AMDGPU CreateGreedy delegates to CPU; SelectTop skips sequence append after SetNextToken marks batch done",
            model_and_runtime_unchanged=True,
        ),
    )
    print("Native EOS controls passed:", args.variant, flush=True)


if __name__ == "__main__":
    main()
