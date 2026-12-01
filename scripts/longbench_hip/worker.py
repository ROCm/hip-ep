#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""One resident native variant; full-cap CoT with durable stage checkpoints."""

# ruff: noqa: E402
import argparse
import ctypes
import hashlib
import json
import os
import platform
import struct
import sys
import time
import traceback
from pathlib import Path
from protocol import (
    ROOT,
    WORK,
    items,
    layout,
    load,
    save,
    sha,
    text_sha,
    final_prompt,
    validate_inputs,
)


def power():
    class Status(ctypes.Structure):
        _fields_ = [
            ("ac", ctypes.c_ubyte),
            ("flag", ctypes.c_ubyte),
            ("percent", ctypes.c_ubyte),
            ("reserved", ctypes.c_ubyte),
            ("life", ctypes.c_uint32),
            ("full", ctypes.c_uint32),
        ]

    status = Status()
    assert ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))
    return dict(ac=int(status.ac), battery_percent=int(status.percent))


def token_sha(ids):
    return hashlib.sha256(struct.pack("<" + "q" * len(ids), *ids)).hexdigest()


def identities(model, variant, cfg, paths):
    import onnx

    sys.path.append(str(ROOT / "scripts/qsa"))
    from selector_assets import get_selector_asset

    asset = get_selector_asset(paths["asset"], offline=True)
    assert cfg["models"][model]["selector_source_sha256"] in [
        asset.spec["compatibility_sha256"],
        asset.spec["source_checkpoint_sha256"],
    ]
    folder = paths["folder"]
    graph = onnx.load(folder / paths["graph"], load_external_data=False)
    exported = load(folder / "export.json")
    if model == "olmo":
        for name, record in exported["artifacts"].items():
            assert sha(folder / name) == record["sha256"], name
    else:
        assert sha(folder / paths["graph"]) == exported["onnx_sha256"]
    external = sorted(
        {
            next(e.value for e in t.external_data if e.key == "location")
            for t in graph.graph.initializer
            if t.external_data
        }
    )
    artifacts = {name: sha(folder / name) for name in external}
    if "data_sha256" in exported:
        assert exported["data_sha256"] in artifacts.values()
    if "selector_data_sha256" in exported:
        assert exported["selector_data_sha256"] == artifacts["qsa.selectors.bin"]
    sparse = [
        n for n in graph.graph.node if n.op_type.endswith("QsaGroupQueryAttention")
    ]
    assert len(sparse) == (
        0 if variant == "Original" else len(cfg["models"][model]["layers"])
    )
    if variant != "Original":
        verified = {}
        for tensor in graph.graph.initializer:
            if tensor.name not in asset.provenance["tensor_records"]:
                continue
            ext = {e.key: e.value for e in tensor.external_data}
            with (folder / ext["location"]).open("rb") as stream:
                stream.seek(int(ext["offset"]))
                digest = hashlib.sha256(stream.read(int(ext["length"]))).hexdigest()
            assert digest == asset.provenance["tensor_records"][tensor.name]["sha256"]
            verified[tensor.name] = digest
        assert set(verified) == set(asset.provenance["tensor_records"])
    binary = {
        p.name: sha(p)
        for p in (paths["install"] / "bin").iterdir()
        if p.suffix in [".dll", ".exe", ".json"]
    }
    sources = [
        Path(__file__),
        Path(__file__).with_name("protocol.py"),
        ROOT / "scripts/qsa/runtime.py",
        ROOT / "scripts/qsa/selector_assets.json",
    ]
    model_dir = (
        ROOT
        / "scripts"
        / ({"llama": "llama_qsa", "olmo": "qsa", "qwen": "qwen_qsa"}[model])
    )
    sources += [
        model_dir
        / ("original_inference.py" if model == "olmo" else "native_inference.py")
    ]
    return dict(
        model=cfg["models"][model]["name"],
        model_key=model,
        variant=variant,
        layers=[] if variant == "Original" else cfg["models"][model]["layers"],
        graph_sha256=sha(folder / paths["graph"]),
        artifacts_sha256=artifacts,
        binary_sha256=binary,
        source_sha256={
            str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in sources
        },
        protocol_sha256=sha(WORK / "protocol.json"),
        input_qualification_sha256=sha(WORK / "input-qualification.json"),
        selector_asset=asset.receipt(),
        native_sparse_nodes=len(sparse),
        training_updates=0,
        precision="native W4A16 group128; FP16 activation/KV; unchanged BF16 selectors; Qwen FP32 recurrent state",
    )


class Engine:
    def __init__(self, model, variant, cfg):
        self.model_key, self.variant, self.cfg = model, variant, cfg
        self.paths = layout(model, variant)
        self.identity = identities(model, variant, cfg, self.paths)
        self.identity_sha = text_sha(json.dumps(self.identity, sort_keys=True))
        path = WORK / "identities" / model / (variant + ".json")
        if path.exists():
            assert load(path) == self.identity, (
                "Model/build/driver identity changed; preserve campaign and investigate"
            )
        else:
            save(path, self.identity)
        os.environ["QSA_HIP_EP_INSTALL"] = str(self.paths["install"])
        os.environ["QSA_MODEL_CACHE"] = str(WORK / "model-cache" / model)
        os.environ.pop("QSA_ORT_PROFILE_DIR", None)
        if model == "llama":
            os.environ["LLAMA_QSA_INSTALL"] = str(self.paths["install"])
        if model == "qwen":
            os.environ["QWEN_QSA_INSTALL"] = str(self.paths["install"])
        model_dir = (
            ROOT
            / "scripts"
            / ({"llama": "llama_qsa", "olmo": "qsa", "qwen": "qwen_qsa"}[model])
        )
        sys.path.insert(0, str(model_dir))
        if model == "olmo":
            from original_inference import Original as Native
        else:
            from native_inference import Native
        import torch
        from transformers import AutoTokenizer

        self.torch = torch
        torch.set_num_threads(2)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.paths["tokenizer"], local_files_only=True, trust_remote_code=False
        )
        assert (
            text_sha(self.tokenizer.chat_template or "")
            == cfg["models"][model]["tokenizer_chat_template_sha256"]
        )
        generation = (
            load(self.paths["tokenizer"] / "generation_config.json")
            if (self.paths["tokenizer"] / "generation_config.json").exists()
            else load(self.paths["tokenizer"] / "config.json")
        )
        eos = generation.get("eos_token_id", self.tokenizer.eos_token_id)
        self.eos = {eos} if isinstance(eos, int) else set(eos)
        self.capacity = cfg["models"][model]["max_reasoning_capacity"]
        started = time.perf_counter()
        self.native = Native(self.paths["folder"], self.capacity)
        self.load_seconds = time.perf_counter() - started
        self.pointers = {k: t.data_ptr() for k, t in self.native.caches.items()}
        self.seen = None

    def forward(self, ids, past=0):
        assert past == 0 or past == self.seen, (past, self.seen)
        output = self.native.forward(ids, past=past)
        assert self.torch.isfinite(output).all(), "Nonfinite native logits"
        assert self.pointers == {k: t.data_ptr() for k, t in self.native.caches.items()}
        self.seen = past + ids.shape[1]
        return output

    def encoded(self, prompt):
        return self.tokenizer.encode(prompt, add_special_tokens=False)

    def tensor(self, ids):
        return self.torch.tensor([ids], device="cuda", dtype=self.torch.int64)

    def qualify(self, status):
        rows = items(self.model_key, "test")
        longest = max(rows, key=lambda r: r["prompt_tokens"]["reasoning"])
        ids = self.encoded(longest["prompts"]["reasoning"])
        assert len(ids) + 4096 == self.capacity
        short = self.tensor(ids[:128])
        with self.torch.inference_mode():
            status("capacity_allocate_touch")
            for tensor in self.native.caches.values():
                tensor.zero_()
            baseline = self.forward(short).clone()
            status("capacity_long_prefill")
            started = time.perf_counter()
            self.forward(self.tensor(ids))
            prefill = time.perf_counter() - started
            status("capacity_forced_decode")
            started = time.perf_counter()
            for i in range(32):
                self.forward(self.tensor([ids[i]]), past=len(ids) + i)
            decode = time.perf_counter() - started
            assert self.torch.equal(self.forward(short), baseline), (
                "Long-to-short fresh cache reset changed logits"
            )
            for i in range(4):
                self.forward(self.tensor([ids[i]]), past=128 + i)
            assert self.torch.equal(self.forward(short), baseline)
            # The same argmax/EOS predicate used by generation must stop on every native EOS.
            vocab = baseline.shape[-1]
            for eos in self.eos:
                control = self.torch.zeros(
                    (1, 1, vocab), device="cuda", dtype=self.torch.float16
                )
                control[..., eos] = 1
                assert (
                    int(control.argmax()) == eos and int(control.argmax()) in self.eos
                )
        return dict(
            state="passed",
            capacity=self.capacity,
            full_allocated_cache_touched=True,
            longest_case_id=longest["id"],
            prompt_tokens=len(ids),
            reserve=4096,
            forced_decode_inputs=32,
            prefill_seconds=prefill,
            decode_seconds=decode,
            short_stage_tokens=128,
            short_stage_decode_inputs=4,
            long_to_short_prefill_bitexact=True,
            eos_token_ids=sorted(self.eos),
            native_eos_predicate_qualified=True,
            identity_sha256=self.identity_sha,
        )

    def generate(self, prompt, limit, progress):
        ids = self.encoded(prompt)
        length = len(ids)
        assert length + limit <= self.capacity, (
            "Full sealed prompt plus fixed reserve exceeds capacity"
        )
        assert power()["ac"] == 1, "AC disconnected"
        encoded = self.tensor(ids)
        tokens = []
        started = time.perf_counter()
        logits = self.forward(encoded)
        prefill = time.perf_counter() - started
        first = None
        for step in range(limit):
            token = int(logits[0, -1].argmax())
            tokens.append(token)
            if first is None:
                first = time.perf_counter() - started
            if step % 32 == 0:
                assert power()["ac"] == 1, "AC disconnected"
                save(
                    progress,
                    dict(
                        state="generating",
                        completion_tokens=len(tokens),
                        elapsed_seconds=time.perf_counter() - started,
                        prompt_tokens=length,
                    ),
                )
            if token in self.eos or len(tokens) == limit:
                break
            logits = self.forward(self.tensor([token]), past=length + step)
        duration = time.perf_counter() - started
        assert self.seen == length + len(tokens) - 1
        threshold = self.paths["threshold"]
        processed = length + len(tokens) - 1
        active = self.variant != "Original"
        return dict(
            state="complete",
            identity_sha256=self.identity_sha,
            prompt_sha256=text_sha(prompt),
            input_token_ids_sha256=token_sha(ids),
            prompt_tokens=length,
            completion_tokens=len(tokens),
            tokens=tokens,
            text=self.tokenizer.decode(
                tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
            ),
            stopped_on_eos=tokens[-1] in self.eos,
            hit_token_cap=len(tokens) == limit and tokens[-1] not in self.eos,
            max_new_tokens=limit,
            context_budget_reduced=False,
            capacity=self.capacity,
            prefill_seconds=prefill,
            ttft_seconds=first,
            decode_seconds=duration - first,
            total_seconds=duration,
            cache_tokens_processed=processed,
            prefill_pruning_active=active and length > threshold,
            pruning_active=active and processed > threshold,
            prefill_pruned_queries=max(0, length - threshold) if active else 0,
            total_pruned_queries=max(0, processed - threshold) if active else 0,
            pruning_layers=self.identity["layers"],
            eos_token_ids=sorted(self.eos),
            cache_pointers_unchanged=True,
            finite=True,
            power=power(),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["llama", "olmo", "qwen"], required=True)
    parser.add_argument("--variant", choices=["Original", "Changed"], required=True)
    parser.add_argument("--phase", choices=["pilot", "test"], required=True)
    parser.add_argument("--attempt", type=Path, required=True)
    args = parser.parse_args()
    args.attempt.mkdir(parents=True, exist_ok=False)
    status_path = args.attempt / "status.json"

    def status(stage, **extra):
        save(
            status_path,
            dict(
                state="running",
                model=args.model,
                variant=args.variant,
                phase=args.phase,
                stage=stage,
                updated_unix=time.time(),
                **extra,
            ),
        )

    started = time.perf_counter()
    try:
        cfg, extract = validate_inputs()
        qualified = load(WORK / "input-qualification.json")
        assert qualified["state"] == "passed" and qualified["source_token_ids_match"]
        status("loading_model")
        engine = Engine(args.model, args.variant, cfg)
        save(
            args.attempt / "runtime.json",
            dict(
                identity_sha256=engine.identity_sha,
                load_seconds=engine.load_seconds,
                platform=platform.platform(),
                torch=engine.torch.__version__,
                hip=engine.torch.version.hip,
                gpu=str(engine.torch.cuda.get_device_properties(0)),
                power=power(),
                one_resident_variant=True,
            ),
        )
        with engine.torch.inference_mode():
            if args.phase == "pilot":
                qualification = engine.qualify(status)
                save(args.attempt / "capacity.json", qualification)
            else:
                for variant in ["Original", "Changed"]:
                    proof = load(
                        WORK / "qualification" / args.model / (variant + ".json")
                    )
                    assert proof["state"] == "passed"
            completed = []
            for item in items(args.model, args.phase):
                folder = (
                    WORK
                    / "results"
                    / args.model
                    / args.variant
                    / args.phase
                    / item["id"]
                )
                results = {}
                for stage, limit in [("reasoning", 4096), ("final", 128)]:
                    prompt = (
                        item["prompts"]["reasoning"]
                        if stage == "reasoning"
                        else final_prompt(
                            args.model,
                            engine.tokenizer,
                            item,
                            results["reasoning"]["text"],
                        )
                    )
                    status(stage, id=item["id"], completed_cases=len(completed))
                    if (folder / (stage + ".json")).exists():
                        result = load(folder / (stage + ".json"))
                        assert result[
                            "identity_sha256"
                        ] == engine.identity_sha and result[
                            "prompt_sha256"
                        ] == text_sha(prompt)
                    else:
                        result = engine.generate(
                            prompt, limit, args.attempt / "generation-progress.json"
                        )
                        result.update(
                            case_id=item["id"],
                            model=args.model,
                            variant=args.variant,
                            phase=args.phase,
                            stage=stage,
                        )
                        save(folder / (stage + ".json"), result)
                    assert (
                        result["max_new_tokens"] == limit
                        and result["state"] == "complete"
                    )
                    assert result["text"] == engine.tokenizer.decode(
                        result["tokens"],
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                    assert result["stopped_on_eos"] or result["hit_token_cap"]
                    if stage == "reasoning":
                        expected = next(
                            r
                            for r in qualified["rows"]
                            if r["model"] == args.model
                            and r["phase"] == args.phase
                            and r["id"] == item["id"]
                        )
                        assert (
                            result["prompt_sha256"] == expected["prompt_sha256"]
                            and result["input_token_ids_sha256"]
                            == expected["input_token_ids_sha256"]
                        )
                    results[stage] = result
                prediction = extract(results["final"]["text"].strip())
                row = dict(
                    state="complete",
                    id=item["id"],
                    model=args.model,
                    variant=args.variant,
                    phase=args.phase,
                    identity_sha256=engine.identity_sha,
                    shared_bin=item["bin"],
                    native_prompt_tokens=results["reasoning"]["prompt_tokens"],
                    prompt_sha256=results["reasoning"]["prompt_sha256"],
                    gold=item["answer"],
                    prediction=prediction,
                    correct=prediction == item["answer"],
                    stage_sha256={
                        stage: sha(folder / (stage + ".json")) for stage in results
                    },
                )
                save(folder / "case.json", row)
                completed.append(row)
                print(
                    args.model,
                    args.variant,
                    args.phase,
                    len(completed),
                    item["id"],
                    row["correct"],
                    results["reasoning"]["completion_tokens"],
                    results["final"]["completion_tokens"],
                    flush=True,
                )
            if args.phase == "pilot":
                shortest = min(
                    items(args.model, "pilot"),
                    key=lambda r: r["prompt_tokens"]["reasoning"],
                )
                for stage, limit in [("reasoning", 32), ("final", 8)]:
                    saved = load(
                        WORK
                        / "results"
                        / args.model
                        / args.variant
                        / "pilot"
                        / shortest["id"]
                        / (stage + ".json")
                    )
                    prompt = (
                        shortest["prompts"]["reasoning"]
                        if stage == "reasoning"
                        else final_prompt(
                            args.model,
                            engine.tokenizer,
                            shortest,
                            load(
                                WORK
                                / "results"
                                / args.model
                                / args.variant
                                / "pilot"
                                / shortest["id"]
                                / "reasoning.json"
                            )["text"],
                        )
                    )
                    replay = engine.generate(
                        prompt, limit, args.attempt / "generation-progress.json"
                    )
                    assert (
                        replay["tokens"] == saved["tokens"][: len(replay["tokens"])]
                    ), "Pilot prefix replay changed"
                save(
                    WORK / "qualification" / args.model / (args.variant + ".json"),
                    dict(
                        state="passed",
                        identity_sha256=engine.identity_sha,
                        pilot_cases=6,
                        pilot_case_sha256={
                            r["id"]: sha(
                                WORK
                                / "results"
                                / args.model
                                / args.variant
                                / "pilot"
                                / r["id"]
                                / "case.json"
                            )
                            for r in completed
                        },
                        capacity=qualification,
                        native_eos_and_strict_scorer=True,
                        short_final_stage_reset_and_pilot_prefix_replays=True,
                    ),
                )
            # Full post-run file hashes, including the frozen native backbone.
            assert (
                identities(args.model, args.variant, cfg, engine.paths)
                == engine.identity
            )
        save(
            status_path,
            dict(
                state="complete",
                model=args.model,
                variant=args.variant,
                phase=args.phase,
                cases=len(completed),
                identity_sha256=engine.identity_sha,
                elapsed_seconds=time.perf_counter() - started,
                integrity="passed",
            ),
        )
    except BaseException as error:
        prior = load(status_path) if status_path.exists() else {}
        save(
            status_path,
            dict(
                state="failed",
                model=args.model,
                variant=args.variant,
                phase=args.phase,
                stage=prior.get("stage"),
                error=repr(error),
                traceback=traceback.format_exc(),
                elapsed_seconds=time.perf_counter() - started,
            ),
        )
        raise


if __name__ == "__main__":
    main()
