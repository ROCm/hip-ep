#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Run single-Radeon controls and a host-staged Qwen4 prefill/decode handoff."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import ctypes
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import sys
import threading
import time
import traceback

from probe import adapters


def serve(conn, gpu, bin_dir, model, capacity, output, trace):
    os.environ["HIP_VISIBLE_DEVICES"] = str(gpu["ordinal"])
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ["PATH"]
    os.environ["AMDGPU_EP_PATH"] = str(bin_dir / "amdgpu-ep.dll")
    mappings = {}
    device = None
    monitor = None
    timeline = None
    stop = threading.Event()
    high_water = None

    def sample_memory():
        nonlocal high_water
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        while not stop.is_set():
            rc = device.hip.hipMemGetInfo(ctypes.byref(free), ctypes.byref(total))
            if rc == 0 and 0 < free.value <= total.value:
                high_water = max(high_water or 0, total.value - free.value)
            stop.wait(0.05)

    try:
        with os.add_dll_directory(str(bin_dir)):
            visible = adapters(bin_dir)
            if len(visible) != 1 or visible[0]["pci"] != gpu["pci"]:
                raise RuntimeError(f"Requested {gpu}, HIP sees {visible}")
            import numpy as np
            from decoder import Decoder, Device, Embeddings

            trace_dir = output / f"worker-{os.getpid()}"
            trace_dir.mkdir(exist_ok=True)
            timeline = (trace_dir / "timeline.jsonl").open("w", buffering=1)
            if trace:
                os.environ["HIPDNN_EP_TRACE_EXPERT_TRANSFERS"] = "1"
                # Native stderr is process-local. Keep expert-copy records beside the worker timeline.
                with (trace_dir / "native.log").open("ab") as log:
                    os.dup2(log.fileno(), 2)
            device = Device(bin_dir, gpu["name"], trace_dir if trace else None)
            monitor = threading.Thread(target=sample_memory, daemon=True)
            monitor.start()
            engine = Decoder(device, model, capacity)
            emb = Embeddings(device, model)
            contexts = {}
            conn.send(
                (
                    True,
                    {
                        "adapter": visible[0],
                        "decoder_tensors": len(engine.bindings),
                        "engram_history_tensors": 1,
                    },
                )
            )
            while True:
                op, request, args = conn.recv()
                if op == "shutdown":
                    break
                if op == "release":
                    contexts.pop(request, None)
                    memory = mappings.pop(request, None)
                    if memory:
                        memory.close()
                        memory.unlink()
                    engine.state = {}
                    emb.tokens = None
                    conn.send((True, None))
                    continue
                if request in contexts:
                    engine.length, engine.state, emb.tokens = contexts[request]
                elif op == "import":
                    engine.length, engine.state = 0, {}
                else:
                    engine.reset()
                    emb.reset()
                start = time.perf_counter()
                value = None
                if op == "export":
                    if request in mappings:
                        raise ValueError("Request already exported")
                    mappings[request], value = engine.snapshot(emb.tokens)
                elif op == "import":
                    emb.tokens = engine.restore(args)
                elif op == "step":
                    tokens, want_logits = args
                    ids = np.asarray([tokens], dtype=np.int64)
                    if trace:
                        print(
                            f"[Qwen4 step] pci={gpu['pci']} request={request} past={engine.length} tokens={len(tokens)}",
                            file=sys.stderr,
                            flush=True,
                        )
                    logits = engine.step(ids, *emb.run(ids))
                    value = logits if want_logits else int(np.argmax(logits))
                else:
                    raise ValueError(op)
                contexts[request] = (
                    engine.length,
                    engine.state,
                    emb.tokens,
                )
                end = time.perf_counter()
                timeline.write(
                    json.dumps(
                        dict(
                            request=request,
                            operation=op,
                            tokens=len(args[0]) if op == "step" else None,
                            pci=gpu["pci"],
                            start_s=start,
                            end_s=end,
                            sampled_device_high_water_bytes=high_water,
                        )
                    )
                    + "\n"
                )
                conn.send((True, (value, end - start, (start, end))))
    except EOFError:
        pass
    except BaseException:
        conn.send((False, traceback.format_exc()))
    finally:
        stop.set()
        if monitor:
            monitor.join()
        if device:
            device.close()
        if timeline:
            timeline.close()
        for memory in mappings.values():
            memory.close()
            memory.unlink()
        conn.close()


class Worker:
    def __init__(self, gpu, args):
        self.lock = threading.Lock()
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.process = ctx.Process(
            target=serve,
            args=(
                child,
                gpu,
                args.bin,
                args.model,
                args.capacity,
                args.output,
                args.trace,
            ),
        )
        self.process.start()
        child.close()
        try:
            self.info = self.receive()
        except BaseException:
            self.close()
            raise

    def receive(self):
        try:
            ok, result = self.conn.recv()
        except EOFError as exc:
            self.process.join()
            raise RuntimeError(
                f"HIP worker exited with status {self.process.exitcode}"
            ) from exc
        if not ok:
            raise RuntimeError(result)
        return result

    def call(self, op, request, args=None):
        with self.lock:
            self.conn.send((op, request, args))
            return self.receive()

    def close(self):
        if self.process.is_alive():
            try:
                self.conn.send(("shutdown", None, None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        self.conn.close()
        self.process.join(20)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()


def run_request(
    request,
    prefill,
    decode,
    prompt,
    count,
    ready=None,
    verify=False,
    followup=None,
    chunk_size=8192,
    teacher_tokens=None,
):
    import numpy as np

    start = time.perf_counter()
    hybrid = prefill is not decode
    prefill_seconds = 0.0
    prefill_intervals = []
    for offset in range(0, len(prompt), chunk_size):
        chunk = prompt[offset : offset + chunk_size]
        raw, duration, interval = prefill.call("step", request, (chunk, verify))
        prefill_seconds += duration
        prefill_intervals.append(interval)
    first = int(np.argmax(raw)) if verify else raw
    times = [time.perf_counter()]
    tokens = [first]
    moved = 0
    transfer = 0
    if hybrid:
        t = time.perf_counter()
        snapshot, _, _ = prefill.call("export", request)
        moved = snapshot[2]
        decode.call("import", request, snapshot)
        prefill.call("release", request)
        transfer = time.perf_counter() - t
        del snapshot
    if ready:
        ready.set()
    boundary = None
    decode_intervals = []
    reference_deficits = []
    for i in range(1, count):
        want_logits = (verify and i == 1) or teacher_tokens is not None
        previous = teacher_tokens[i - 1] if teacher_tokens is not None else tokens[-1]
        result, _, interval = decode.call("step", request, ([previous], want_logits))
        decode_intervals.append(interval)
        if want_logits:
            if verify and i == 1:
                boundary = result
            predicted = int(np.argmax(result))
            if teacher_tokens is not None:
                reference_deficits.append(
                    float(result[predicted]) - float(result[teacher_tokens[i]])
                )
            result = predicted
        tokens.append(result)
        times.append(time.perf_counter())
    stats = dict(
        request=request,
        prompt_tokens=len(prompt),
        output_tokens=len(tokens),
        generated_token_ids=tokens,
        first_token=tokens[0],
        ttft_s=times[0] - start,
        elapsed_s=times[-1] - start,
        worker_prefill_s=prefill_seconds,
        handoff_s=transfer,
        state_bytes=moved,
        start_s=start,
        last_token_s=times[-1],
        prefill_intervals=prefill_intervals,
        decode_intervals=decode_intervals,
        inter_token_ms=[1000 * (b - a) for a, b in zip(times, times[1:])],
    )
    if teacher_tokens is not None:
        stats["matched_history"] = dict(
            positions=count,
            same_top_token=sum(
                a == b for a, b in zip(tokens, teacher_tokens, strict=True)
            ),
            max_reference_logit_deficit_after_prefill=max(reference_deficits),
        )
    if followup:
        tool_start = time.perf_counter()
        # A fixed tool invocation makes each device consume the same second turn.
        turn, result = followup()
        stats["tool"] = {
            "name": "convert_temperature",
            "result": result,
            "host_seconds": time.perf_counter() - tool_start,
        }
        next_id, _, _ = decode.call("step", request, ([tokens[-1], *turn], False))
        stats["followup_first_token"] = next_id
    decode.call("release", request)
    return stats, boundary


def main():
    from tokenizers import Tokenizer
    import numpy as np

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--mode", choices=["apu", "egpu", "hybrid"], required=True)
    p.add_argument("--prompt-length", type=int, default=8192)
    p.add_argument("--generate", type=int, default=256)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--overlap", action="store_true")
    p.add_argument(
        "--require-identical",
        action="store_true",
        help="stop before timing if the short greedy sequence or resumed tool turn differs",
    )
    p.add_argument(
        "--trace", action="store_true", help="also collect ORT node-level profiling"
    )
    p.add_argument(
        "--reference", type=Path, help="Boundary logits from the short APU control."
    )
    args = p.parse_args()
    if min(args.prompt_length, args.repeat) < 1 or args.generate < 2:
        p.error(
            "positive prompt length and repetitions and at least two output tokens are required"
        )
    args.model, args.bin, args.output = (
        args.model.resolve(),
        args.bin.resolve(),
        args.output.resolve(),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((args.model / "genai_config.json").read_text())["model"]
    for role in ("decoder", "engram", "embedding"):
        header = args.model / cfg[role]["filename"]
        if not header.is_file() or not Path(str(header) + ".data").is_file():
            raise FileNotFoundError(f"Missing model artifacts for {role}: {header}")
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    prompts = [
        encode(s)
        for s in (
            "Explain how tides vary over a lunar cycle. ",
            "Describe how a thermometer measures temperature. ",
        )
    ]
    prompts = [
        (ids * (args.prompt_length // len(ids) + 1))[: args.prompt_length]
        for ids in prompts
    ]

    def followup():
        result = {"fahrenheit": 20 * 9 / 5 + 32}
        turn = (
            "<|im_end|>\n<|im_start|>tool\n"
            + json.dumps(result)
            + "\n<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
        return encode(turn), result

    check_prompt = encode(
        "<|im_start|>user\nConvert 20 degrees Celsius to Fahrenheit. Use the temperature tool."
        "<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
    args.capacity = max(
        256,
        args.prompt_length + args.generate,
        len(check_prompt) + args.generate + len(followup()[0]) + 1,
    )
    os.environ["PATH"] = str(args.bin) + os.pathsep + os.environ["PATH"]
    with os.add_dll_directory(str(args.bin)):
        hardware = adapters(args.bin)

    def launch(name, stack):
        matched = [g for g in hardware if name in g["name"]]
        if len(matched) != 1:
            raise RuntimeError(f"Expected one {name} in {hardware}")
        worker = Worker(matched[0], args)
        stack.callback(worker.close)
        return worker

    with ExitStack() as stack:
        decode = launch("9070 XT" if args.mode == "egpu" else "8060S", stack)
        prefill = launch("9070 XT", stack) if args.mode == "hybrid" else decode
        timings, logits = run_request(
            "check",
            prefill,
            decode,
            check_prompt,
            args.generate,
            verify=True,
            followup=followup,
        )
        assert logits is not None
        np.save(args.output / "boundary.npy", logits)
        check_path = args.output / "check.json"
        check_path.write_text(json.dumps(timings, indent=2))
        if args.reference:
            ref = np.load(args.reference, allow_pickle=False)
            ref_info = json.loads((args.reference.parent / "check.json").read_text())
            # Report logit drift across GPU architectures as well as the greedy comparison.
            timings["boundary_max_abs_error"] = float(
                np.max(np.abs(ref.astype(float) - logits.astype(float)))
            )
            ref_tokens = ref_info["generated_token_ids"]
            if len(ref_tokens) != args.generate:
                raise ValueError("Reference and candidate generation lengths differ")
            timings["first_different_token_index"] = next(
                (
                    i
                    for i, (a, b) in enumerate(
                        zip(ref_tokens, timings["generated_token_ids"], strict=True)
                    )
                    if a != b
                ),
                None,
            )
            timings["followup_matches_reference"] = (
                ref_info["followup_first_token"] == timings["followup_first_token"]
            )
            timings["short_greedy_matches_apu"] = (
                timings["first_different_token_index"] is None
                and timings["followup_matches_reference"]
            )
            check_path.write_text(json.dumps(timings, indent=2))
            if not timings["short_greedy_matches_apu"]:
                if args.require_identical:
                    raise ValueError(
                        f"Greedy continuation differs from reference. See {check_path}"
                    )
                forced = ref_tokens[:32]
                control, _ = run_request(
                    "matched-history",
                    prefill,
                    decode,
                    check_prompt,
                    len(forced),
                    teacher_tokens=forced,
                )
                timings["matched_history"] = control["matched_history"]
                check_path.write_text(json.dumps(timings, indent=2))
                print(
                    f"Greedy outputs differ. Diagnostic timings will include the check in {check_path}.",
                    flush=True,
                )
        results = []
        for run in range(args.repeat):
            if args.overlap:
                ready = threading.Event()
                with ThreadPoolExecutor(2) as pool:
                    first = pool.submit(
                        run_request,
                        "A",
                        prefill,
                        decode,
                        prompts[0],
                        args.generate,
                        ready,
                    )
                    while not ready.wait(0.1):
                        if first.done():
                            first.result()
                    second = pool.submit(
                        run_request, "B", prefill, decode, prompts[1], args.generate
                    )
                    pair = [first.result()[0], second.result()[0]]
            else:
                pair = [run_request("A", prefill, decode, prompts[0], args.generate)[0]]
            makespan = max(row["last_token_s"] for row in pair) - min(
                row["start_s"] for row in pair
            )
            overlap = 0.0
            if args.overlap:
                # Both requests arrive together; B's dispatch is deliberately delayed.
                pair[1]["queue_s"] = pair[1]["start_s"] - pair[0]["start_s"]
                pair[1]["arrival_to_first_token_s"] = (
                    pair[1]["queue_s"] + pair[1]["ttft_s"]
                )
                overlap = sum(
                    max(0.0, min(b, d) - max(a, c))
                    for a, b in pair[0]["decode_intervals"]
                    for c, d in pair[1]["prefill_intervals"]
                )
            results.append(
                dict(
                    requests=pair,
                    short_greedy_matches_apu=timings.get(
                        "short_greedy_matches_apu", True
                    ),
                    makespan_s=makespan,
                    decode_a_prefill_b_overlap_s=overlap,
                    aggregate_output_tokens_per_second=sum(
                        row["output_tokens"] for row in pair
                    )
                    / makespan,
                )
            )
            for row in pair:
                row["median_inter_token_ms"] = statistics.median(row["inter_token_ms"])
                row["p95_inter_token_ms"] = float(
                    np.percentile(row["inter_token_ms"], 95)
                )
                row["worker_prefill_tokens_per_second"] = (
                    row["prompt_tokens"] / row["worker_prefill_s"]
                )
                row["output_tokens_per_second_after_first"] = (
                    1000 * len(row["inter_token_ms"]) / sum(row["inter_token_ms"])
                )
            report = dict(
                mode=args.mode,
                capacity=args.capacity,
                prefill=prefill.info,
                decode=decode.info,
                runs=results,
            )
            (args.output / "timings.json").write_text(json.dumps(report, indent=2))
            print(
                f"Run {run + 1}: "
                + ", ".join(f"{r['request']} {r['elapsed_s']:.3f} s" for r in pair),
                flush=True,
            )


if __name__ == "__main__":
    main()
