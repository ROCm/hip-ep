#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Run Qwen4 native controls, correctness checks and the two-device timing matrix."""

import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile

from probe import adapters


def write_comparison(directory, completed):
    lines = [
        "# Qwen4-35B-A3B on the RX 9070 XT and Ryzen AI Max+ 395",
        "",
        "Values are medians across completed repetitions. Both requests arrive together. The coordinator dispatches B after A's prefill, including any handoff. B's first-token latency includes that queue time.",
        "",
        "| Prompt tokens | Output tokens per request | Placement | First token (s) | Generation (tok/s) | Handoff (ms) | Pair elapsed (s) | B first token (s) | A p95 gap (ms) | Pair speedup vs eGPU | Sequences matching APU | Short greedy check |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for length in sorted({key[0] for key in completed}):
        for mode in ("apu", "egpu", "hybrid"):
            single = completed.get((length, mode, False), [])
            pair = completed.get((length, mode, True), [])
            baseline = completed.get((length, "egpu", True), [])
            if not (single or pair):
                continue

            def cell(values):
                return f"{median(values):.3f}" if values else "—"

            def single_metric(key, scale=1):
                return cell([r["requests"][0][key] * scale for r in single])

            makespans = [r["makespan_s"] for r in pair]
            speedup = (
                f"{median(r['makespan_s'] for r in baseline) / median(makespans):.2f}×"
                if baseline and makespans
                else "—"
            )
            agreement = []
            for concurrent, samples in ((False, single), (True, pair)):
                controls = completed.get((length, "apu", concurrent), [])
                for sample, reference in zip(samples, controls):
                    for request, expected in zip(
                        sample["requests"], reference["requests"], strict=True
                    ):
                        agreement.append(
                            request["generated_token_ids"]
                            == expected["generated_token_ids"]
                        )
            columns = [
                str(length),
                str((single or pair)[0]["requests"][0]["output_tokens"]),
                mode,
                single_metric("ttft_s"),
                single_metric("output_tokens_per_second_after_first"),
                single_metric("handoff_s", 1000) if mode == "hybrid" else "—",
                cell(makespans),
                cell([r["requests"][1]["arrival_to_first_token_s"] for r in pair]),
                cell([r["requests"][0]["p95_inter_token_ms"] for r in pair]),
                speedup,
                f"{sum(agreement)}/{len(agreement)}" if agreement else "—",
                "reference"
                if mode == "apu"
                else (
                    "pass"
                    if all(
                        r.get("short_greedy_matches_apu", True) for r in single + pair
                    )
                    else "differs"
                ),
            ]
            lines.append("| " + " | ".join(columns) + " |")
    lines += [
        "",
        "Rows marked **differs** give diagnostic timings. The short greedy continuation or tool turn differed from the APU reference. The check file also records next-token agreement when the candidate is fed the same token history.",
        "",
        "Generation includes the first-to-second-token handoff gap. Pair speedup divides the eGPU-only makespan by the placement's makespan. These results apply to this 16 GB card and enclosure.",
        "",
    ]
    lines += [
        "## Streaming while the second prompt runs",
        "",
        "The longest gap is the maximum time between consecutive tokens in A, summarized by the median across repetitions. It captures a single long stall that the 95th percentile can miss. Overlap is measured from synchronous worker intervals.",
        "",
        "| Prompt tokens | Placement | A first-to-last token (s) | A longest token gap (s) | A arrival-to-completion (s) | A decode overlapping B prefill (s) |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for (length, mode, pair), runs in sorted(completed.items()):
        if not pair or not runs:
            continue
        first = [run["requests"][0] for run in runs]
        metrics = [
            median(r["elapsed_s"] - r["ttft_s"] for r in first),
            median(max(r["inter_token_ms"]) / 1000 for r in first),
            median(r["elapsed_s"] for r in first),
            median(run["decode_a_prefill_b_overlap_s"] for run in runs),
        ]
        lines.append(
            f"| {length} | {mode} | " + " | ".join(f"{v:.3f}" for v in metrics) + " |"
        )
    (directory / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def native_control(args, gpu, hardware_id, directory):
    # OGA's device filter takes the PCI device ID, while HIP visibility takes an ordinal.
    config = json.loads((args.model / "genai_config.json").read_text())
    for role in ("decoder", "engram", "embedding", "vision"):
        (provider,) = config["model"][role]["session_options"]["provider_options"]
        provider["AMDGPU"]["device_filtering_options"] = {
            "hardware_device_id": hardware_id
        }
    config["search"]["do_sample"] = False
    with tempfile.TemporaryDirectory(dir=args.model.parent, prefix="qwen4-oga-") as tmp:
        path = Path(tmp)
        for file in args.model.iterdir():
            if file.is_file() and file.name != "genai_config.json":
                os.link(file, path / file.name)
        (path / "genai_config.json").write_text(json.dumps(config, indent=2))
        log_path = directory / "native-control.log"
        with log_path.open("wb") as log:
            subprocess.run(
                [
                    str(args.bin / "model_mm.exe"),
                    "-m",
                    str(path),
                    "--user_prompt",
                    "How does a thermometer measure temperature?",
                    "--non_interactive",
                    "-l",
                    "64",
                    "-s",
                    "false",
                    "-v",
                ],
                env=dict(
                    os.environ,
                    HIP_VISIBLE_DEVICES=str(gpu["ordinal"]),
                    AMDGPU_EP_PATH=str(args.bin / "amdgpu-ep.dll"),
                ),
                cwd=directory,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        if not re.search(
            rb"New tokens:\s*[1-9]\d*", log_path.read_bytes().replace(b"\x00", b"")
        ):
            raise ValueError(
                f"Native GenAI did not report generated tokens. See {log_path}"
            )


def run_bench(args, out, mode, length, generate, repeat, options):
    out.mkdir(exist_ok=True)
    with (out / "console.log").open("wb") as log:
        return subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("bench.py")),
                "--bin",
                str(args.bin),
                "--model",
                str(args.model),
                "--output",
                str(out),
                "--mode",
                mode,
                "--prompt-length",
                str(length),
                "--generate",
                str(generate),
                "--repeat",
                str(repeat),
                *options,
            ],
            cwd=out,
            stdout=log,
            stderr=subprocess.STDOUT,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bin", "model", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--repeat", default=3, type=int)
    p.add_argument("--generate", default=256, type=int)
    args = p.parse_args()
    args.bin, args.model, args.output = (
        x.resolve() for x in (args.bin, args.model, args.output)
    )
    args.output.mkdir(exist_ok=True, parents=True)
    if args.output.is_relative_to(args.model):
        p.error("Use an output directory outside the checkpoint")
    for name in ("text", "engram", "embedding", "vision"):
        if not (args.model / (name + ".onnx.data")).is_file():
            p.error(f"Missing external data for {name}")
    os.environ["PATH"] = str(args.bin) + os.pathsep + os.environ["PATH"]
    os.environ["THEROCK_DIST"] = str(args.bin.parent)
    os.environ["HIP_CUSTOM_KERNELS_DIR"] = str(args.bin.parent / "lib")
    with os.add_dll_directory(str(args.bin)):
        gpus = adapters(args.bin)
        import onnxruntime as ort

        ort.register_execution_provider_library(
            "AMDGPUExecutionProvider", str(args.bin / "amdgpu-ep.dll")
        )
        ids = {
            d.device.metadata["Description"]: d.device.device_id
            for d in ort.get_ep_devices()
            if d.ep_name == "AMDGPUExecutionProvider"
        }
    errors = {}
    completed = {}
    usable = set()
    for mode, match in (("apu", "8060S"), ("egpu", "9070 XT")):
        (gpu,) = [g for g in gpus if match in g["name"]]
        out = args.output / mode
        out.mkdir(exist_ok=True)
        with (out / "projection.log").open("wb") as log:
            projection = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("check_projection.py")),
                    "--bin",
                    str(args.bin),
                    "--model",
                    str(args.model),
                    "--adapter",
                    match,
                    "--output",
                    str(out / "projection.json"),
                ],
                cwd=out,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if projection.returncode:
            errors[f"projection-{mode}"] = projection.returncode
            continue
        usable.add(mode)
        try:
            native_control(args, gpu, ids[gpu["name"]], out)
        except subprocess.CalledProcessError as error:
            errors[f"native-{mode}"] = error.returncode
        except ValueError as error:
            errors[f"native-{mode}"] = str(error)
    # Exercise full-model generation and two-request dispatch on all placements
    # before committing to the long-context sweep.
    for length in (128, 8192, 32768):
        generate = min(args.generate, 8) if length == 128 else args.generate
        repeat = 1 if length == 128 else args.repeat
        reference = args.output / f"apu-{length}-single" / "boundary.npy"
        reference_ready = False
        for concurrent in (False, True):
            for mode in ("apu", "egpu", "hybrid"):
                name = f"{mode}-{length}-{'overlap' if concurrent else 'single'}"
                out = args.output / name
                out.mkdir(exist_ok=True)
                required = {"apu", "egpu"} if mode == "hybrid" else {mode}
                if not required.issubset(usable):
                    errors[name] = "adapter failed the model projection check"
                    continue
                options = ["--overlap"] if concurrent else []
                if mode != "apu":
                    if not reference_ready:
                        errors[name] = "missing APU correctness reference"
                        continue
                    options += ["--reference", str(reference)]
                proc = run_bench(args, out, mode, length, generate, repeat, options)
                if proc.returncode:
                    errors[name] = proc.returncode
                else:
                    completed[(length, mode, concurrent)] = json.loads(
                        (out / "timings.json").read_text()
                    )["runs"]
                    if mode == "apu" and not concurrent:
                        reference_ready = True
                    write_comparison(args.output, completed)
                print(name, proc.returncode, flush=True)
                (args.output / "errors.json").write_text(json.dumps(errors, indent=2))
    for mode in ("egpu", "hybrid"):
        if (8192, mode, False) in completed:
            diagnostic = run_bench(
                args, args.output / f"trace-{mode}", mode, 8192, 2, 1, ["--trace"]
            )
            if diagnostic.returncode:
                errors[f"trace-{mode}"] = diagnostic.returncode
    (args.output / "errors.json").write_text(json.dumps(errors, indent=2))
    if errors:
        raise SystemExit(f"Incomplete runs: {errors}")


if __name__ == "__main__":
    main()
