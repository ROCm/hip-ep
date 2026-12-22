#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""The vulkan stage (GPU): the plan's FP32 points on llama.cpp's Vulkan
backend, the baseline the compare stage measures Loom against.

Run it like the time stage: with the GPU to itself, and never at the same
time as another stage. --adapter is libloom_ggml_vulkan.so
(test/unit/loom/ggml), built against the llama.cpp build to measure, whose
GGML libraries must be on the library path; --label names that build in the
records (for example integer-dot), so several builds can be timed into one
work directory.

Both sides run on one GPU: the stage asks the installed runner
(WORK/bin/test-loom-packed-device pci) for the PCI bus id of the GPU the time
stage uses, and the adapter runs on the Vulkan device with that id or fails.

For each (encoding, shape) of the plan with FP32 storage, strictly in
sequence, and for each of its M: vulkan_case.py, in its own process, builds
one GGML MUL_MAT per weight copy from the inputs stage's weights and
activations (the same bytes the time stage launches Loom on), rotates the
copies through at least COLD_BYTES of weights, warms up as the time stage does
(at least WARMUPS computes lasting at least WARMUP_SECONDS) and times
--samples computes with GGML's Vulkan performance logger, which reports each
compute's GPU time from device timestamps. Each point runs twice in separate
processes; its time is the faster run's median, and the other run's median
is kept.

A point GGML's Vulkan backend has no kernel for (both runs say so) is
recorded as unsupported, and the compare stage lists it. Any other failure (no
Vulkan device at that PCI bus id, a crash, missing or extra GPU times, a
non-finite output, or one run unsupported and the other not) stops the stage
with exit status 3 before the shape's records are written: the failure goes to
vulkan-<label>-stops.jsonl and the run's output to vulkan-<label>-logs/, and a
rerun times the shape again.

Writes a shape's records to WORK/runs/<encoding>/vulkan-<label>.jsonl once
every M of it is timed, marks the shape finished in vulkan-<label>-units.jsonl
(skipped on restart) and appends each run to isolation.jsonl."""

import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

from config import MEASUREMENT_PROTOCOL, SOURCE

CASE = Path(__file__).resolve().parent / "vulkan_case.py"
RUNS = 2
UNSUPPORTED = 4  # vulkan_case.py's exit status for an unsupported MUL_MAT
TOTAL_TIME = re.compile(r"^Total time: ([0-9.]+) us\.$", re.M)


def sampled_times(output, samples):
    """The GPU time (us) of each compute between the BEGIN and END lines of a
    vulkan_case.py run, or None unless there are exactly |samples|."""
    match = re.search(r"^BEGIN$(.*?)^END$", output, re.S | re.M)
    if not match:
        return None
    times = [float(x) for x in TOTAL_TIME.findall(match.group(1))]
    return times if len(times) == samples else None


def case_report(output):
    """The JSON line a vulkan_case.py run prints last, or {}."""
    for line in reversed(output.splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    return {}


def run_case(adapter, pci, inputs, ggml_type, n, k, m, samples):
    """One vulkan_case.py process: ("time", fields), ("unsupported", message)
    or ("failure", message), and its output."""
    environment = dict(
        os.environ, GGML_VK_PERF_LOGGER="1", GGML_VK_PERF_LOGGER_FREQUENCY="1"
    )
    result = subprocess.run(
        [sys.executable, "-B", str(CASE), str(adapter), pci, str(inputs)]
        + [str(x) for x in (ggml_type, n, k, m, samples)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=environment,
    )
    output = result.stdout
    report = case_report(output)
    if result.returncode == UNSUPPORTED and "unsupported" in report:
        return ("unsupported", report["unsupported"]), output
    if result.returncode:
        lines = output.strip().splitlines()
        return (
            "failure",
            f"exit {result.returncode}: {lines[-1] if lines else ''}",
        ), output
    times = sampled_times(output, samples)
    if times is None:
        return (
            "failure",
            f"not {samples} GPU times from the performance logger",
        ), output
    if not report.get("finite"):
        return ("failure", "non-finite Vulkan output"), output
    if report.get("pci_bus_id", "").lower() != pci:
        return ("failure", f"ran on PCI {report.get('pci_bus_id')}, not {pci}"), output
    fields = {"median_us": statistics.median(times), "samples_us": times, **report}
    return ("time", fields), output


def time_point(adapter, pci, inputs, ggml_type, n, k, m, samples):
    """RUNS runs of one point: (fields, None) for a time or an unsupported
    point, or (None, (message, outputs)) for a failure."""
    outcomes, outputs = [], []
    for _ in range(RUNS):
        outcome, output = run_case(adapter, pci, inputs, ggml_type, n, k, m, samples)
        outcomes.append(outcome)
        outputs.append(output)
    kinds = {kind for kind, _ in outcomes}
    if kinds == {"unsupported"}:
        return {"unsupported": outcomes[0][1]}, None
    if kinds != {"time"}:
        failures = [value for kind, value in outcomes if kind == "failure"]
        message = failures[0] if failures else "unsupported in one run only"
        return None, (message, outputs)
    runs = [fields for _, fields in outcomes]
    best = min(runs, key=lambda r: r["median_us"])
    others = [r["median_us"] for r in runs if r is not best]
    return {**best, "runs": len(runs), "other_run_median_us": others}, None


def ggml_types():
    """{encoding: GGUF type id} from the format registry
    (lib/Loom/Formats/Formats.def), so the stage needs neither gguf-py nor
    GGML's reference library."""
    text = (SOURCE / "lib" / "Loom" / "Formats" / "Formats.def").read_text()
    return {
        name: int(number)
        for name, number in re.findall(
            r'^HIP_LOOM_PACKED_DECODER\("(\w+)", (\d+),', text, re.M
        )
    }


def runner_pci(settings):
    """The PCI bus id of the GPU the time stage uses, from the installed
    runner."""
    runner = settings.work / "bin" / "test-loom-packed-device"
    result = subprocess.run([str(runner), "pci"], capture_output=True, text=True)
    pci = result.stdout.strip().lower()
    if result.returncode or not pci:
        raise SystemExit(
            f"{runner} pci failed (exit {result.returncode}): "
            f"{result.stderr.strip() or 'no PCI bus id'}; run the build stage first"
        )
    return pci


def _log(out, **fields):
    with (out / "isolation.jsonl").open("a") as stream:
        stream.write(json.dumps(fields) + "\n")


def _finished(path):
    if not path.exists():
        return set()
    return {
        tuple(json.loads(x)["unit"]) for x in path.read_text().splitlines() if x.strip()
    }


def time_shape(
    settings, plan, adapter, pci, label, encoding, ggml_type, shape, samples
):
    """Every M of one shape: its records, or exits with status 3 after
    writing the stop and the failed runs' output."""
    n, k, ms = shape
    out = settings.work / "runs" / encoding
    inputs = settings.work / "inputs" / encoding / f"{n}x{k}"
    rows = []
    for m in ms:
        start = time.time()
        fields, failure = time_point(adapter, pci, inputs, ggml_type, n, k, m, samples)
        _log(
            out,
            phase=f"vulkan-{label}",
            format=encoding,
            shape=f"{n}x{k}",
            m=m,
            start=start,
            end=time.time(),
            failed=failure is not None,
        )
        if failure:
            message, outputs = failure
            logs = out / f"vulkan-{label}-logs"
            logs.mkdir(exist_ok=True)
            for i, text in enumerate(outputs):
                (logs / f"{n}x{k}-{m}-{i}.log").write_text(text[-8000:])
            stop = {"format": encoding, "n": n, "k": k, "m": m, "label": label}
            stop["error"] = message
            with (out / f"vulkan-{label}-stops.jsonl").open("a") as stream:
                stream.write(json.dumps(stop) + "\n")
            print(json.dumps({"stop": stop}), flush=True)
            raise SystemExit(3)
        rows.append(
            {
                "target": plan["target"],
                "format": encoding,
                "storage": "f32",
                "n": n,
                "k": k,
                "m": m,
                "arm": "vulkan",
                "label": label,
                "ggml_type": ggml_type,
                "samples": samples,
                "timing": "ggml-vulkan-perf-logger",
                "protocol": MEASUREMENT_PROTOCOL,
                **fields,
            }
        )
    return rows


def run(settings, adapter, label, samples, encodings=None, shapes=None):
    adapter = Path(adapter).resolve()
    if not adapter.exists():
        raise SystemExit(f"no Vulkan adapter library: {adapter}")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", label):
        raise SystemExit(f"--label must be a file-name-safe word: {label!r}")
    plan = settings.plan()
    pci = runner_pci(settings)
    types = ggml_types()
    selected = [(s["n"], s["k"], s["m"]) for s in plan["shapes"]]
    if shapes:
        keep = {tuple(map(int, x.split("x"))) for x in shapes}
        selected = [s for s in selected if s[:2] in keep]
    for encoding in sorted(plan["runs"]):
        if encodings and encoding not in encodings:
            continue
        if (0, "f32") not in [tuple(r) for r in plan["runs"][encoding]]:
            continue
        ggml_type = types[encoding]
        out = settings.work / "runs" / encoding
        out.mkdir(parents=True, exist_ok=True)
        units = out / f"vulkan-{label}-units.jsonl"
        done = _finished(units)
        for shape in selected:
            n, k, ms = shape
            if (n, k) in done:
                continue
            rows = time_shape(
                settings, plan, adapter, pci, label, encoding, ggml_type, shape, samples
            )
            with (out / f"vulkan-{label}.jsonl").open("a") as stream:
                stream.writelines(json.dumps(row) + "\n" for row in rows)
            with units.open("a") as stream:
                stream.write(json.dumps({"unit": [n, k], "pci_bus_id": pci}) + "\n")
            print(f"vulkan {label} {encoding} {n}x{k} Ms={len(ms)}", flush=True)
