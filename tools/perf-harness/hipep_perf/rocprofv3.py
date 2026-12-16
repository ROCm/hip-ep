#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Collect Linux HIP activity and read rocprofv3's native JSON reports."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
from collections import defaultdict
from contextlib import suppress
from pathlib import Path

import numpy as np

from . import ring, trace
from .env import HarnessEnv

TRACER = "rocprofv3"
_COPY_KIND = {
    "MEMORY_COPY_DEVICE_TO_HOST": 0x11F3,
    "MEMORY_COPY_HOST_TO_DEVICE": 0x11F4,
    "MEMORY_COPY_DEVICE_TO_DEVICE": 0x11F5,
}


def _executable() -> Path:
    override = os.environ.get("HIPEP_ROCPROFV3")
    sdk = os.environ.get("THEROCK_DIST")
    bundled = Path(sdk) / "bin" / TRACER if sdk else None
    candidate = override or (str(bundled) if bundled and bundled.is_file() else TRACER)
    found = shutil.which(candidate)
    if not found:
        raise SystemExit(
            f"Cannot run {candidate!r}. Set HIPEP_ROCPROFV3 to rocprofv3 from your ROCm runtime."
        )
    return Path(found).resolve()


def _sdk_library(exe: Path, name: str) -> Path | None:
    # Distro installations can put the binaries under /usr/bin and the
    # libraries under a multiarch directory.
    sdk = exe.parent.parent
    for lib in ("lib", "lib64", "lib/x86_64-linux-gnu", "lib/aarch64-linux-gnu"):
        path = sdk / lib / name
        if path.is_file():
            return path.resolve()
    return None


def _wait(process: subprocess.Popen) -> int:
    try:
        return process.wait()
    except BaseException:
        # The profiler and its target inherit a private process group.
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        raise


def run_command(env: HarnessEnv, cmd: list[str], out_dir: Path, api: bool) -> dict:
    import fcntl

    exe = _executable()
    roctx = os.environ.get("HIPDNN_EP_ROCTX_LIB") or str(
        _sdk_library(exe, "librocprofiler-sdk-roctx.so")
        or "librocprofiler-sdk-roctx.so"
    )
    child = env.run_env()
    child.update(HIPDNN_EP_ROCTX="1", HIPDNN_EP_ROCTX_LIB=roctx)
    out_dir = out_dir.resolve()
    env.out_root.mkdir(parents=True, exist_ok=True)
    with (env.out_root / "rocprofv3.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another rocprofv3 run holds {lock.name}") from None
        raw = out_dir / "raw"
        try:
            raw.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            raise SystemExit(
                f"{raw} already exists. Use a new --out or run trace report."
            ) from None
        argv = [
            str(exe),
            "--kernel-trace",
            "--memory-copy-trace",
            "--marker-trace",
            "--output-format",
            "json",
            "--output-directory",
            str(raw),
        ]
        if api:
            argv.append("--hip-runtime-trace")
        argv += ["--", *cmd]
        sdk_lib = _sdk_library(exe, "librocprofiler-sdk.so")
        meta = {
            "tracer": TRACER,
            "api": "hip-runtime" if api else "disabled",
            "profiler": str(exe),
            "sdk_library": str(sdk_lib) if sdk_lib else None,
            "sdk_version": (sdk_lib.name.partition(".so.")[2] or None)
            if sdk_lib
            else None,
            "roctx_library": roctx,
            "command": cmd,
            "profiler_command": argv,
            "cwd": os.getcwd(),
            "gpu_visibility": {
                k: child[k]
                for k in (
                    "ROCR_VISIBLE_DEVICES",
                    "HIP_VISIBLE_DEVICES",
                    "CUDA_VISIBLE_DEVICES",
                )
                if k in child
            },
        }
        start = time.monotonic()
        try:
            with (out_dir / "target.log").open("w", encoding="utf-8") as log:
                with subprocess.Popen(
                    argv,
                    env=child,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                ) as process:
                    meta["exit_code"] = _wait(process)
        except OSError as exc:
            meta.update(exit_code=1, launch_error=str(exc))
        finally:
            meta["seconds"] = round(time.monotonic() - start, 3)
            meta["attached"] = any(raw.rglob("*_results.json"))
            (out_dir / "metadata.json").write_text(
                json.dumps(meta, indent=2) + "\n", encoding="utf-8"
            )
    return meta


def _operation(document: dict, record: dict) -> str:
    kind = document["strings"]["buffer_records"][record["kind"]]
    return kind["operations"][record["operation"]]


def _internal(record: dict) -> int:
    return record["correlation_id"]["internal"]


def _handle(record: dict, name: str) -> int:
    return record.get(name, {}).get("handle", 0)


def _add_ranges(result: trace.Trace, document: dict, thread) -> None:
    records = document["buffer_records"].get("marker_api", [])
    names = {
        row["key"]: row["value"] for row in document["strings"].get("marker_api", [])
    }
    stacks: dict[int, list[int]] = defaultdict(list)
    # SDK writes completed ranges as intervals, in order of completion.
    for row in sorted(
        records, key=lambda row: (row["start_timestamp"], -row["end_timestamp"])
    ):
        op = _operation(document, row)
        tid = thread(row["thread_id"])
        start, end = row["start_timestamp"], row["end_timestamp"]
        label = names.get(_internal(row))
        if op == "roctxMarkA":
            if label is not None:
                result.marks.append((start, tid, label))
        elif op in ("roctxThreadRangeA", "roctxRangePushA") and label is not None:
            if end < start:
                raise ValueError(f"ROCTx range {label!r} ends before it starts")
            stack = stacks[tid]
            while stack and result.ranges[stack[-1]].end <= start:
                stack.pop()
            if stack and end > result.ranges[stack[-1]].end:
                raise ValueError(f"Overlapping ROCTx thread ranges near {label!r}")
            parent = stack[-1] if stack else -1
            stack.append(len(result.ranges))
            result.ranges.append(
                trace.Range(tid, start, end, label, len(stack) - 1, parent)
            )
        elif op == "roctxProcessRangeA":
            # Process ranges can start/end on different threads and are not
            # part of a thread's push/pop stack.
            result.meta["process_ranges"] += 1
        if label is None and op in (
            "roctxMarkA",
            "roctxThreadRangeA",
            "roctxRangePushA",
        ):
            result.meta["unnamed_markers"] += 1


def _read_process(result: trace.Trace, document: dict, corr_base: int, seq_base: int):
    records = document["buffer_records"]
    pid = document["metadata"]["pid"]
    threads: dict[int, int] = {}
    devices: dict[int, int] = {}
    queues: dict[int, int] = {}
    api_names: dict[str, int] = {}
    kernel_ids: dict[int, int] = {}
    kernel_names = {
        row["kernel_id"]: row.get("formatted_kernel_name") or row["kernel_name"]
        for row in document["kernel_symbols"]
    }
    first_device = len(result.meta["devices"])
    for agent in document["agents"]:
        if agent["type"] == 2:
            device = first_device + len(devices) + 1
            devices[agent["id"]["handle"]] = device
            result.meta["devices"][device] = {"pid": pid, **agent}

    def thread(tid: int) -> int:
        if not tid:
            return 0
        if tid not in threads:
            key = len(result.meta["threads"]) + 1
            result.meta["threads"][key] = {"pid": pid, "tid": tid}
            threads[tid] = key
        return threads[tid]

    max_corr = corr_base

    def correlation(row: dict) -> int:
        nonlocal max_corr
        internal = _internal(row)
        if not internal:
            return 0
        scoped = corr_base + internal
        max_corr = max(max_corr, scoped)
        return scoped

    def api_rows():
        for row in records.get("hip_api", []):
            name = _operation(document, row)
            if name not in api_names:
                key = len(result.names) + 1
                api_names[name] = key
                result.names[ring.API_NAME_BASE | key] = name
            yield (
                correlation(row),
                row["start_timestamp"],
                row["end_timestamp"],
                api_names[name],
                thread(row["thread_id"]),
            )

    def activities():
        for seq, row in enumerate(records.get("kernel_dispatch", []), seq_base):
            info = row["dispatch_info"]
            queue = _handle(info, "queue_id")
            if queue not in queues:
                key = len(result.meta["queues"]) + 1
                result.meta["queues"][key] = {"pid": pid, "queue_id": queue}
                queues[queue] = key
            kernel_id = info["kernel_id"]
            if kernel_id not in kernel_ids:
                nid = len(result.names) + 1
                kernel_ids[kernel_id] = nid
                result.names[nid] = kernel_names.get(kernel_id, f"kernel#{kernel_id}")
            result.activity[seq] = trace.NativeActivity(
                pid,
                _internal(row),
                info["dispatch_id"],
                info.get("grid_size"),
                info.get("workgroup_size"),
            )
            yield (
                correlation(row),
                row["start_timestamp"],
                row["end_timestamp"],
                queues[queue],
                0x11F0,
                trace.OP_DISPATCH,
                devices.get(_handle(info, "agent_id"), 0),
                kernel_ids[kernel_id],
                thread(row.get("thread_id", 0)),
                seq,
            )
        seq_base_copy = seq_base + len(records.get("kernel_dispatch", []))
        for seq, row in enumerate(records.get("memory_copy", []), seq_base_copy):
            device = devices.get(_handle(row, "dst_agent_id")) or devices.get(
                _handle(row, "src_agent_id"), 0
            )
            direction = _operation(document, row)
            result.activity[seq] = trace.NativeActivity(
                pid, _internal(row), None, None, None, direction, row.get("bytes")
            )
            if "bytes" not in row:
                result.meta["missing_copy_sizes"] += 1
            yield (
                correlation(row),
                row["start_timestamp"],
                row["end_timestamp"],
                0,
                _COPY_KIND.get(direction, 0),
                trace.OP_COPY,
                device,
                row.get("bytes", 0),
                thread(row.get("thread_id", 0)),
                seq,
            )

    _add_ranges(result, document, thread)
    api = np.fromiter(
        api_rows(), dtype=trace._API, count=len(records.get("hip_api", []))
    )
    ops = np.fromiter(
        activities(),
        dtype=trace._OPS,
        count=len(records.get("kernel_dispatch", []))
        + len(records.get("memory_copy", [])),
    )
    return api, ops, max_corr


def load(out_dir: Path, meta: dict) -> trace.Trace:
    paths = sorted((out_dir / "raw").rglob("*_results.json"))
    if not paths:
        raise ValueError(f"No native rocprofv3 JSON found under {out_dir / 'raw'}")
    result = trace.Trace(
        meta={
            **meta,
            "devices": {},
            "threads": {},
            "queues": {},
            "processes": [],
            "process_ranges": 0,
            "unnamed_markers": 0,
            "missing_copy_sizes": 0,
            "raw_dispatches": 0,
            "raw_kernel_ns": 0,
        },
        names={},
        ops=np.empty(0, dtype=trace._OPS),
        api=np.empty(0, dtype=trace._API),
    )
    apis, ops = [], []
    corr_base = seq_base = 0
    for path in paths:
        try:
            with path.open(encoding="utf-8") as fh:
                documents = json.load(fh)["rocprofiler-sdk-tool"]
            for document in documents:
                dispatches = document["buffer_records"].get("kernel_dispatch", [])
                result.meta["raw_dispatches"] += len(dispatches)
                result.meta["raw_kernel_ns"] += sum(
                    row["end_timestamp"] - row["start_timestamp"] for row in dispatches
                )
                api, activities, corr_base = _read_process(
                    result, document, corr_base, seq_base
                )
                apis.append(api)
                ops.append(activities)
                seq_base += len(activities)
                result.meta["processes"].append(document["metadata"]["pid"])
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise ValueError(
                f"Cannot import rocprofv3 JSON from {path}: {exc}"
            ) from exc
    if not ops:
        raise ValueError(f"No rocprofiler-sdk-tool sessions in {out_dir / 'raw'}")
    result.api = np.concatenate(apis)
    result.ops = np.sort(np.concatenate(ops), order="begin")
    return result


def _merge_intervals(intervals) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _length(intervals: list[tuple[int, int]]) -> int:
    return sum(end - start for start, end in intervals)


def _overlap_ns(first: list[tuple[int, int]], second: list[tuple[int, int]]) -> int:
    """Intersect two sorted interval unions."""
    i = j = total = 0
    while i < len(first) and j < len(second):
        a, b = first[i]
        s, e = second[j]
        total += max(0, min(b, e) - max(a, s))
        if b < e:
            i += 1
        else:
            j += 1
    return total


def write_phase_report(tr: trace.Trace, out_dir: Path, report: Path) -> None:
    windows = defaultdict(list)
    for rg in tr.ranges:
        if rg.name.startswith("phase."):
            name = rg.name.split(".")[1]
            windows[name].append((rg.start, rg.end))

    buckets = defaultdict(list)
    for i, index in enumerate(tr.op_range):
        rg = trace.phase_range(tr, int(index))
        name = rg.name.split(".")[1] if rg else "unassigned"
        buckets[name].append(i)

    all_active = _merge_intervals(
        (int(row["begin"]), int(row["end"])) for row in tr.ops
    )
    summary = {}
    for name in dict.fromkeys([*windows, *buckets]):
        indices = buckets[name]
        phase_windows = _merge_intervals(windows[name])
        intervals = []
        families = defaultdict(lambda: {"calls": 0, "ns": 0})
        kernels = defaultdict(lambda: {"calls": 0, "ns": 0})
        copies = defaultdict(
            lambda: {"calls": 0, "ns": 0, "bytes": 0, "unknown_sizes": 0}
        )
        attributed_ns = unattributed_ns = unmatched = 0
        for i in indices:
            row = tr.ops[i]
            start, end = int(row["begin"]), int(row["end"])
            ns = max(0, end - start)
            intervals.append((start, end))
            unmatched += not tr.op_enter[i]
            if row["op"] == trace.OP_COPY:
                info = tr.activity[int(row["seq"])]
                entry = copies[info.copy_direction]
                entry["calls"] += 1
                entry["ns"] += ns
                entry["bytes"] += info.copy_bytes or 0
                entry["unknown_sizes"] += info.copy_bytes is None
                continue
            kernel = kernels[tr.name(row["aux"])]
            kernel["calls"] += 1
            kernel["ns"] += ns
            index = trace._innermost_op_range(tr, int(tr.op_range[i]))
            if index >= 0:
                family = families[trace.op_family(tr.ranges[index].name)]
                family["calls"] += 1
                family["ns"] += ns
                attributed_ns += ns
            else:
                unattributed_ns += ns

        kernel_ns = attributed_ns + unattributed_ns
        for group in (kernels, families):
            for entry in group.values():
                entry["avg_us"] = entry["ns"] / entry["calls"] / 1000
                entry["pct_kernel_sum"] = (
                    100 * entry["ns"] / kernel_ns if kernel_ns else 0
                )
        wall_ns = _length(phase_windows)
        # Include all captured activity intersecting the windows, including
        # work launched before the driver entered the phase.
        active_in_windows = _overlap_ns(phase_windows, all_active)
        summary[name] = {
            "wall_ns": wall_ns if phase_windows else None,
            "gpu_active_ns": _length(_merge_intervals(intervals)),
            "idle_in_marked_windows_ns": wall_ns - active_in_windows
            if phase_windows
            else None,
            "kernel_ns": kernel_ns,
            "kernel_count": sum(entry["calls"] for entry in kernels.values()),
            "unattributed_kernel_ns": unattributed_ns,
            "op_coverage_pct": 100 * attributed_ns / kernel_ns if kernel_ns else None,
            "activities_without_api": unmatched,
            "families": dict(sorted(families.items(), key=lambda t: -t[1]["ns"])),
            "kernels": dict(sorted(kernels.items(), key=lambda t: -t[1]["ns"])),
            "hip_copies": copies,
        }
    evidence = {
        "phases": summary,
        "gpu_active_ns": _length(all_active),
        "devices": tr.meta["devices"],
        "threads": tr.meta["threads"],
        "queues": tr.meta["queues"],
    }
    (out_dir / "trace_phases.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
    )
    with report.open("a", encoding="utf-8") as stream:
        print(
            "\nPhases (assigned by HIP call, including asynchronous GPU work)",
            file=stream,
        )
        print(
            "Activity time is the union of GPU intervals. Copy bytes are HIP copy payloads.",
            file=stream,
        )
        for name, phase in summary.items():
            coverage = phase["op_coverage_pct"]
            coverage_text = f"{coverage:.1f}%" if coverage is not None else "n/a"
            print(
                f"  {name:<16} {phase['kernel_count']:>7} kernels, "
                f"{phase['kernel_ns'] / 1e6:>9.3f} ms kernel sum, "
                f"{phase['gpu_active_ns'] / 1e6:>9.3f} ms active, {coverage_text} op coverage",
                file=stream,
            )
