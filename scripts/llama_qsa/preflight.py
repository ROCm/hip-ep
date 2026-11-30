#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Read-only Windows GPU-load/power receipt; never stop competing processes."""

import argparse
import ctypes
import json
import os
import platform
import re
import subprocess
import time

import psutil

from common import WORK, save


class PowerStatus(ctypes.Structure):
    _fields_ = [
        ("ac", ctypes.c_ubyte),
        ("battery_flag", ctypes.c_ubyte),
        ("battery_percent", ctypes.c_ubyte),
        ("reserved", ctypes.c_ubyte),
        ("battery_life", ctypes.c_uint32),
        ("battery_full_life", ctypes.c_uint32),
    ]


def power():
    status = PowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        raise ctypes.WinError()
    return dict(
        ac_line_status=int(status.ac),
        battery_flag=int(status.battery_flag),
        battery_percent=int(status.battery_percent),
    )


def capture():
    cpu = psutil.cpu_percent(interval=1)
    script = "$s=Get-Counter -Counter '\\GPU Engine(*)\\Utilization Percentage' -SampleInterval 1 -MaxSamples 3; $r=@($s|ForEach-Object {$_.CounterSamples}|Where-Object {$_.CookedValue -ge 0.1}|Select-Object InstanceName,CookedValue); ConvertTo-Json -InputObject $r -Compress"
    # Windows counter paths have one leading/backslash separator at execution.
    script = script.replace("\\\\", "\\")
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True
    )
    entries = (
        json.loads(result.stdout)
        if result.returncode == 0 and result.stdout.strip()
        else []
    )
    if isinstance(entries, dict):
        entries = [entries]
    busy = []
    for entry in entries:
        match = re.search(r"pid_(\d+)_", entry["InstanceName"])
        pid = int(match.group(1)) if match else None
        try:
            name = psutil.Process(pid).name() if pid is not None else None
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            name = "unavailable"
        entry.update(pid=pid, process_name=name)
        if (
            pid != os.getpid()
            and name
            and name.lower()
            in [
                "python.exe",
                "python3.12.exe",
                "llama-server.exe",
                "ollama.exe",
                "vmmemwsl",
            ]
        ):
            busy.append(entry)
    return dict(
        recorded_unix=time.time(),
        platform=platform.platform(),
        power=power(),
        cpu_percent=cpu,
        available_ram_bytes=psutil.virtual_memory().available,
        gpu_counter_returncode=result.returncode,
        gpu_counter_error=result.stderr.strip(),
        active_gpu_samples=entries,
        competing_model_samples=busy,
        no_competing_model_observed=not busy and result.returncode == 0,
        wattage_measured=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(WORK / "preflight.json"))
    args = parser.parse_args()
    receipt = capture()
    save(args.output, receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
