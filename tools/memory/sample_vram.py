#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Sample Linux whole-device VRAM while a child command runs (20 ms default)."""

import argparse
import csv
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=0.02)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    cards = sorted(Path("/sys/class/drm").glob("card[0-9]*/device/mem_info_vram_used"))
    if not cards or not command or args.interval <= 0:
        parser.error(
            "Requires AMD DRM sysfs counters, a command, and a positive interval"
        )
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_ns", "card", "used_bytes"])
        process = subprocess.Popen(command)
        while True:
            for card in cards:
                writer.writerow(
                    [time.monotonic_ns(), card.parents[1].name, int(card.read_text())]
                )
            stream.flush()
            if process.poll() is not None:
                break
            time.sleep(args.interval)
    raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
