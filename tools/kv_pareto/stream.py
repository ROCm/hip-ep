#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Separate-process shader streaming reference for the model campaign."""

import argparse
import json
from support import register_device, Device, StreamReference

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream-only", action="store_true")
    parser.parse_args()
    register_device()
    ref = StreamReference(Device(), 128 << 20)
    try:
        result = ref.measure()
        print(
            json.dumps(
                {
                    "traffic_gbps": result["traffic_gbps"],
                    "median_ms": result["median_ms"],
                }
            )
        )
    finally:
        ref.close()
