#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""
Download public ONNX Model Zoo CNNs for the MIGraphX backend GPU smoke test and
make every graph input/output dimension static (batch 1). The MIGraphX backend
only claims graphs with static shapes (docs/design/migraphx-backend.md).
ResNet-50 and MobileNetV2 are also written as fp16 (<name>_fp16.onnx, fp32
inputs/outputs) for the fp16 accuracy check.

Usage:
    python fetch_migraphx_cnn_models.py --output-dir models
"""

import argparse
import os
import urllib.request
import warnings

import onnx
from onnxconverter_common import float16

ZOO = "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification"
MODELS = {
    "resnet50": f"{ZOO}/resnet/model/resnet50-v1-12.onnx",
    "mobilenetv2": f"{ZOO}/mobilenet/model/mobilenetv2-12.onnx",
    "squeezenet1.1": f"{ZOO}/squeezenet/model/squeezenet1.1-7.onnx",
    "efficientnet-lite4": f"{ZOO}/efficientnet-lite4/model/efficientnet-lite4-11.onnx",
}
FP16 = ("resnet50", "mobilenetv2")


def make_static(model):
    """Replace every symbolic graph input/output dim (the batch) with 1."""
    for value in list(model.graph.input) + list(model.graph.output):
        for dim in value.type.tensor_type.shape.dim:
            if dim.HasField("dim_param"):
                dim.Clear()
                dim.dim_value = 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="models")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    for name, url in MODELS.items():
        path = os.path.join(args.output_dir, f"{name}.onnx")
        print(f"[{name}] {url}")
        with urllib.request.urlopen(url, timeout=300) as r:
            model = onnx.load_from_string(r.read())
        make_static(model)
        onnx.checker.check_model(model)
        onnx.save(model, path)
        if name in FP16:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # tiny weights clamp to fp16
                m16 = float16.convert_float_to_float16(model, keep_io_types=True)
            onnx.save(m16, os.path.join(args.output_dir, f"{name}_fp16.onnx"))


if __name__ == "__main__":
    main()
