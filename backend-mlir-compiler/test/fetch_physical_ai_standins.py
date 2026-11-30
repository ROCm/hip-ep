#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""
Download public ONNX exports that stand in for the Physical AI model list
(AIESW-51526) and make every graph input/output dimension static, as the
MIGraphX backend requires (docs/design/migraphx-backend.md).

| Physical AI model | Stand-in here                                 |
|-------------------|-----------------------------------------------|
| EfficientNetV2    | timm efficientnetv2_rw_s (ONNX Model Zoo)     |
| HRNetV2-W64       | timm hrnet_w64 (ONNX Model Zoo)               |
| CLIP ViT-B/16     | openai clip-vit-base-patch16 vision encoder   |
| DeepLabV3         | deeplabv3-mobilevit-small                     |
| YOLO12n           | yolov10n                                      |
| SAM2              | sam2.1-hiera-tiny vision encoder (weights in  |
|                   | a separate .onnx_data file: external weights) |

CenterPoint and DeepSORT have no public ONNX export. Output shapes were read
from an ORT CPU run at the fixed input shape. Files already present are kept,
so a persistent --output-dir acts as a cache.

yolov10n also gets a real image input (<name>_inputs/, hip-onnx-runner -i):
with random pixels its top-300 scores are near-ties and the row order of the
output is arbitrary, so it is compared by detections (compare_detections.py).

Usage:
    python fetch_physical_ai_standins.py --output-dir pai-models
"""

import argparse
import os
import urllib.request

import onnx

ZOO = "https://media.githubusercontent.com/media/onnx/models/main/Computer_Vision"
HF = "https://huggingface.co"
SAM2 = f"{HF}/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/main/onnx"

# name: (url, input shape, {output name: shape}, extra files next to the model)
MODELS = {
    "effnetv2_s": (
        f"{ZOO}/efficientnetv2_rw_s_Opset17_timm/efficientnetv2_rw_s_Opset17.onnx",
        [1, 3, 288, 288],
        {},
        [],
    ),
    "hrnet_w64": (
        f"{ZOO}/hrnet_w64_Opset17_timm/hrnet_w64_Opset17.onnx",
        [1, 3, 224, 224],
        {},
        [],
    ),
    "clip_vit_b16_vision": (
        f"{HF}/Xenova/clip-vit-base-patch16/resolve/main/onnx/vision_model.onnx",
        [1, 3, 224, 224],
        {"image_embeds": [1, 512]},
        [],
    ),
    "deeplabv3_mobilevit_s": (
        f"{HF}/Xenova/deeplabv3-mobilevit-small/resolve/main/onnx/model.onnx",
        [1, 3, 512, 512],
        {"logits": [1, 21, 32, 32]},
        [],
    ),
    "yolov10n": (
        f"{HF}/onnx-community/yolov10n/resolve/main/onnx/model.onnx",
        [1, 3, 640, 640],
        {},
        [],
    ),
    "sam2_hiera_tiny_encoder": (
        f"{SAM2}/vision_encoder.onnx",
        [1, 3, 1024, 1024],
        {
            "image_embeddings.0": [1, 32, 256, 256],
            "image_embeddings.1": [1, 64, 128, 128],
            "image_embeddings.2": [1, 256, 64, 64],
        },
        [f"{SAM2}/vision_encoder.onnx_data"],
    ),
}


# name: (input name, square side) for models fed a real image.
IMAGE = "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg"
IMAGE_INPUTS = {"yolov10n": ("images", 640)}


def write_image_input(out_dir, name, input_name, side):
    import numpy as np
    from PIL import Image

    img_path = os.path.join(out_dir, "bus.jpg")
    download(IMAGE, img_path)
    img = Image.open(img_path).convert("RGB").resize((side, side))
    x = (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]
    in_dir = os.path.join(out_dir, f"{name}_inputs")
    os.makedirs(in_dir, exist_ok=True)
    np.ascontiguousarray(x).tofile(
        os.path.join(in_dir, f"input_0_{input_name}_fp32.bin")
    )


def download(url, path):
    if os.path.exists(path):
        return
    print(f"  {url}")
    tmp = path + ".part"
    with urllib.request.urlopen(url, timeout=900) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    os.replace(tmp, path)


def set_dims(value, shape):
    dims = value.type.tensor_type.shape.dim
    if len(dims) != len(shape):
        raise ValueError(f"{value.name}: rank {len(dims)} != {len(shape)}")
    for dim, v in zip(dims, shape):
        dim.Clear()
        dim.dim_value = v


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="pai-models")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    for name, (url, in_shape, out_shapes, extra) in MODELS.items():
        path = os.path.join(args.output_dir, f"{name}.onnx")
        if name in IMAGE_INPUTS:
            write_image_input(args.output_dir, name, *IMAGE_INPUTS[name])
        if os.path.exists(path):
            print(f"[{name}] cached")
            continue
        print(f"[{name}]")
        for e in extra:  # external weights keep their original file name
            download(e, os.path.join(args.output_dir, e.rsplit("/", 1)[1]))
        raw = path + ".orig"
        download(url, raw)
        model = onnx.load(raw, load_external_data=False)
        inits = {i.name for i in model.graph.initializer}
        inputs = [i for i in model.graph.input if i.name not in inits]
        if len(inputs) != 1:
            raise ValueError(f"{name}: expected one graph input, got {len(inputs)}")
        set_dims(inputs[0], in_shape)
        for out in model.graph.output:
            if out.name in out_shapes:
                set_dims(out, out_shapes[out.name])
            elif any(
                not d.HasField("dim_value") for d in out.type.tensor_type.shape.dim
            ):
                raise ValueError(f"{name}: output {out.name} is not static")
        onnx.save(model, path)
        os.remove(raw)


if __name__ == "__main__":
    main()
