#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Replace only eight native Llama attention middles using frozen BF16 assets."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import onnx
import torch
from onnx import TensorProto, helper

from common import LAYERS, MODEL, REVISION, WORK, get_selector_asset, save, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORK / "models/Eight")
    args = parser.parse_args()
    asset = get_selector_asset("llama-eight")
    assert (
        asset.config["base_model"] == MODEL
        and asset.config["base_model_revision"] == REVISION
    )
    assert asset.config["layers"] == LAYERS
    assert (
        asset.config["historical_block_budget"] == 512
        and asset.config["rotary_dimensions"] == 128
    )
    assert (
        asset.config["block_size_tokens"] == 4
        and asset.config["normalization_epsilon"] == 1e-6
    )
    source = WORK / "models/Original"
    original = onnx.load(source / "original.onnx", load_external_data=False)
    graph = onnx.load(source / "original.onnx", load_external_data=False)
    receipt = json.loads((source / "export.json").read_text())
    assert (
        receipt["layers"] == 32
        and sha(source / "original.onnx") == receipt["onnx_sha256"]
    )
    args.output.mkdir(parents=True, exist_ok=False)
    os.link(source / "original.weights.bin", args.output / "original.weights.bin")
    graph.opset_import.append(helper.make_opsetid("com.amd", 1))
    tensors = asset.tensors()
    hashes, changed = {}, []
    with (args.output / "qsa.selectors.bin").open("xb") as stream:
        for layer in LAYERS:
            prefix = f"model.layers.{layer}"
            node = next(n for n in graph.graph.node if n.name == prefix + ".attention")
            assert (
                node.op_type == "GroupQueryAttention" and node.domain == "com.microsoft"
            )
            names = []
            for kind in ["projection", "q_norm", "k_norm"]:
                name = f"selectors.{layer}.{kind}.weight"
                value = tensors[name].contiguous()
                assert value.dtype == torch.bfloat16
                raw = value.view(torch.uint8).numpy().tobytes()
                digest = hashlib.sha256(raw).hexdigest()
                assert digest == asset.provenance["tensor_records"][name]["sha256"]
                offset = stream.tell()
                stream.write(raw)
                tensor = TensorProto(name=name, data_type=TensorProto.BFLOAT16)
                tensor.dims.extend(value.shape)
                tensor.data_location = TensorProto.EXTERNAL
                for key, val in [
                    ("location", "qsa.selectors.bin"),
                    ("offset", offset),
                    ("length", len(raw)),
                ]:
                    tensor.external_data.add(key=key, value=str(val))
                graph.graph.initializer.append(tensor)
                hashes[name] = digest
                names.append(name)
            inputs = [
                *node.input[:7],
                prefix + ".input_layernorm",
                *names,
                "cos_cache",
                "sin_cache",
                "position_ids",
            ]
            assert len(inputs) == 14
            node.op_type, node.domain = "LlamaQsaGroupQueryAttention", "com.amd"
            del node.attribute[:]
            del node.input[:]
            node.input.extend(inputs)
            changed.append(node.name)
    assert len(changed) == 8 and len(hashes) == 24
    assert len(graph.graph.node) == len(original.graph.node)
    for before, after in zip(original.graph.node, graph.graph.node, strict=True):
        if before.name not in changed:
            assert before.SerializeToString() == after.SerializeToString()
    for before, after in zip(original.graph.initializer, graph.graph.initializer):
        assert before.SerializeToString() == after.SerializeToString()
    onnx.save_model(graph, args.output / "original.onnx")
    for name in ["LICENSE", "NOTICE"]:
        shutil.copyfile(asset.folder / name, args.output / name)
    receipt.update(
        variant="Eight",
        selectors_loaded=True,
        selector_layers=LAYERS,
        selector_tensor_sha256=hashes,
        selector_asset=asset.receipt(),
        selector_data_sha256=sha(args.output / "qsa.selectors.bin"),
        baseline_onnx_sha256=receipt["onnx_sha256"],
        onnx_sha256=sha(args.output / "original.onnx"),
        exporter_sha256=sha(Path(__file__)),
    )
    save(args.output / "export.json", receipt)
    print("Frozen Llama Eight export:", receipt["onnx_sha256"], flush=True)


if __name__ == "__main__":
    main()
