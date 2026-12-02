#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Build a frozen-selector derivative of the unchanged AMD Llama Instruct export."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

ROOT = Path(__file__).resolve().parents[2]
MODEL = "amd/Llama-3.1-8B-Instruct-awq-g128-int4-onnx-directml"
REVISION = "adcb28bae3b6e517849539595785e1d5d542a2a0"
LAYERS = [12, 17, 18, 19, 23, 26, 28, 29]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(16 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    assert not args.output.exists(), (
        "Preserve existing derivatives; choose a fresh output"
    )
    manifest = json.loads(args.manifest.read_text())
    assert manifest["id"] == MODEL and manifest["sha"] == REVISION
    files = {}
    for row in manifest["siblings"]:
        name = row["rfilename"]
        assert Path(name).name == name
        path = args.release / name
        assert path.is_file() and path.stat().st_size == row["size"]
        digest = sha(path)
        if row.get("lfs"):
            assert digest == row["lfs"]["sha256"]
        else:
            payload = path.read_bytes()
            assert (
                hashlib.sha1(
                    b"blob " + str(len(payload)).encode() + b"\0" + payload
                ).hexdigest()
                == row["blobId"]
            )
        files[name] = dict(bytes=path.stat().st_size, sha256=digest)
        print("Verified released file", name, flush=True)
    config = json.loads((args.release / "genai_config.json").read_text())
    assert config["model"]["type"] == "llama"
    assert config["model"]["decoder"]["num_hidden_layers"] == 32
    source = onnx.load(args.release / "model.onnx", load_external_data=False)
    graph = onnx.ModelProto()
    graph.CopyFrom(source)
    attention = [n for n in source.graph.node if n.op_type == "GroupQueryAttention"]
    assert len(attention) == 32
    selected = {
        f"/model/layers.{layer}/attn/GroupQueryAttention": layer for layer in LAYERS
    }
    assert set(selected) <= {n.name for n in attention}
    initializers = {t.name: t for t in source.graph.initializer}
    producers = {name: n for n in source.graph.node for name in n.output}
    sys.path.insert(0, str(ROOT / "scripts/qsa"))
    from selector_assets import get_selector_asset
    import torch

    torch.set_num_threads(2)
    assert not torch.cuda.is_initialized()
    asset = get_selector_asset("llama-eight", offline=True)
    assert asset.config["layers"] == LAYERS
    tensors = asset.tensors()
    args.output.mkdir(parents=True)
    original, changed = args.output / "Original", args.output / "Eight"
    for folder in [original, changed]:
        folder.mkdir()
        for name in files:
            if name.endswith(".data"):
                os.link(args.release / name, folder / name)
            else:
                shutil.copyfile(args.release / name, folder / name)
    records, boundaries, rope = {}, {}, {}
    graph.opset_import.append(helper.make_opsetid("com.amd", 1))

    with (changed / "qsa.selectors.bin").open("xb") as data:

        def add(name, raw, dtype, shape):
            offset = data.tell()
            data.write(raw)
            tensor = TensorProto(name=name, data_type=dtype, dims=shape)
            tensor.data_location = TensorProto.EXTERNAL
            for key, value in [
                ("location", "qsa.selectors.bin"),
                ("offset", str(offset)),
                ("length", str(len(raw))),
            ]:
                tensor.external_data.add(key=key, value=value)
            graph.graph.initializer.append(tensor)
            return dict(
                offset=offset,
                bytes=len(raw),
                sha256=hashlib.sha256(raw).hexdigest(),
                shape=list(shape),
                dtype=TensorProto.DataType.Name(dtype),
            )

        for source_name in ["cos_cache", "sin_cache"]:
            table = initializers[source_name]
            assert table.data_type == TensorProto.FLOAT16 and list(table.dims) == [
                131072,
                64,
            ]
            external = {v.key: v.value for v in table.external_data}
            assert external["location"] == "model.onnx.data"
            offset, length = int(external.get("offset", 0)), int(external["length"])
            assert length == 131072 * 64 * 2 and offset >= 0
            assert offset + length <= files["model.onnx.data"]["bytes"]
            with (args.release / "model.onnx.data").open("rb") as stream:
                stream.seek(offset)
                raw = stream.read(65536 * 64 * 2)
            assert len(raw) == 65536 * 64 * 2
            values = np.frombuffer(raw, dtype="<f2").astype("<f4")
            assert np.isfinite(values).all()
            name = "qsa_selector." + source_name
            rope[source_name] = dict(
                source_dtype="FLOAT16",
                source_shape=[131072, 64],
                source_prefix_sha256=hashlib.sha256(raw).hexdigest(),
                conversion="Lossless FP16-to-FP32 promotion of first 65536 native table rows for selectors only; ordinary Q/K rotary graph/tables unchanged",
                **add(name, values.tobytes(), TensorProto.FLOAT, [65536, 64]),
            )

        for node in graph.graph.node:
            if node.name not in selected:
                continue
            layer = selected[node.name]
            attributes = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            assert node.domain == "com.microsoft"
            assert attributes == dict(
                num_heads=32,
                kv_num_heads=8,
                scale=float(np.float32(1 / np.sqrt(128))),
                softcap=0.0,
                do_rotary=0,
                rotary_interleaved=0,
            )
            assert len(node.output) == 3 and all(not v for v in node.input[7:])
            assert node.input[3:5] == [
                f"past_key_values.{layer}.key",
                f"past_key_values.{layer}.value",
            ]
            value_node = producers[node.input[2]]
            assert value_node.op_type == "MatMulNBits"
            hidden = value_node.input[0]
            assert "input_layernorm" in hidden
            names = []
            for key, shape in {
                "projection.weight": (640, 4096),
                "q_norm.weight": (128,),
                "k_norm.weight": (128,),
            }.items():
                name = f"selectors.{layer}.{key}"
                tensor = tensors[name]
                assert (
                    tensor.dtype == torch.bfloat16
                    and tuple(tensor.shape) == shape
                    and torch.isfinite(tensor).all()
                )
                raw = tensor.contiguous().view(torch.uint8).numpy().tobytes()
                assert (
                    hashlib.sha256(raw).hexdigest()
                    == asset.provenance["tensor_records"][name]["sha256"]
                )
                records[name] = add(name, raw, TensorProto.BFLOAT16, shape)
                names.append(name)
            native_inputs, native_outputs = list(node.input[:7]), list(node.output)
            boundaries[str(layer)] = dict(
                native_inputs=native_inputs,
                hidden=hidden,
                outputs=native_outputs,
                original_node_sha256=hashlib.sha256(
                    node.SerializeToString()
                ).hexdigest(),
            )
            node.op_type, node.domain = "LlamaOgaQsaGroupQueryAttention", "com.amd"
            del node.attribute[:]
            del node.input[:]
            cache, present = (
                f"past_key_values.{layer}.qsa_indexer",
                f"present.{layer}.qsa_indexer",
            )
            node.input.extend(
                [
                    *native_inputs,
                    hidden,
                    *names,
                    "qsa_selector.cos_cache",
                    "qsa_selector.sin_cache",
                    "position_ids",
                    cache,
                    "qsa_past_sequence_length",
                ]
            )
            node.output.append(present)
            for target, name in [
                (graph.graph.input, cache),
                (graph.graph.output, present),
            ]:
                target.append(
                    helper.make_tensor_value_info(
                        name,
                        TensorProto.BFLOAT16,
                        ["batch_size", "qsa_cache_length", 128],
                    )
                )
        graph.graph.input.append(
            helper.make_tensor_value_info(
                "qsa_past_sequence_length", TensorProto.INT32, [1]
            )
        )
    assert len(records) == 24 and len(boundaries) == 8
    assert len(source.graph.node) == len(graph.graph.node)
    assert all(
        a.SerializeToString() == b.SerializeToString()
        for a, b in zip(source.graph.node, graph.graph.node)
        if a.name not in selected
    )
    assert all(
        a.SerializeToString() == b.SerializeToString()
        for a, b in zip(source.graph.initializer, graph.graph.initializer)
    )
    assert all(
        a.SerializeToString() == b.SerializeToString()
        for a, b in zip(source.graph.input, graph.graph.input)
    )
    assert all(
        a.SerializeToString() == b.SerializeToString()
        for a, b in zip(source.graph.output, graph.graph.output)
    )
    config["model"]["decoder"]["indexer_compress_ratio"] = 4
    config["model"]["decoder"]["inputs"].update(
        past_indexer_names="past_key_values.%d.qsa_indexer",
        past_sequence_length="qsa_past_sequence_length",
    )
    config["model"]["decoder"]["outputs"]["present_indexer_names"] = (
        "present.%d.qsa_indexer"
    )
    save(changed / "genai_config.json", config)
    onnx.save_model(graph, changed / "model.onnx")
    assert sha(original / "model.onnx") == files["model.onnx"]["sha256"]
    serialized = onnx.load(changed / "model.onnx", load_external_data=False)
    serialized_initializers = {t.name: t for t in serialized.graph.initializer}
    payload = (changed / "qsa.selectors.bin").read_bytes()
    for name, spec in {**records, **rope}.items():
        tensor = (
            serialized_initializers[name]
            if name in records
            else serialized_initializers["qsa_selector." + name]
        )
        metadata = {entry.key: entry.value for entry in tensor.external_data}
        assert metadata["location"] == "qsa.selectors.bin"
        assert (
            int(metadata["offset"]) == spec["offset"]
            and int(metadata["length"]) == spec["bytes"]
        )
        raw = payload[spec["offset"] : spec["offset"] + spec["bytes"]]
        assert hashlib.sha256(raw).hexdigest() == spec["sha256"]
    assert not torch.cuda.is_initialized()
    save(
        args.output / "export.json",
        dict(
            state="cpu_export_verified_not_oga_qualified",
            model=MODEL,
            revision=REVISION,
            layers=LAYERS,
            release_manifest_sha256=sha(args.manifest),
            release_files=files,
            derivative_graph_sha256=sha(changed / "model.onnx"),
            derivative_config_sha256=sha(changed / "genai_config.json"),
            selector_data_sha256=sha(changed / "qsa.selectors.bin"),
            selector_asset=asset.receipt(),
            selector_tensors=records,
            selector_rope_tables=rope,
            boundaries=boundaries,
            backbone_initializers_unchanged=True,
            non_selected_nodes_unchanged=True,
            ordinary_graph_inputs_outputs_unchanged=True,
            selector_cache_owner="Native GenAI IndexerCache per Generator",
            genai_qsa_patch_required=False,
            training_updates=0,
            exporter_sha256=sha(Path(__file__)),
        ),
    )
    print(
        "Verified AMD Llama Instruct attention-only derivative; native GPU qualification pending",
        flush=True,
    )


if __name__ == "__main__":
    main()
