#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""CPU-only, byte-verified attention derivative of the pinned AMD release."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import urllib.request

import onnx
from onnx import TensorProto, helper

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("QSA_OGA_WORK_DIR", ROOT / "_local/qwen-oga-current-main"))
RELEASE = Path(os.environ.get("QSA_OGA_RELEASE_ROOT", WORK / "release"))
REVISION = "9b37cf56a001720ba7ce98ff80ea651b02e5931b"
LAYERS = [3, 7, 23, 27, 31, 35, 39, 63]
SELECTOR_PROFILES = {
    "qwen-four": dict(layers=[27, 31, 35, 39], variant="Four"),
    "qwen-eight": dict(layers=LAYERS, variant="Eight"),
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def verify_release(folder):
    manifest_path = WORK / "release-api.json"
    if not manifest_path.exists():
        url = f"https://huggingface.co/api/models/amd/Qwen3.8-27B_gpuep_1.0_gpu_128/revision/{REVISION}?blobs=true"
        with urllib.request.urlopen(url, timeout=60) as response:
            manifest = json.load(response)
        assert manifest["sha"] == REVISION
        save(manifest_path, manifest)
    manifest = json.loads(manifest_path.read_text())
    assert manifest["sha"] == REVISION
    files = {}
    for row in manifest["siblings"]:
        name = row["rfilename"]
        path = folder / name
        assert path.is_file() and path.stat().st_size == row["size"], name
        digest = sha(path)
        if row.get("lfs"):
            assert digest == row["lfs"]["sha256"], name
        else:
            payload = path.read_bytes()
            git_blob = hashlib.sha1(
                b"blob " + str(len(payload)).encode() + b"\0" + payload
            ).hexdigest()
            assert git_blob == row["blobId"], name
        files[name] = dict(bytes=path.stat().st_size, sha256=digest)
        print("Verified release", name, flush=True)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=RELEASE)
    parser.add_argument("--label", default="release-v1")
    parser.add_argument(
        "--selector-asset", choices=list(SELECTOR_PROFILES), default="qwen-eight"
    )
    args = parser.parse_args()
    profile = SELECTOR_PROFILES[args.selector_asset]
    layers = profile["layers"]
    assert args.label == Path(args.label).name and args.label not in [".", ".."]
    files = verify_release(args.release)
    config = json.loads((args.release / "genai_config.json").read_text())
    assert config["model"]["type"] == "qwen3_5"
    assert not config["model"]["decoder"].get("pipeline")
    source = onnx.load(args.release / "text.onnx", load_external_data=False)
    graph = onnx.ModelProto()
    graph.CopyFrom(source)
    selected = {
        f"/model/layers.{layer}/attn/GroupQueryAttention": layer for layer in layers
    }
    producers = {name: node for node in source.graph.node for name in node.output}
    attention = [n for n in source.graph.node if n.op_type == "GroupQueryAttention"]
    assert (
        len(attention) == 16
        and sum(n.op_type == "LinearAttention" for n in source.graph.node) == 48
    )
    assert set(selected) <= {n.name for n in attention}
    init = {t.name: t for t in source.graph.initializer}
    for name in ["model.rotary_emb.cos_cache", "model.rotary_emb.sin_cache"]:
        assert init[name].data_type == TensorProto.FLOAT and list(init[name].dims) == [
            262144,
            32,
        ]
    sys.path.insert(0, str(ROOT / "scripts/qsa"))
    from selector_assets import get_selector_asset
    import torch

    torch.set_num_threads(2)
    assert not torch.cuda.is_initialized()
    asset = get_selector_asset(args.selector_asset)
    assert asset.config["layers"] == layers
    if args.selector_asset == "qwen-eight":
        assert (
            asset.provenance["source_checkpoint_sha256"]
            == "76b1bcab417879a9d47d5cd8c023939ef35ada89d761c894c638461bd10a09b7"
        )
    tensors = asset.tensors()
    output = WORK / "models" / args.label
    assert not output.exists(), "Use a new label; preserve existing derivatives"
    original = output / "Original"
    changed = output / profile["variant"]
    for destination in [original, changed]:
        destination.mkdir(parents=True)
        for name in files:
            src, dst = args.release / name, destination / name
            if name.endswith(".data"):
                os.link(src, dst)
            else:
                shutil.copyfile(src, dst)
    records, boundaries = {}, {}
    shapes = {
        "projection.weight": (640, 5120),
        "q_norm.weight": (128,),
        "token_k_norm.weight": (128,),
        "pool_k_norm.weight": (128,),
    }
    assert not any(o.domain == "com.amd" for o in graph.opset_import)
    graph.opset_import.append(helper.make_opsetid("com.amd", 1))
    with (changed / "qsa.selectors.bin").open("xb") as data:
        for node in graph.graph.node:
            if node.name not in selected:
                continue
            layer = selected[node.name]
            attributes = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            assert (
                node.domain == "com.microsoft" and node.op_type == "GroupQueryAttention"
            )
            assert attributes == dict(
                num_heads=24,
                kv_num_heads=4,
                scale=0.0625,
                local_window_size=-1,
                softcap=0.0,
                do_rotary=0,
                rotary_interleaved=0,
            )
            assert len(node.output) == 3 and all(not x for x in node.input[7:])
            assert node.input[3:5] == [
                f"past_key_values.{layer}.key",
                f"past_key_values.{layer}.value",
            ]
            v = producers[node.input[2]]
            assert v.op_type == "MatMulNBits"
            hidden = v.input[0]
            assert hidden == f"/model/layers.{layer}/input_layernorm/output_0"
            names = []
            digest = hashlib.sha256()
            for key, shape in shapes.items():
                name = f"selectors.{layer}.{key}"
                tensor = tensors[name]
                assert tuple(tensor.shape) == shape and tensor.dtype == torch.bfloat16
                assert torch.isfinite(tensor).all()
                raw = tensor.contiguous().view(torch.uint8).numpy().tobytes()
                assert (
                    hashlib.sha256(raw).hexdigest()
                    == asset.provenance["tensor_records"][name]["sha256"]
                )
                digest.update(key.encode())
                digest.update(str(tuple(tensor.shape)).encode())
                digest.update(str(tensor.dtype).encode())
                digest.update(raw)
                offset = data.tell()
                data.write(raw)
                entry = TensorProto(name=name, data_type=TensorProto.BFLOAT16)
                entry.dims.extend(shape)
                entry.data_location = TensorProto.EXTERNAL
                for k, value in [
                    ("location", "qsa.selectors.bin"),
                    ("offset", str(offset)),
                    ("length", str(len(raw))),
                ]:
                    entry.external_data.add(key=k, value=value)
                graph.graph.initializer.append(entry)
                records[name] = dict(
                    shape=list(shape),
                    dtype="BF16",
                    offset=offset,
                    bytes=len(raw),
                    sha256=hashlib.sha256(raw).hexdigest(),
                )
                names.append(name)
            if "source_tensor_digests" in asset.spec:
                assert (
                    digest.hexdigest()
                    == asset.spec["source_tensor_digests"][str(layer)]
                )
            native = list(node.input[:7])
            boundaries[str(layer)] = dict(
                native_inputs=native,
                hidden=hidden,
                outputs=list(node.output),
                original_node_sha256=hashlib.sha256(
                    node.SerializeToString()
                ).hexdigest(),
            )
            node.op_type, node.domain = "QwenOgaQsaGroupQueryAttention", "com.amd"
            del node.attribute[:]
            del node.input[:]
            node.input.extend(
                [
                    *native,
                    hidden,
                    *names,
                    "model.rotary_emb.cos_cache",
                    "model.rotary_emb.sin_cache",
                    "position_ids",
                ]
            )
    for node in graph.graph.node:
        if node.name not in selected:
            continue
        layer = selected[node.name]
        past_name = f"past_key_values.{layer}.qsa_indexer"
        present_name = f"present.{layer}.qsa_indexer"
        node.input.extend([past_name, "qsa_past_sequence_length"])
        node.output.append(present_name)
        boundaries[str(layer)].update(
            selector_cache_input=past_name,
            selector_cache_output=present_name,
            native_past_input="qsa_past_sequence_length",
        )
        graph.graph.input.append(
            helper.make_tensor_value_info(
                past_name, TensorProto.BFLOAT16, ["batch_size", "qsa_cache_length", 128]
            )
        )
        graph.graph.output.append(
            helper.make_tensor_value_info(
                present_name,
                TensorProto.BFLOAT16,
                ["batch_size", "qsa_cache_length", 128],
            )
        )
    graph.graph.input.append(
        helper.make_tensor_value_info(
            "qsa_past_sequence_length", TensorProto.INT32, [1]
        )
    )
    assert len(records) == 4 * len(layers) and len(boundaries) == len(layers)
    assert len(graph.graph.node) == len(source.graph.node)
    assert all(
        a.SerializeToString() == b.SerializeToString()
        for a, b in zip(source.graph.node, graph.graph.node)
        if a.name not in selected
    )
    assert all(
        a.SerializeToString() == b.SerializeToString()
        for a, b in zip(source.graph.initializer, graph.graph.initializer)
    )
    assert [
        x.SerializeToString()
        for x in list(graph.graph.input)[: len(source.graph.input)]
    ] == [x.SerializeToString() for x in source.graph.input]
    assert [
        x.SerializeToString()
        for x in list(graph.graph.output)[: len(source.graph.output)]
    ] == [x.SerializeToString() for x in source.graph.output]
    config["model"]["decoder"]["indexer_compress_ratio"] = 4
    config["model"]["decoder"]["inputs"].update(
        past_indexer_names="past_key_values.%d.qsa_indexer",
        past_sequence_length="qsa_past_sequence_length",
    )
    config["model"]["decoder"]["outputs"]["present_indexer_names"] = (
        "present.%d.qsa_indexer"
    )
    save(changed / "genai_config.json", config)
    onnx.save_model(graph, changed / "text.onnx")
    disk = onnx.load(changed / "text.onnx", load_external_data=False)
    with (changed / "qsa.selectors.bin").open("rb") as data:
        for tensor in disk.graph.initializer:
            if tensor.name in records:
                r = records[tensor.name]
                data.seek(r["offset"])
                assert hashlib.sha256(data.read(r["bytes"])).hexdigest() == r["sha256"]
    # Runtime-generated configs/caches belong in separate per-run directories.
    assert sha(original / "text.onnx") == files["text.onnx"]["sha256"]
    assert not torch.cuda.is_initialized()
    receipt = dict(
        state="cpu_export_verified_not_oga_qualified",
        model="amd/Qwen3.8-27B_gpuep_1.0_gpu_128",
        revision=REVISION,
        release_manifest_sha256=sha(WORK / "release-api.json"),
        protocol_sha256=sha(WORK / "protocol.json")
        if (WORK / "protocol.json").exists()
        else None,
        release_files=files,
        layers=layers,
        changed_variant=profile["variant"],
        selector_configuration=args.selector_asset,
        derivative_graph_sha256=sha(changed / "text.onnx"),
        selector_data_sha256=sha(changed / "qsa.selectors.bin"),
        selector_asset=asset.receipt(),
        selector_tensors=records,
        boundaries=boundaries,
        backbone_initializers_unchanged=True,
        non_selected_nodes_unchanged=True,
        ordinary_graph_inputs_outputs_unchanged=True,
        selector_cache_io_added=True,
        derivative_config_sha256=sha(changed / "genai_config.json"),
        selector_cache_owner="GenAI IndexerCache per Generator; native allocator; BF16 [B,C,128]",
        genai_decoder="MultiModalLanguageModel/DecoderState; existing native IndexerCache",
        genai_qsa_patch_required=False,
        training_updates=0,
        generator_cache_ownership="Must be native OGA; not qualified by this CPU export",
        pending=[
            "Native OGA lifecycle qualification",
            "QSA auxiliary-state multi-token append",
            "Serialized GPU controls/performance/shared CoT",
        ],
        exporter_sha256=sha(Path(__file__)),
    )
    save(output / "export.json", receipt)
    save(
        WORK / "release-verification.json",
        dict(
            state="verified",
            model=receipt["model"],
            revision=REVISION,
            files=files,
            manifest_sha256=receipt["release_manifest_sha256"],
        ),
    )
    print(
        f"Verified immutable release and {len(layers)} attention-only replacements; OGA execution remains unqualified",
        flush=True,
    )


if __name__ == "__main__":
    main()
