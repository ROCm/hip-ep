#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Post-run byte identities for official Instruct, native backbone and selectors."""

import json
from common import LAYERS, ROOT, WORK, get_selector_asset, save, sha
import onnx


def main():
    source = json.loads((WORK / "source-verification.json").read_text())
    original = WORK / "models/Original"
    eight = WORK / "models/Eight"
    a, b = [json.loads((p / "export.json").read_text()) for p in [original, eight]]
    shards = source.get("shard_sha256") or {
        n: v["sha256"] for n, v in source["files"].items() if n.endswith(".safetensors")
    }
    for name, expected in shards.items():
        assert sha(WORK / "base-model" / name) == expected
    from huggingface_hub import HfApi
    from common import MODEL, REVISION
    import hashlib

    info = HfApi().model_info(MODEL, revision=REVISION, files_metadata=True)
    assert info.sha == REVISION
    metadata = {}
    for entry in info.siblings:
        if entry.rfilename not in [
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors.index.json",
            "special_tokens_map.json",
        ]:
            continue
        path = WORK / "base-model" / entry.rfilename
        if not path.exists():
            continue
        raw = path.read_bytes()
        if entry.lfs:
            assert hashlib.sha256(raw).hexdigest() == entry.lfs.sha256
        else:
            assert (
                hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
                == entry.blob_id
            )
        metadata[entry.rfilename] = dict(
            sha256=sha(path), official_git_blob_id=entry.blob_id
        )
    assert (original / "original.weights.bin").samefile(eight / "original.weights.bin")
    assert (
        sha(original / "original.weights.bin") == a["data_sha256"] == b["data_sha256"]
    )
    assert sha(original / "original.onnx") == a["onnx_sha256"]
    assert sha(eight / "original.onnx") == b["onnx_sha256"]
    asset = get_selector_asset("llama-eight", offline=True)
    assert sha(eight / "qsa.selectors.bin") == b["selector_data_sha256"]
    ga, gb = [
        onnx.load(p / "original.onnx", load_external_data=False)
        for p in [original, eight]
    ]
    nodes = {f"model.layers.{layer}.attention" for layer in LAYERS}
    assert len(ga.graph.node) == len(gb.graph.node)
    for old, new in zip(ga.graph.node, gb.graph.node, strict=True):
        if old.name in nodes:
            assert (
                old.op_type == "GroupQueryAttention"
                and new.op_type == "LlamaQsaGroupQueryAttention"
                and len(new.input) == 14
            )
        else:
            assert old.SerializeToString() == new.SerializeToString()
    assert sum(n.op_type == "MatMulNBits" for n in gb.graph.node) == 224
    for old, new in zip(ga.graph.initializer, gb.graph.initializer):
        assert old.SerializeToString() == new.SerializeToString()
    checked = {}
    for tensor in gb.graph.initializer[len(ga.graph.initializer) :]:
        assert tensor.data_type == onnx.TensorProto.BFLOAT16
        ext = {e.key: e.value for e in tensor.external_data}
        with (eight / ext["location"]).open("rb") as stream:
            stream.seek(int(ext["offset"]))
            digest = hashlib.sha256(stream.read(int(ext["length"]))).hexdigest()
        assert digest == asset.provenance["tensor_records"][tensor.name]["sha256"]
        checked[tensor.name] = digest
    assert (
        set(checked) == set(asset.provenance["tensor_records"]) and len(checked) == 24
    )
    compiled = {}
    install = WORK / "install"
    runtime_hashes = {
        str(p.relative_to(install)).replace("\\", "/"): sha(p)
        for p in (install / "bin").iterdir()
        if p.suffix in [".dll", ".exe", ".json"]
    }
    sync = json.loads((WORK / "source-sync.json").read_text())
    for name, expected in sync["files"].items():
        if name.startswith(("lib/", "include/", "backend-mlir-compiler/")):
            assert (
                sha(ROOT / name)
                == sha(ROOT / "_local/qwen-qsa/pr-worktree" / name)
                == expected
            ), name
            compiled[name] = expected
    save(
        WORK / "frozen-postrun-audit.json",
        dict(
            state="passed",
            official_shards_unchanged=shards,
            official_metadata_verified=metadata,
            backbone_data_sha256=a["data_sha256"],
            native_graph_sha256=dict(Original=a["onnx_sha256"], Eight=b["onnx_sha256"]),
            selector_tensor_sha256=checked,
            unchanged_native_projections=224,
            compiled_native_source_sha256=compiled,
            installed_runtime_postrun_sha256=runtime_hashes,
            selector_asset=asset.receipt(),
            training_updates=0,
        ),
    )
    print(
        "Post-run frozen official/backbone/selector/source identities passed",
        flush=True,
    )


if __name__ == "__main__":
    main()
