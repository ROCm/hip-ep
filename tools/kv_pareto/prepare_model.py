#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Make a GenAI model folder for HIP EP with FP16, K8V8 or TQ4 KV.

GenAI (with past_present_share_buffer) allocates every attention cache as
[batch, kv_heads, max_length, W], where W = 256 for FP16, 66 for TQ4 or 140 for K8V8
(GenAI 0.19 supports static physical width 140 with HIP-EP custom
configuration; its bits-only formula gives 130). The cache length stays symbolic.
--allocation-mode custom-config pins the physical width and keeps the true
attention head_size=256. This tool:

  1. hard-links the weight files (*.data) and other graphs (*.onnx, e.g. the embedding and
     vision graphs of Qwen3.8-27B) and symlinks the remaining files of the source
     folder into --out. Weights are never copied, but --out must be on the same
     filesystem as --model-dir: GenAI requires the graph inside the model folder and
     ORT rejects external data reached through a symlink that leaves that folder.
  2. writes the chosen ONNX graph (header only, a few hundred KB) into --out with the
     cache length and attention_mask length symbolic, and physical width 66/140/256
     for custom-config mode (symbolic width for provider-options mode),
  3. writes genai_config.json with the AMDGPU (hip-ep) provider, past/present buffer
     sharing and max_length. In custom-config mode it writes HIP-EP config defaults
     kvCacheQuantizationBits=8 + kv_cache_codec=k8v8_g32_planar_v1 for k8v8,
     and gives GenAI profile=hip + config_file. Direct provider-options mode
     needs a codec-aware allocator for k8v8.
     With --embedding-amdgpu the separate embedding graph (Qwen3.8-27B embedding.onnx)
     also runs on AMDGPU, as in PR #1254's GenAI setup; it never gets codec options.

Example:
  python prepare_model.py --model-dir MODEL --onnx model.onnx \
      --variant k8v8 --max-length 131072 --out OUT_DIR
"""

import argparse
import json
import os
from pathlib import Path

import onnx

CODEC_OPTIONS = {"kvCacheQuantizationBits": "8", "kv_cache_codec": "k8v8_g32_planar_v1"}


def kv_names(cfg):
    io = cfg["model"]["decoder"]
    pats = [
        io["inputs"]["past_key_names"],
        io["inputs"]["past_value_names"],
        io["outputs"]["present_key_names"],
        io["outputs"]["present_value_names"],
    ]
    prefixes = [p.split("%d")[0] for p in pats]
    suffixes = [p.split("%d")[1] for p in pats]
    return lambda name: any(
        name.startswith(a) and name.endswith(b) for a, b in zip(prefixes, suffixes)
    )


def relax(model, is_kv, mask_name, cache_width=None):
    changed = []
    for field in ("input", "output", "value_info"):
        for value in getattr(model.graph, field):
            dims = value.type.tensor_type.shape.dim
            if is_kv(value.name) and len(dims) == 4:
                for axis, name in ((2, "kv_cache_length"), (3, "kv_cache_dim")):
                    if axis == 3 and cache_width is not None:
                        dims[axis].dim_value = cache_width
                        changed.append(value.name)
                    elif dims[axis].HasField("dim_value"):
                        dims[axis].dim_param = name
                        changed.append(value.name)
            elif (
                value.name == mask_name
                and len(dims) == 2
                and dims[1].HasField("dim_value")
            ):
                dims[1].dim_param = "total_sequence_length"
                changed.append(value.name)
    return sorted(set(changed))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument(
        "--onnx",
        default=None,
        help="graph file in --model-dir (default: genai_config filename)",
    )
    ap.add_argument("--variant", choices=("fp16", "k8v8", "tq4"), required=True)
    ap.add_argument(
        "--max-length",
        type=int,
        required=True,
        help="cache capacity = prompt + generated tokens",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra AMDGPU provider option (repeatable)",
    )
    ap.add_argument(
        "--embedding-amdgpu",
        action="store_true",
        help="run the model's embedding graph on AMDGPU too (no codec options)",
    )
    ap.add_argument(
        "--allocation-mode",
        choices=("provider-options", "custom-config"),
        default="custom-config",
        help="custom-config uses static physical metadata in GenAI 0.19",
    )
    ap.add_argument(
        "--ep-config",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "etc/morphizen_config.json",
        help="HIP-EP compiler config template for custom-config mode",
    )
    ap.add_argument("--codec-file", type=Path, help="D256 QR codec for tq4")
    ap.add_argument("--chunk-size", type=int, help="Input tokens per prefill call")
    args = ap.parse_args()
    if (args.variant == "tq4") != bool(args.codec_file):
        ap.error("--codec-file is required for tq4 and invalid for other variants")
    if args.codec_file and not args.codec_file.is_file():
        ap.error("codec file does not exist")
    if args.chunk_size is not None and args.chunk_size < 1:
        ap.error("--chunk-size must be positive")
    if args.out.resolve() == args.model_dir.resolve():
        ap.error("use a separate output directory")

    cfg = json.loads((args.model_dir / "genai_config.json").read_text())
    dec = cfg["model"]["decoder"]
    src = args.model_dir / (args.onnx or dec["filename"])
    args.out.mkdir(parents=True, exist_ok=True)
    graph_name = f"model-genai-{args.variant}.onnx"
    graph_path = args.out / graph_name
    for f in args.model_dir.iterdir():
        link = args.out / f.name
        # Skip the decoder graph (rewritten below) and earlier outputs of this tool. Other graphs
        # (e.g. embedding.onnx, vision.onnx of multimodal models) are hard-linked like the weights.
        if (
            f.name in ("genai_config.json", "morphizen_config.json")
            or args.out.resolve().is_relative_to(f.resolve())
            or f.resolve() == src.resolve()
            or f.name.startswith("model-genai-")
            or link.exists()
            or link.is_symlink()
        ):
            continue
        if f.suffix in (".data", ".onnx"):
            try:
                os.link(f.resolve(), link)
            except OSError as error:
                raise SystemExit(
                    f"cannot hard-link {f} into {args.out} ({error}); "
                    "put --out on the same filesystem as --model-dir"
                )
        else:
            link.symlink_to(f.resolve())

    model = onnx.load(src, load_external_data=False)
    physical_width = (
        {"k8v8": 140, "tq4": 66, "fp16": 256}[args.variant]
        if args.allocation_mode == "custom-config"
        else None
    )
    if physical_width is not None and dec["head_size"] != 256:
        raise SystemExit(
            "This custom-config preparation is qualified only for D256 models"
        )
    changed = relax(
        model,
        kv_names(cfg),
        dec["inputs"].get("attention_mask", "attention_mask"),
        physical_width,
    )
    onnx.save(
        model, graph_path
    )  # external data paths are relative: the hard links resolve them

    # Keep any AMDGPU options the source config already has; set only the cache selection.
    session = dec.setdefault("session_options", {})
    provider = {}
    for entry in session.get("provider_options", []):
        for name, options in entry.items():
            if name.lower() in ("amdgpu", "amdgpuexecutionprovider"):
                provider.update(options)
    codec_keys = set(CODEC_OPTIONS) | {"kv_cache_codec_file"}
    for key in codec_keys:
        provider.pop(key, None)
    if args.variant == "k8v8":
        provider.update(CODEC_OPTIONS)
    elif args.variant == "tq4":
        provider.update(
            kvCacheQuantizationBits="4",
            kv_cache_codec="tq4_mse_qr_v1",
            kv_cache_codec_file=str(args.codec_file.resolve()),
        )
    provider.update(kv.split("=", 1) for kv in args.option)
    dec["filename"] = graph_name
    if args.allocation_mode == "custom-config":
        custom = json.loads(args.ep_config.read_text())
        # GenAI reads only direct provider options. HIP-EP merges config defaults,
        # selecting the codec while GenAI allocates the declared physical width.
        defaults = custom.setdefault("provider_options", {})
        for key in codec_keys:
            defaults.pop(key, None)
        defaults.update(
            {key: value for key, value in provider.items() if key in codec_keys}
        )
        custom_path = args.out.resolve() / "morphizen_config.json"
        if custom_path.is_symlink():
            raise SystemExit("refusing to overwrite a linked provider configuration")
        custom_path.write_text(json.dumps(custom, indent=2) + "\n")
        provider = {
            key: value for key, value in provider.items() if key not in codec_keys
        }
        provider.update(profile="hip", config_file=str(custom_path))
    session["provider_options"] = [{"AMDGPU": provider}]
    dec["session_options"]["session.disable_cpu_ep_fallback"] = "1"
    if args.embedding_amdgpu:
        if "embedding" not in cfg["model"]:
            raise SystemExit(
                "--embedding-amdgpu: genai_config.json has no model.embedding section"
            )
        cfg["model"]["embedding"].setdefault("session_options", {})[
            "provider_options"
        ] = [{"AMDGPU": {}}]
    cfg["model"]["context_length"] = max(
        cfg["model"].get("context_length", 0), args.max_length
    )
    if args.chunk_size is not None:
        cfg["search"]["chunk_size"] = args.chunk_size
    cfg["search"].update(
        max_length=args.max_length,
        past_present_share_buffer=True,
        do_sample=False,
        num_beams=1,
    )
    (args.out / "genai_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "graph": str(graph_path),
                "source": str(src),
                "provider_options": provider,
                "embedding_amdgpu": args.embedding_amdgpu,
                "max_length": args.max_length,
                "allocation_mode": args.allocation_mode,
                "physical_cache_width": physical_width,
                "relaxed_values": len(changed),
            }
        )
    )


if __name__ == "__main__":
    main()
