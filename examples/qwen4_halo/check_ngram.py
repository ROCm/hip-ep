#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Run the export's NGramHashMapping across a prefill/decode boundary on two GPUs."""

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

from probe import adapters


def extract(model, data):
    import onnx
    from onnx import helper, TensorProto

    source = onnx.load(str(model / "engram.onnx"), load_external_data=False)
    (node,) = [n for n in source.graph.node if n.op_type == "NGramHashMapping"]
    initializers = []
    for item in source.graph.initializer:
        if item.name not in node.input:
            continue
        tensor = copy.deepcopy(item)
        external = {e.key: e.value for e in item.external_data}
        data.seek(int(external["offset"]))
        tensor.raw_data = data.read(int(external["length"]))
        if len(tensor.raw_data) != int(external["length"]):
            raise ValueError(f"Missing initializer {item.name}")
        tensor.ClearField("external_data")
        tensor.data_location = TensorProto.DEFAULT
        initializers.append(tensor)
    # Look up the type from the original graph's value_info.
    info = {v.name: v for v in [*source.graph.value_info, *source.graph.output]}
    graph = helper.make_graph(
        [node],
        "Qwen4_NGramHashMapping",
        list(source.graph.input),
        [info[name] for name in node.output],
        initializers,
    )
    return helper.make_model(
        graph, opset_imports=list(source.opset_import), ir_version=source.ir_version
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument(
        "--engram-data",
        type=Path,
        required=True,
        help="original data file or its first 292 bytes",
    )
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--worker", choices=["prefill", "decode"])
    ap.add_argument("--pci")
    args = ap.parse_args()
    args.bin, args.model, args.engram_data, args.output = [
        p.resolve() for p in (args.bin, args.model, args.engram_data, args.output)
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["PATH"] = str(args.bin) + os.pathsep + os.environ["PATH"]
    with os.add_dll_directory(str(args.bin)):
        visible = adapters(args.bin)
        if not args.worker:
            for role, match in (("prefill", "9070 XT"), ("decode", "8060S")):
                (gpu,) = [g for g in visible if match in g["name"]]
                subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--worker",
                        role,
                        "--pci",
                        gpu["pci"],
                        "--bin",
                        str(args.bin),
                        "--model",
                        str(args.model),
                        "--engram-data",
                        str(args.engram_data),
                        "--output",
                        str(args.output),
                    ],
                    check=True,
                    cwd=args.output,
                    env=dict(os.environ, HIP_VISIBLE_DEVICES=str(gpu["ordinal"])),
                )
            return
        import numpy as np
        import onnxruntime as ort
        from decoder import Device
        from tokenizers import Tokenizer

        assert len(visible) == 1 and visible[0]["pci"] == args.pci
        dev = Device(args.bin, visible[0]["name"])
        with args.engram_data.open("rb") as data:
            graph = extract(args.model, data)
        opts = ort.SessionOptions()
        opts.add_provider_for_devices([dev.adapter], {"profile": "hip"})
        opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        opts.enable_profiling = True
        opts.profile_file_prefix = str(args.output / args.worker)
        session = ort.InferenceSession(graph.SerializeToString(), sess_options=opts)
        ids = (
            Tokenizer.from_file(str(args.model / "tokenizer.json"))
            .encode(
                "How does a thermometer measure temperature?", add_special_tokens=False
            )
            .ids
        )
        pad = json.loads((args.model / "genai_config.json").read_text())["model"][
            "decoder"
        ]["ple_token_pad_id"]
        empty = np.full((1, 2), pad, np.int64)

        def run(tokens, history):
            out = dev.run(
                session,
                {
                    "input_ids": np.array([tokens], np.int64),
                    "past.1.ple_tokens": history,
                },
            )
            return [dev.host(out[v.name]) for v in session.get_outputs()]

        if args.worker == "prefill":
            _, history = run(ids[:-1], empty)
            np.save(args.output / "history.npy", history, allow_pickle=False)
        else:
            ref_hash, ref_state = run(ids, empty)
            result, history = run(
                ids[-1:], np.load(args.output / "history.npy", allow_pickle=False)
            )
            np.testing.assert_array_equal(ref_hash[:, -1:], result)
            np.testing.assert_array_equal(ref_state, history)
            without_history, _ = run(ids[-1:], empty)
            if np.array_equal(without_history, result):
                raise AssertionError("Test did not exercise the transferred history")
        profile = Path(session.end_profiling())
        events = json.loads(profile.read_text())
        if not any(e.get("args", {}).get("provider") == dev.provider for e in events):
            raise ValueError("No GPU provider execution in trace")
        report = dict(
            stage=args.worker,
            adapter=visible[0],
            tokens=len(ids) - 1 if args.worker == "prefill" else 1,
            profile=str(profile),
            operator="NGramHashMapping",
        )
        if args.worker == "decode":
            report.update(matches_uninterrupted=True, reset_history_changes_output=True)
        (args.output / (args.worker + ".json")).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
