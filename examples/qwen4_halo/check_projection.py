#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Run Qwen4's FP16 layer-0 attention projection on a selected HIP adapter."""

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

from probe import adapters


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bin", "model", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--pci", help=argparse.SUPPRESS)
    args = p.parse_args()
    args.bin, args.model, args.output = (
        v.resolve() for v in (args.bin, args.model, args.output)
    )
    os.environ["PATH"] = str(args.bin) + os.pathsep + os.environ["PATH"]
    with os.add_dll_directory(str(args.bin)):
        devices = adapters(args.bin)
        (gpu,) = [g for g in devices if args.adapter in g["name"]]
        if not args.pci:
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--model",
                    str(args.model),
                    "--bin",
                    str(args.bin),
                    "--output",
                    str(args.output),
                    "--adapter",
                    args.adapter,
                    "--pci",
                    gpu["pci"],
                ],
                env=dict(os.environ, HIP_VISIBLE_DEVICES=str(gpu["ordinal"])),
                check=True,
            )
            return
        if len(devices) != 1 or gpu["pci"] != args.pci:
            raise RuntimeError(f"Unexpected visible adapters {devices}")
        import numpy as np
        import onnx
        from onnx import helper, numpy_helper
        import onnxruntime as ort
        from decoder import Device

        model = onnx.load(args.model / "text.onnx", load_external_data=False)
        (node,) = [
            n
            for n in model.graph.node
            if n.name == "/model/layers.0/linear_attn/a_b_proj/MatMul"
        ]
        weight = copy.deepcopy(
            next(w for w in model.graph.initializer if w.name == node.input[1])
        )
        onnx.external_data_helper.load_external_data_for_tensor(weight, str(args.model))
        weight.ClearField("external_data")
        weight.data_location = onnx.TensorProto.DEFAULT
        array = numpy_helper.to_array(weight).astype(np.float32)
        specs = {v.name: v for v in model.graph.value_info}
        graph = helper.make_graph(
            [node],
            "qwen4_projection",
            [specs[node.input[0]]],
            [specs[node.output[0]]],
            [weight],
        )
        model = helper.make_model(
            graph, opset_imports=model.opset_import, ir_version=model.ir_version
        )
        dev = Device(args.bin, gpu["name"])
        opts = ort.SessionOptions()
        opts.add_provider_for_devices([dev.adapter], {"profile": "hip"})
        opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        session = ort.InferenceSession(model.SerializeToString(), sess_options=opts)
        report = dict(gpu=gpu, node=node.name, relative_l2_error={})
        for length in (1, 32):
            values = (
                np.random.default_rng(395)
                .normal(0, 0.125, (1, length, array.shape[0]))
                .astype(np.float16)
            )
            expected = values.astype(np.float32) @ array
            result = dev.host(dev.run(session, {node.input[0]: values})[node.output[0]])
            err = float(
                np.linalg.norm(result.astype(np.float32) - expected)
                / np.linalg.norm(expected)
            )
            report["relative_l2_error"][length] = err
            if not np.isfinite(err) or err > 0.01:
                raise ValueError(
                    f"{gpu['name']} failed the {length}-token FP16 projection, relative error {err}"
                )
        args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
