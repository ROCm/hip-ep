"""Compare direct INT4 output with the current prepacked kernel on hardware."""
import argparse
import os
import re
import subprocess
import tempfile
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("direct_exe", type=Path)
parser.add_argument("reference_exe", type=Path)
parser.add_argument("--runtime-q4", type=Path, required=True)
parser.add_argument("--runtime-k", type=Path, required=True)
parser.add_argument("--model", type=Path, help="Qwen ONNX directory for a real gate weight slice")
parser.add_argument("--raw-exe", type=Path, help="also time the row-major direct kernel")
parser.add_argument("--runtime-raw", type=Path, help="artifact directory for --raw-exe")
args = parser.parse_args()
if bool(args.raw_exe) != bool(args.runtime_raw):
    parser.error("--raw-exe and --runtime-raw must be supplied together")
with tempfile.TemporaryDirectory(prefix="npu-q4-verify-") as work:
    if args.model:
        import numpy as np
        import onnx
        model = onnx.load(str(args.model / "text.onnx"), load_external_data=False)
        initializers = {tensor.name: tensor for tensor in model.graph.initializer}
        node = next(node for node in model.graph.node if node.op_type == "MatMulNBits"
                    and node.input[1] in initializers
                    and list(initializers[node.input[1]].dims) == [17408, 40, 64])
        prefix = Path(work) / "model-slice"
        for name, suffix, row_bytes in zip(node.input[1:4], (".q4", ".scale", ".zero"), (2560, 80, 20)):
            tensor = initializers[name]
            external = {entry.key: entry.value for entry in tensor.external_data}
            with (args.model / external["location"]).open("rb") as source:
                source.seek(int(external["offset"]) + 1024 * row_bytes)
                data = source.read(1024 * row_bytes)
            if suffix == ".zero":
                packed = np.frombuffer(data, dtype=np.uint8)
                zeros = np.empty(len(packed) * 2, dtype=np.float16)
                zeros[::2] = packed & 15
                zeros[1::2] = packed >> 4
                data = zeros.tobytes()
            Path(str(prefix) + suffix).write_bytes(data)
    fixtures = ["exact", "asymmetric", "symmetric"]
    if args.model:
        fixtures.append("model")
    for fixture in fixtures:
        environment = os.environ.copy()
        environment.pop("NPU_Q4_WEIGHT_PREFIX", None)
        environment.pop("NPU_Q4_EXACT", None)
        environment.pop("NPU_Q4_SYMMETRIC", None)
        if fixture == "exact":
            environment["NPU_Q4_EXACT"] = "1"
        if fixture == "symmetric":
            environment["NPU_Q4_SYMMETRIC"] = "1"
        if fixture == "model":
            environment["NPU_Q4_WEIGHT_PREFIX"] = str(prefix)
        errors = []
        outputs = []
        arms = [
            ("direct", args.direct_exe, args.runtime_q4, "direct.xclbin", "direct.txt"),
            ("reference", args.reference_exe, args.runtime_k,
             "final_4096xKx1024_128x64x128.xclbin", "insts_4096x5120x1024_128x64x128.txt"),
        ]
        if args.raw_exe:
            arms.append(("row-major", args.raw_exe, args.runtime_raw, "direct.xclbin", "direct.txt"))
        for name, exe, runtime, binary, instructions in arms:
            output = Path(work) / f"{fixture}-{name}.bfp"
            print(f"FIXTURE {fixture} ARM {name}", flush=True)
            result = subprocess.run([str(exe.resolve()), str((runtime / binary).resolve()),
                            str((runtime / instructions).resolve()),
                            "4096", "5120", "1024", "1", "check", str(output)],
                           env=environment, timeout=120, capture_output=True, text=True)
            print(result.stdout, end="", flush=True)
            if result.returncode:
                raise RuntimeError(f"{name} failed with {result.returncode}: {result.stderr}")
            errors.append(float(re.search(r"CHECK rel_fro=([0-9.eE+-]+)", result.stdout)[1]))
            outputs.append(output.read_bytes())
        if fixture == "model":
            if errors[0] > errors[1] + 1e-7:
                raise RuntimeError(f"Model error regressed from {errors[1]} to {errors[0]}")
            print(f"PASS model, direct error {errors[0]}, reference {errors[1]}", flush=True)
            continue
        if outputs[0] != outputs[1]:
            raise RuntimeError(f"{fixture} output differs from the current kernel")
        print(f"PASS {fixture}, {len(outputs[0])} output bytes identical", flush=True)
