#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Apply the experimental Qwen4-35B-A3B GS128 + graph rewrite recipe."""

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from requantize import BLOCK

DATA_FILE = "text_g128.onnx.data"
SOURCE_GRAPHS = {
    "text.onnx": "798986f5f4dc3df1bf46238f04b19b3060529dbacc2bacf6d633e051590fb949",
    "embedding.onnx": "a82dd2aeb113dfc0d3b674ab7497145dcaca8755dc37f0f2564896b727b82082",
}


def replace_weights(graph, manifest, data_path):
    if "bits" in manifest:
        raise ValueError("This recipe expects INT4 weights")
    inits = {t.name: t for t in graph.initializer}
    by_weight = {
        n.input[1 if n.op_type == "MatMulNBits" else 2]: n
        for n in graph.node
        if n.op_type in {"MatMulNBits", "QMoE"}
    }
    blocks, records = manifest["blocks"], manifest["tensors"]
    expected_ops, expected_weights = {}, set()
    for weight, node in by_weight.items():
        if "hyper_connection" in weight:
            continue
        if node.op_type == "MatMulNBits":
            op = weight.rsplit(".", 1)[0]
            expected_weights.update((weight, node.input[2]))
        else:
            op = weight.removesuffix("experts.gate_up_proj.qweight") + "QMoE"
            prefix = weight.removesuffix("gate_up_proj.qweight")
            expected_weights.update(
                f"{prefix}{projection}.{suffix}"
                for projection in ("gate_up_proj", "down_proj")
                for suffix in ("qweight", "scales")
            )
        expected_ops[op] = node
    if set(expected_ops) != blocks.keys() or expected_weights != records.keys():
        raise ValueError(
            "Manifest must cover every non-HC quantized projection in the pinned source graph"
        )
    if set(blocks.values()) != {BLOCK}:
        raise ValueError("Expected group size 128")
    data_size = data_path.stat().st_size
    for name, rec in records.items():
        tensor = inits[name]
        dtype = {"uint8": TensorProto.UINT8, "float16": TensorProto.FLOAT16}[
            rec["dtype"]
        ]
        dims, offset, length = rec["dims"], rec["offset"], rec["length"]
        if (
            dtype != tensor.data_type
            or any(d <= 0 for d in dims)
            or math.prod(dims) * np.dtype(rec["dtype"]).itemsize != length
            or not 0 <= offset < offset + length <= data_size
        ):
            raise ValueError(f"Bad external tensor record: {name}")
        tensor.dims[:] = dims
        tensor.ClearField("raw_data")
        tensor.ClearField("external_data")
        tensor.data_location = TensorProto.EXTERNAL
        for key, value in (
            ("location", DATA_FILE),
            ("offset", str(offset)),
            ("length", str(length)),
        ):
            entry = tensor.external_data.add()
            entry.key, entry.value = key, value
    for op, node in expected_ops.items():
        next(a for a in node.attribute if a.name == "block_size").i = blocks[op]


def constant(graph, name):
    for tensor in graph.initializer:
        if tensor.name == name:
            return numpy_helper.to_array(tensor)
    node = next(n for n in graph.node if name in n.output and n.op_type == "Constant")
    return numpy_helper.to_array(next(a.t for a in node.attribute if a.name == "value"))


def external_range(tensor):
    info = {entry.key: entry.value for entry in tensor.external_data}
    location = info["location"]
    if location not in {"text.onnx.data", DATA_FILE, "embedding.onnx.data"}:
        raise ValueError(f"Unexpected data file for {tensor.name}: {location}")
    return location, int(info.get("offset", 0)), int(info["length"])


def quantize_ab(graph, source):
    inits = {t.name: t for t in graph.initializer}
    projections = [
        n
        for n in graph.node
        if n.op_type == "MatMul" and n.name.endswith("/linear_attn/a_b_proj/MatMul")
    ]
    if not projections:
        raise ValueError("Expected GDN a_b_proj MatMul nodes")
    for matmul in projections:
        (split,) = [n for n in graph.node if matmul.output[0] in n.input]
        if split.op_type != "Split":
            raise ValueError("Expected a_b_proj MatMul followed by Split")
        tensor = inits[matmul.input[1]]
        location, start, length = external_range(tensor)
        with (source / location).open("rb") as stream:
            stream.seek(start)
            weights = (
                np.frombuffer(stream.read(length), dtype="<f2")
                .reshape(tensor.dims)
                .astype(np.float32)
            )
        sizes = constant(graph, split.input[1]).tolist()
        if sum(sizes) != weights.shape[1] or len(sizes) != len(split.output):
            raise ValueError("a_b_proj Split does not describe the weight columns")
        base = matmul.name.rsplit("/", 1)[0]
        index = list(graph.node).index(matmul)
        graph.node.remove(matmul)
        graph.node.remove(split)
        offset = 0
        for i, size in enumerate(sizes):
            part = f"{base}/part{i}"
            blocks = (
                weights[:, offset : offset + size].T.copy().reshape(size, -1, BLOCK)
            )
            scale = (np.abs(blocks).max(axis=2) / 7.0).astype(np.float16)
            divisor = scale.astype(np.float32)[..., None]
            ratio = np.divide(
                blocks, divisor, out=np.zeros_like(blocks), where=divisor > 0
            )
            codes = np.clip(np.rint(ratio) + 8, 0, 15).astype(np.uint8)
            packed = codes[..., ::2] | (codes[..., 1::2] << 4)
            names = [f"{part}.weight_Q4", f"{part}.weight_scales"]
            graph.initializer.extend(
                [
                    numpy_helper.from_array(packed, names[0]),
                    numpy_helper.from_array(scale, names[1]),
                ]
            )
            graph.node.insert(
                index + i,
                helper.make_node(
                    "MatMulNBits",
                    [matmul.input[0], *names],
                    [split.output[i]],
                    name=f"{part}/MatMul_Q4",
                    domain="com.microsoft",
                    K=weights.shape[0],
                    N=size,
                    bits=4,
                    block_size=BLOCK,
                    accuracy_level=4,
                ),
            )
            offset += size
        if not any(tensor.name in node.input for node in graph.node):
            graph.initializer.remove(tensor)


def rewrite_padding(graph):
    (slice_node,) = [
        n
        for n in graph.node
        if n.op_type == "Slice" and n.name.endswith("EngramGate/padding/Slice")
    ]
    data, start, end = slice_node.input[:3]
    (end_add,) = [n for n in graph.node if end in n.output]
    if end_add.op_type != "Add" or start not in end_add.input:
        raise ValueError("Expected padding Slice end = start + length")
    (length,) = [x for x in end_add.input if x != start]
    if constant(graph, slice_node.input[3]).tolist() != [1] or (
        len(slice_node.input) > 4
        and slice_node.input[4]
        and constant(graph, slice_node.input[4]).tolist() != [1]
    ):
        raise ValueError("Expected a unit-stride Slice of axis 1")
    prefix = slice_node.name.rsplit("/", 1)[0] + "/gather"
    zero, one = prefix + "/zero", prefix + "/one"
    graph.initializer.extend(
        [
            numpy_helper.from_array(np.array(0, np.int64), zero),
            numpy_helper.from_array(np.array(1, np.int64), one),
        ]
    )
    size, steps, ids = (f"{prefix}/{name}" for name in ("len", "range", "idx"))
    nodes = [
        helper.make_node("Squeeze", [length], [size], name=size),
        helper.make_node("Range", [zero, size, one], [steps], name=steps),
        helper.make_node("Add", [steps, start], [ids], name=ids),
        helper.make_node(
            "Gather", [data, ids], list(slice_node.output), name=prefix, axis=1
        ),
    ]
    index = list(graph.node).index(slice_node)
    graph.node.remove(slice_node)
    for i, node in enumerate(nodes):
        graph.node.insert(index + i, node)
    if not any(end in node.input for node in graph.node):
        graph.node.remove(end_add)


def rewrite_embedding(graph):
    ops = {n.op_type: n for n in graph.node}
    embedding, mask = ops["Gather"].output[0], ops["Or"].output[0]
    scatter = ops["ScatterND"]
    features, (output,) = scatter.input[2], scatter.output
    feature_type = next(v for v in graph.input if v.name == features).type.tensor_type
    if feature_type.elem_type != TensorProto.FLOAT16:
        raise ValueError("Expected FP16 image features")
    prefix = "/model/merge_embeddings_static/"
    for name, value in {
        "flat": np.array([-1], dtype=np.int64),
        "axis0": np.array(0, dtype=np.int64),
        "one": np.array(1, dtype=np.int64),
        "first": np.array([0], dtype=np.int64),
        "zero_row": np.zeros(
            (1, feature_type.shape.dim[1].dim_value), dtype=np.float16
        ),
        "last_axis": np.array([-1], dtype=np.int64),
    }.items():
        graph.initializer.append(numpy_helper.from_array(value, prefix + name))

    def add(op, inputs, name, **attrs):
        names = [prefix + x[1:] if x.startswith("@") else x for x in inputs]
        result = output if name == "merge" else prefix + name
        graph.node.append(
            helper.make_node(op, names, [result], name=prefix + name, **attrs)
        )

    for op in ("NonZero", "Transpose", "ScatterND"):
        graph.node.remove(ops[op])
    add("Reshape", [mask, "@flat"], "mask_flat")
    add("Cast", ["@mask_flat"], "mask_i64", to=TensorProto.INT64)
    add("CumSum", ["@mask_i64", "@axis0"], "count")
    add("Sub", ["@count", "@one"], "row")
    add("Shape", [features], "feat_shape")
    add("Gather", ["@feat_shape", "@first"], "num_rows", axis=0)
    add("Where", ["@mask_flat", "@row", "@num_rows"], "select")
    add("Concat", [features, "@zero_row"], "padded", axis=0)
    add("Gather", ["@padded", "@select"], "picked", axis=0)
    add("Shape", [embedding], "emb_shape")
    add("Reshape", ["@picked", "@emb_shape"], "picked_3d")
    add("Unsqueeze", [mask, "@last_axis"], "mask_3d")
    add("Where", ["@mask_3d", "@picked_3d", embedding], "merge")


def link_or_copy(source, destination):
    if source.stat().st_size > 64 << 20:
        try:
            os.link(source.resolve(), destination)
            return
        except OSError:
            pass
    shutil.copy2(source, destination)


def check_graph(model, stage):
    # Treat external tensors as typed inputs for the structural check. ONNX's
    # file checker rejects multiply hard-linked data files even when local and
    # explicitly supplied by the user. Check the backing file ranges separately.
    checked = onnx.ModelProto()
    checked.CopyFrom(model)
    graph = checked.graph
    # The pinned decoder exports this ORT-specific op in the default domain.
    # Treat it as opaque for vanilla ONNX validation without changing the model.
    for node in graph.node:
        if not node.domain and node.op_type == "SimplifiedLayerNormalization":
            node.domain = "com.microsoft"
    sizes = {}
    for tensor in list(graph.initializer):
        if tensor.data_location != TensorProto.EXTERNAL:
            continue
        location, offset, length = external_range(tensor)
        if location not in sizes:
            sizes[location] = (stage / location).stat().st_size
        if not 0 <= offset < offset + length <= sizes[location]:
            raise ValueError(f"Bad external data range for {tensor.name}")
        graph.input.append(
            helper.make_tensor_value_info(tensor.name, tensor.data_type, tensor.dims)
        )
        graph.initializer.remove(tensor)
    onnx.checker.check_model(checked)


def build(source, manifest_path, data, output):
    for filename, digest in SOURCE_GRAPHS.items():
        if hashlib.sha256((source / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unsupported source graph revision: {filename}")
    model = onnx.load(source / "text.onnx", load_external_data=False)
    embedding = onnx.load(source / "embedding.onnx", load_external_data=False)
    replace_weights(
        model.graph, json.loads(manifest_path.read_text(encoding="utf-8")), data
    )
    quantize_ab(model.graph, source)
    rewrite_padding(model.graph)
    rewrite_embedding(embedding.graph)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "model"
        stage.mkdir()
        for file in source.iterdir():
            if file.is_file() and file.name not in {
                *SOURCE_GRAPHS,
                DATA_FILE,
                ".gitattributes",
                "README.md",
            }:
                link_or_copy(file, stage / file.name)
        link_or_copy(data, stage / DATA_FILE)
        check_graph(model, stage)
        check_graph(embedding, stage)
        onnx.save(model, stage / "text.onnx")
        onnx.save(embedding, stage / "embedding.onnx")
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local AMD GS32 ONNX snapshot")
    parser.add_argument(
        "weights", type=Path, help="Output directory from requantize.py"
    )
    parser.add_argument("output", type=Path, help="New directory for the ONNX variant")
    parser.add_argument(
        "--manifest", type=Path, help="Use an existing GS128 manifest instead"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    build(
        args.source,
        args.manifest or (args.weights / "manifest.json"),
        args.weights / DATA_FILE,
        args.output,
    )


if __name__ == "__main__":
    main()
