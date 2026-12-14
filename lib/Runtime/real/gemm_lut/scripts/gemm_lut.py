#!/usr/bin/env python3

#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Maintain wrap_gemm's offline hipBLASLt LUT (see ../README.md).

    collect    HIPDNN_EP_DEBUG=1 logs of model runs -> problem inventory
    extract    ONNX graphs -> problem inventory, for models that cannot be run
    measure    run gemm-lut-sweep over the inventory -> sweep results
    picks      the solutions wrap_gemm picks in hip-ep sessions -> logs
    finalists  sweep results (+ picks) -> the inventory with each problem's finalists
    build      sweep results (of a run over the finalists) -> lut/<arch>.json
    check      validate lut/<arch>.json as lib/Runtime/CMakeLists.txt reads it,
               and with --sdk, whether each table applies to that SDK
    libhash    record the Tensile library hash of an SDK in lut/<arch>.json
    summary    markdown summary of a table, for the CI's pull request

The inventory (shapes/*.csv) lists one wrap_gemm problem per row, keyed like
wrap_gemm's algo cache: m, n, k, trans_a, trans_b, type, bias (the fused
bias epilogue), plus the models that issue it.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LUT_DIR = HERE.parent / "lut"
SCHEMA_VERSION = 1
# check --sdk exit status for a stale table; an invalid table exits 1.
STALE_EXIT = 3

# wrap_gemm typeCode (gemm.cpp) <-> inventory / LUT type names.
TYPE_CODES = {"f16": 0, "f32": 1, "f64": 2, "bf16": 3}
TYPE_NAMES = {v: k for k, v in TYPE_CODES.items()}
# ONNX TensorProto element types wrap_gemm can be handed. BFLOAT16 is left
# out: the importer maps it to f32, so a bf16 Gemm never compiles.
ONNX_TYPES = {1: "f32", 10: "f16", 11: "f64"}

KEY_FIELDS = ("m", "n", "k", "trans_a", "trans_b", "type", "bias")
INVENTORY_FIELDS = KEY_FIELDS + ("models",)


def bias_epilogue(has_c, beta, c_dim0, c_dim1, n, type_name):
    """wrap_gemm's use_bias_epilogue: a [N] / [1, N] C added with beta 1."""
    return (
        has_c
        and beta == 1.0
        and c_dim0 == 1
        and c_dim1 == n
        and type_name in ("f16", "f32", "bf16")
    )


# ---------------------------------------------------------------------------
# Inventory
# ---------------------------------------------------------------------------


def key_tuple(row):
    return tuple(row[f] if f == "type" else int(row[f]) for f in KEY_FIELDS)


def read_inventory(path):
    inv = {}
    if path and Path(path).exists():
        with open(path, newline="") as f:
            for row in csv.DictReader(line for line in f if not line.startswith("#")):
                inv[key_tuple(row)] = set(filter(None, row["models"].split(";")))
    return inv


def write_inventory(path, inv):
    def order(key):
        m, n, k, ta, tb, t, bias = key
        return (t, bias, ta, tb, n, k, m)

    with open(path, "w", newline="") as f:
        f.write(
            "# wrap_gemm problems for the offline LUT; see lib/Runtime/real/gemm_lut/README.md.\n"
        )
        w = csv.writer(f, lineterminator="\n")
        w.writerow(INVENTORY_FIELDS)
        for key in sorted(inv, key=order):
            w.writerow(list(key) + [";".join(sorted(inv[key]))])


def merge(inv, keys, model):
    added = 0
    for key in keys:
        if key not in inv:
            inv[key] = set()
            added += 1
        inv[key].add(model)
    return added


def print_keys(keys, label):
    print(f"{label}: {len(keys)} problems")
    for key in sorted(keys, key=lambda k: (k[5], k[6], k[3], k[4], k[1], k[2], k[0])):
        m, n, k, ta, tb, t, bias = key
        print(f"  M={m:<6} N={n:<6} K={k:<6} transA={ta} transB={tb} {t} bias={bias}")


# ---------------------------------------------------------------------------
# collect: HIPDNN_EP_DEBUG=1 logs
# ---------------------------------------------------------------------------

WRAP_GEMM_RE = re.compile(
    r"wrap_gemm: M=(\d+), N=(\d+), K=(\d+), transA=(\d+), transB=(\d+), alpha=([-\d.e+]+), "
    r"beta=([-\d.e+]+), typeCode=(\d+), C=(\S+), cDim0=(\d+), cDim1=(\d+)"
)


CACHED_RE = re.compile(
    r"wrap_gemm: cached algo for M=(\d+) N=(\d+) K=(\d+) transA=(\d+) transB=(\d+) \(ws=\d+, solution=(-?\d+)\)"
)


def key_from_line(line):
    """The key of a `[REAL] wrap_gemm: M=...` debug line, else None."""
    mt = WRAP_GEMM_RE.search(line)
    if not mt:
        return None
    m, n, k, ta, tb = (int(mt.group(i)) for i in range(1, 6))
    beta = float(mt.group(7))
    type_name = TYPE_NAMES.get(int(mt.group(8)))
    if type_name is None:
        return None
    c = mt.group(9).rstrip(",")
    has_c = not (re.fullmatch(r"(0x)?0+", c) or c in ("(nil)", "nil"))
    bias = bias_epilogue(
        has_c, beta, int(mt.group(10)), int(mt.group(11)), n, type_name
    )
    return (m, n, k, ta, tb, type_name, int(bias))


def counts_from_log(path):
    """{key: wrap_gemm calls} of a HIPDNN_EP_DEBUG=1 log."""
    counts = Counter()
    with open(path, errors="replace") as f:
        for line in f:
            key = key_from_line(line)
            if key:
                counts[key] += 1
    return counts


def picks_from_log(path):
    """{key: solutions} wrap_gemm selected in a HIPDNN_EP_DEBUG=1 log: each `cached algo` line
    belongs to the call logged before it."""
    picks, last = defaultdict(set), None
    with open(path, errors="replace") as f:
        for line in f:
            key = key_from_line(line)
            if key:
                last = key
                continue
            mt = CACHED_RE.search(line)
            if (
                mt
                and last
                and tuple(int(x) for x in mt.groups()[:5]) == last[:5]
                and int(mt.group(6)) >= 0
            ):
                picks[last].add(int(mt.group(6)))
    return picks


def keys_from_log(path):
    return set(counts_from_log(path))


def cmd_collect(args):
    keys = set()
    for log in args.log:
        keys |= keys_from_log(log)
    print_keys(keys, f"{args.model} (from {len(args.log)} log(s))")
    if args.shapes:
        inv = read_inventory(args.shapes)
        added = merge(inv, keys, args.model)
        write_inventory(args.shapes, inv)
        print(f"{args.shapes}: {added} new, {len(inv)} total")


# ---------------------------------------------------------------------------
# extract: ONNX graphs
# ---------------------------------------------------------------------------


class GraphShapes:
    """Element types and dims (int, dim_param string or None) of a graph's values, as ONNX
    Runtime sees them when it loads the model: saved value_info plus ONNX shape inference.
    Data propagation stands in for ONNX Runtime's own, which resolves exported
    Shape -> Gather -> Concat -> Reshape chains to static dims.
    """

    def __init__(self, model):
        import onnx

        try:
            inferred = onnx.shape_inference.infer_shapes(
                model, strict_mode=False, data_prop=True
            )
        except (
            Exception
        ) as e:  # contrib ops or a >2 GB proto: keep the saved value_info
            print(
                f"  shape inference skipped ({type(e).__name__}); using saved value_info"
            )
            inferred = model
        self.info = {}
        g = inferred.graph
        for vi in list(g.input) + list(g.output) + list(g.value_info):
            t = vi.type.tensor_type
            dims = None
            if t.HasField("shape"):
                dims = [
                    d.dim_value
                    if d.HasField("dim_value")
                    else (d.dim_param if d.HasField("dim_param") else None)
                    for d in t.shape.dim
                ]
            self.info[vi.name] = (t.elem_type, dims)
        for init in model.graph.initializer:
            self.info[init.name] = (init.data_type, list(init.dims))
        for node in model.graph.node:
            if node.op_type == "Constant":
                for a in node.attribute:
                    if a.name == "value":
                        self.info[node.output[0]] = (a.t.data_type, list(a.t.dims))

    def type(self, name):
        return self.info.get(name, (0, None))[0]

    def dims(self, name):
        return self.info.get(name, (0, None))[1]


def is_static(dims):
    return dims is not None and all(isinstance(d, int) and d > 0 for d in dims)


def same_dim(a, b):
    """TensorShapeProto dimension equality: both values equal, or both params equal."""
    return a is not None and b is not None and a == b


def resolve(dim, overrides):
    if isinstance(dim, int) and dim > 0:
        return dim
    if isinstance(dim, str) and dim in overrides:
        return overrides[dim]
    return None


def gemm_attrs(node):
    attrs = {"alpha": 1.0, "beta": 1.0, "transA": 0, "transB": 0}
    for a in node.attribute:
        if a.name in ("alpha", "beta"):
            attrs[a.name] = a.f
        elif a.name in ("transA", "transB"):
            attrs[a.name] = a.i
    return attrs


def extract_keys(model_path, overrides):
    counts, unresolved = extract_counts(model_path, overrides)
    return set(counts), unresolved


def extract_counts(model_path, overrides):
    """{key: Gemm nodes} of the wrap_gemm problems a model issues: its Gemm nodes plus the MatMul + Add pairs ONNX
    Runtime's level-1 MatMulAddFusion (onnxruntime/core/optimizer/matmul_add_fusion.cc, 1.31)
    rewrites to Gemm before the graph reaches the execution provider. `overrides` gives values
    for symbolic dims, used only to size the problem: like ONNX Runtime, the fusion decision sees
    the graph's own shapes, so a symbolic dim still blocks fusing an N-D MatMul.
    """
    import onnx

    model = onnx.load(model_path, load_external_data=False)
    shapes = GraphShapes(model)
    g = model.graph
    producer = {o: n for n in g.node for o in n.output}
    consumers = defaultdict(list)  # value -> one entry per (node, input slot) edge
    for n in g.node:
        for name in n.input:
            if name:
                consumers[name].append(n)
    graph_outputs = {o.name for o in g.output}
    keys, unresolved = Counter(), []

    def add_key(m, n, k, ta, tb, type_name, has_c, beta, c_dims, where):
        if None in (m, n, k):
            unresolved.append(where)
            return
        c_dim0, c_dim1 = 1, 1
        if has_c and c_dims is not None:
            if len(c_dims) == 1:
                c_dim0, c_dim1 = 1, resolve(c_dims[0], overrides)
            elif len(c_dims) == 2:
                c_dim0, c_dim1 = (
                    resolve(c_dims[0], overrides),
                    resolve(c_dims[1], overrides),
                )
        bias = bias_epilogue(has_c, beta, c_dim0, c_dim1, n, type_name)
        keys[(m, n, k, ta, tb, type_name, int(bias))] += 1

    # Level-1 MatMulAddFusion keeps the Q/K/V and output projections of a post-LN attention
    # block apart for AttentionFusion (its AttentionPatternCache), for N-D MatMuls only.
    attn_ln, attn_add = set(), set()

    def attention_pattern(matmul, add):
        parent = producer.get(matmul.input[0])
        if (parent is not None and id(parent) in attn_ln) or id(add) in attn_add:
            return True
        if parent is None or parent.op_type != "LayerNormalization":
            return False
        edges = [c for o in parent.output if o for c in consumers.get(o, [])]
        adds = [c for c in edges if c.op_type == "Add"]
        n_mm = sum(c.op_type == "MatMul" for c in edges)
        n_shape = sum(c.op_type == "Shape" for c in edges)
        if len(adds) == 1 and n_mm == 3 and n_shape == len(edges) - 4:
            ln_add = adds[0]
            other = (
                ln_add.input[1]
                if ln_add.input[0] == parent.output[0]
                else ln_add.input[0]
            )
            attn_add_node = producer.get(other)
            if attn_add_node is not None and attn_add_node.op_type == "Add":
                attn_ln.add(id(parent))
                attn_add.add(id(attn_add_node))
                return True
        return False

    for node in g.node:
        if node.op_type == "Gemm" and node.domain in ("", "ai.onnx"):
            type_name = ONNX_TYPES.get(shapes.type(node.input[0]))
            a, b = shapes.dims(node.input[0]), shapes.dims(node.input[1])
            if (
                type_name is None
                or a is None
                or b is None
                or len(a) != 2
                or len(b) != 2
            ):
                continue
            at = gemm_attrs(node)
            ta, tb = at["transA"], at["transB"]
            m = resolve(a[1] if ta else a[0], overrides)
            k = resolve(a[0] if ta else a[1], overrides)
            n = resolve(b[0] if tb else b[1], overrides)
            has_c = len(node.input) > 2 and bool(node.input[2])
            c_dims = shapes.dims(node.input[2]) if has_c else None
            add_key(m, n, k, ta, tb, type_name, has_c, at["beta"], c_dims, node.name)
            continue

        if node.op_type != "MatMul" or node.domain not in ("", "ai.onnx"):
            continue
        out = node.output[0]
        edges = consumers.get(out, [])
        if len(edges) != 1 or out in graph_outputs:
            continue
        add = edges[0]
        if add.op_type != "Add" or add.domain not in ("", "ai.onnx"):
            continue
        if shapes.type(node.input[0]) != shapes.type(add.input[0]):
            continue
        type_name = ONNX_TYPES.get(shapes.type(node.input[0]))
        a, b = shapes.dims(node.input[0]), shapes.dims(node.input[1])
        if type_name is None or a is None or b is None or len(b) != 2:
            continue
        need_reshape = len(a) != 2
        if need_reshape:
            if attention_pattern(node, add):
                continue
            if (
                not is_static(a)
                or not isinstance(b[0], int)
                or not isinstance(b[1], int)
            ):
                continue
        bias_name = add.input[1] if add.input[0] == out else add.input[0]
        c = shapes.dims(bias_name)
        if c is None:
            continue
        valid = (
            (len(c) == 1 and same_dim(c[0], b[1]))
            or (not need_reshape and len(c) == 2 and c[0] == 1 and same_dim(c[1], b[1]))
            or (
                not need_reshape
                and len(c) == 2
                and same_dim(c[0], a[0])
                and (c[1] == 1 or same_dim(c[1], b[1]))
            )
        )
        if not valid:
            continue
        if need_reshape:
            m = math.prod(a[:-1])
        else:
            m = resolve(a[0], overrides)
        add_key(
            m,
            resolve(b[1], overrides),
            resolve(b[0], overrides),
            0,
            0,
            type_name,
            True,
            1.0,
            c,
            node.name,
        )

    return keys, unresolved


def parse_dims(items):
    out = {}
    for item in items or []:
        name, _, value = item.partition("=")
        out[name] = int(value)
    return out


def cmd_extract(args):
    overrides = parse_dims(args.dim)
    keys = set()
    for path in args.onnx:
        k, unresolved = extract_keys(path, overrides)
        print_keys(k, f"{path}")
        if unresolved:
            print(
                f"  {len(unresolved)} Gemm(s) with a symbolic dim not given by --dim, e.g. {unresolved[0]}"
            )
        keys |= k
    if args.shapes:
        inv = read_inventory(args.shapes)
        added = merge(inv, keys, args.model)
        write_inventory(args.shapes, inv)
        print(f"{args.shapes}: {added} new, {len(inv)} total")


# ---------------------------------------------------------------------------
# picks: wrap_gemm's own selection inside hip-ep
# ---------------------------------------------------------------------------


def probe_model(key, rng):
    """One wrap_gemm problem as a model: x[1] -> A = A0 + x -> Gemm(A, W[, C]) -> Slice
    [0:1, 0:1]. The input keeps ONNX Runtime from folding the Gemm into a constant."""
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    m, n, k, ta, tb, t, bias = key
    np_type = {"f16": np.float16, "f32": np.float32, "f64": np.float64}[t]
    elem = {
        "f16": TensorProto.FLOAT16,
        "f32": TensorProto.FLOAT,
        "f64": TensorProto.DOUBLE,
    }[t]
    inits = [
        numpy_helper.from_array(
            rng.uniform(-1, 1, (k, m) if ta else (m, k)).astype(np_type), "a0"
        ),
        numpy_helper.from_array(
            rng.uniform(-1, 1, (n, k) if tb else (k, n)).astype(np_type), "w"
        ),
        numpy_helper.from_array(np.array([0, 0], np.int64), "starts"),
        numpy_helper.from_array(np.array([1, 1], np.int64), "ends"),
    ]
    gemm_inputs = ["a", "w"]
    if bias:
        inits.append(
            numpy_helper.from_array(rng.uniform(-1, 1, (n,)).astype(np_type), "c")
        )
        gemm_inputs.append("c")
    nodes = [
        helper.make_node("Add", ["a0", "x"], ["a"]),
        helper.make_node("Gemm", gemm_inputs, ["g"], transA=ta, transB=tb),
        helper.make_node("Slice", ["g", "starts", "ends"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "gemm_lut_probe",
        [helper.make_tensor_value_info("x", elem, [1])],
        [helper.make_tensor_value_info("y", elem, [1, 1])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    return model


def cmd_picks_one(args):
    """One hip-ep process: run every inventory problem once, so wrap_gemm selects its algo
    and the HIPDNN_EP_DEBUG=1 log names the solution."""
    import ctypes
    import tempfile

    dll_dirs = []  # closing a handle drops its directory from the search path
    for d in dict.fromkeys([args.rocm_bin or args.ep_dir, args.ep_dir]):
        dll_dirs.append(os.add_dll_directory(d))
        os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    # The onnxruntime.dll hip-ep was built against, when it ships next to it, ahead of
    # the copy in the wheel.
    if os.path.exists(os.path.join(args.ep_dir, "onnxruntime.dll")):
        ctypes.CDLL(os.path.join(args.ep_dir, "onnxruntime.dll"))
    import numpy as np
    import onnx
    import onnxruntime as ort

    ort.register_execution_provider_library(
        "hipgpu", os.path.join(args.ep_dir, "hipgpu.dll")
    )
    device = next(d for d in ort.get_ep_devices() if d.ep_name == "hipgpu")
    rng = np.random.default_rng(args.seed)
    np_types = {"f16": np.float16, "f32": np.float32, "f64": np.float64}
    tmp = tempfile.mkdtemp()
    for i, key in enumerate(read_inventory(args.shapes)):
        path = os.path.join(tmp, f"probe{i}.onnx")
        onnx.save(probe_model(key, rng), path)
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        so.add_provider_for_devices([device], {})
        sess = ort.InferenceSession(path, so)
        sess.run(None, {"x": np.zeros(1, np_types[key[5]])})
        del sess
        print(f"probe {i}: {key}", flush=True)


def cmd_picks(args):
    """Run picks-one in `--processes` hip-ep processes with HIPDNN_EP_GEMM_LUT=0: each draws
    its own window of wrap_gemm candidates. Writes <out>1.log, <out>2.log, ...: the
    --picks input of finalists."""
    env = dict(
        os.environ, HIPDNN_EP_DEBUG="1", HIPDNN_EP_GEMM_LUT="0", HIPDNN_EP_STRICT="1"
    )
    env.pop("HIPDNN_EP_PERF", None)
    for p in range(1, args.processes + 1):
        log = Path(f"{args.out}{p}.log")
        cmd = [
            sys.executable,
            __file__,
            "picks-one",
            "--ep-dir",
            args.ep_dir,
            "--shapes",
            args.shapes,
        ]
        cmd += ["--seed", str(p)] + (
            ["--rocm-bin", args.rocm_bin] if args.rocm_bin else []
        )
        with open(log, "w") as f:
            code = subprocess.call(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
        picks = picks_from_log(log)
        print(f"{log}: exit {code}, picks for {len(picks)} problems", flush=True)
        if code:
            return code
    return 0


# ---------------------------------------------------------------------------
# measure: gemm-lut-sweep
# ---------------------------------------------------------------------------


def cmd_measure(args):
    cmd = [args.sweep, "--shapes", args.shapes, "--out", args.out] + (
        args.sweep_args or []
    )
    print(" ".join(cmd), flush=True)
    return subprocess.call(cmd)


# ---------------------------------------------------------------------------
# build / check: lut/<arch>.json
# ---------------------------------------------------------------------------


def kernel_hash(name):
    """64-bit FNV-1a, as gemmLutKernelHash in lib/Runtime/real/gemm_lut.h."""
    h = 0xCBF29CE484222325
    for byte in name.encode():
        h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"0x{h:016x}"


def sdk_stamp(root):
    """(hipblaslt_version, hipblaslt_revision) of the SDK at root, as the runtime
    reads them and gemm_lut_sdk_stamp in cmake/GemmLut.cmake computes them;
    None without include/hipblaslt-version.h."""
    header = Path(root) / "include" / "hipblaslt-version.h"
    if not header.is_file():
        return None
    fields = dict(
        re.findall(
            r"^#define HIPBLASLT_VERSION_(MAJOR|MINOR|PATCH|TWEAK) +(\S+)",
            header.read_text(),
            re.M,
        )
    )
    if len(fields) != 4:
        return None
    version = (
        int(fields["MAJOR"]) * 100000
        + int(fields["MINOR"]) * 100
        + int(fields["PATCH"])
    )
    return version, fields["TWEAK"]


def tensile_library_dir(root, arch):
    """hipblaslt/library/<arch> of the SDK at root (bin/ on Windows, lib/ on Linux),
    or of a hipblaslt/library folder itself."""
    root = Path(root)
    for d in (
        root / arch,
        root / "bin" / "hipblaslt" / "library" / arch,
        root / "lib" / "hipblaslt" / "library" / arch,
    ):
        if d.is_dir():
            return d
    return None


def tensile_library_hash(root, arch):
    """SHA-256 of arch's Tensile library, as gemm_lut_tensile_hash in
    cmake/GemmLut.cmake: one "<name> <sha256>\\n" line per TensileLibrary* /
    TensileLiteLibrary* file of hipblaslt/library/<arch>, in byte order of the
    names. None when there are no such files."""
    d = tensile_library_dir(root, arch)
    files = (
        sorted(
            p.name
            for p in d.iterdir()
            if p.is_file()
            and p.name.startswith(("TensileLibrary", "TensileLiteLibrary"))
        )
        if d
        else []
    )
    if not files:
        return None
    manifest = "".join(
        f"{name} {hashlib.sha256((d / name).read_bytes()).hexdigest()}\n"
        for name in files
    )
    return hashlib.sha256(manifest.encode()).hexdigest()


def read_results(path):
    meta, rows = {}, []
    with open(path, newline="") as f:
        lines = []
        for line in f:
            if line.startswith("#"):
                name, _, value = line[1:].strip().partition("=")
                meta[name] = value
            else:
                lines.append(line)
        rows = list(csv.DictReader(lines))
    return meta, rows


def results_by_key(paths):
    """{key: [result rows]} over sweep runs that must share one hipBLASLt stamp."""
    meta, runs = None, defaultdict(list)
    for path in paths:
        m, rows = read_results(path)
        stamp = {
            k: m.get(k) for k in ("gpu_arch", "hipblaslt_version", "hipblaslt_revision")
        }
        if meta is None:
            meta = stamp
        elif stamp != meta:
            sys.exit(f"{path} was measured on {stamp}, not {meta}")
        for row in rows:
            runs[key_tuple(row)].append(row)
    return meta, runs


def cmd_finalists(args):
    """The inventory plus, per problem, the leaders of earlier runs: each run's fastest
    `--top` confirmed solutions, its wrap_gemm best and the heuristic's first pick, plus the
    solutions wrap_gemm picked in the sessions of `--picks` logs. A sweep over it times those
    against each other and against wrap_gemm's own leaders, which differ between processes
    because getAllAlgos does not return a fixed order."""
    _, runs = results_by_key(args.results)
    inv = read_inventory(args.shapes)
    picked = defaultdict(set)
    for log in [p for pattern in args.picks or [] for p in sorted(glob.glob(pattern))]:
        for key, sols in picks_from_log(log).items():
            picked[key] |= sols
    with open(args.out, "w", newline="") as f:
        f.write(f"# finalists of {len(args.results)} sweep run(s) over {args.shapes}\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(INVENTORY_FIELDS + ("finalists",))
        for key in inv:
            sols = set(picked.get(key, ()))
            for row in runs.get(key, []):
                sols |= {
                    int(row[c])
                    for c in ("solution", "main_solution", "heuristic_solution")
                }
                sols |= {
                    int(item.split(":")[0])
                    for item in row["top"].split(";")[: args.top]
                    if item
                }
            sols.discard(-1)
            w.writerow(
                list(key)
                + [";".join(sorted(inv[key])), ";".join(map(str, sorted(sols)))]
            )
    print(
        f"{args.out}: {len(inv)} problems, {sum(1 for k in inv if k in runs)} with finalists"
    )


def parse_top(row):
    return {
        int(s): float(us)
        for s, us in (item.split(":") for item in row.get("top", "").split(";") if item)
    }


def cmd_build(args):
    meta, runs = results_by_key(args.results)
    entries, slower, split = [], [], []
    for key, rows in runs.items():
        # Runs disagree when candidates are within noise of each other. Of the solutions
        # some run picked (their kernel names are known), keep the one that stays closest
        # to each run's fastest, by the rounds every run timed it in; without those, the
        # one most runs picked.
        by_solution = defaultdict(list)
        for row in rows:
            by_solution[int(row["solution"])].append(row)
        tops = [parse_top(row) for row in rows]

        def spread(sol):
            return [t[sol] / min(t.values()) for t in tops]

        timed = [s for s in by_solution if all(s in t for t in tops)]
        if timed:
            solution = min(timed, key=lambda s: (max(spread(s)), sum(spread(s))))
            us_runs = [t[solution] for t in tops]
        else:
            solution = min(
                by_solution,
                key=lambda s: (
                    -len(by_solution[s]),
                    sum(float(r["us"]) for r in by_solution[s]),
                ),
            )
            us_runs = [float(r["us"]) for r in by_solution[solution]]
        picks = by_solution[solution]
        us = sorted(us_runs)[len(us_runs) // 2]
        # Each run against the best of wrap_gemm's own candidates in that process.
        gains = [
            float(r["main_us"]) / t.get(solution, float(r["us"]))
            for r, t in zip(rows, tops)
        ]
        main_us = sorted(float(r["main_us"]) for r in rows)[len(rows) // 2]
        m, n, k, ta, tb, t, bias = key
        entries.append(
            {
                "m": m,
                "n": n,
                "k": k,
                "trans_a": ta,
                "trans_b": tb,
                "type": t,
                "bias": bool(bias),
                "solution": solution,
                "kernel_hash": kernel_hash(picks[0]["kernel"]),
                "us": round(us, 2),
                "main_us": round(main_us, 2),
                "agree": f"{len(picks)}/{len(rows)}",
                "models": picks[0]["models"],
                "kernel": picks[0]["kernel"],
            }
        )
        entries[-1]["_gains"] = gains
        if min(gains) < 1.0:
            slower.append(entries[-1])
        if len(picks) < len(rows):
            split.append(entries[-1])

    entries.sort(
        key=lambda e: (
            e["type"],
            e["bias"],
            e["trans_a"],
            e["trans_b"],
            e["n"],
            e["k"],
            e["m"],
        )
    )
    gains = sorted(g for e in entries for g in e.pop("_gains"))
    doc = {
        "schema_version": SCHEMA_VERSION,
        "gpu_arch": meta["gpu_arch"],
        "hipblaslt_version": int(meta["hipblaslt_version"]),
        "hipblaslt_revision": meta["hipblaslt_revision"],
    }
    if args.library_dir:
        lib_hash = tensile_library_hash(args.library_dir, meta["gpu_arch"])
        if not lib_hash:
            sys.exit(f"{args.library_dir} has no {meta['gpu_arch']} Tensile library")
        doc["tensile_library_sha256"] = lib_hash
    else:
        print(
            "no --library-dir: the table records no tensile_library_sha256 and will "
            "not carry over to another SDK with the same Tensile library"
        )
    doc["sdk"] = args.sdk
    doc["entries"] = entries
    out = Path(args.out) if args.out else LUT_DIR / f"{meta['gpu_arch']}.json"
    write_lut(out, doc)
    check_lut(out)
    print(
        f"{out}: {len(entries)} entries for {meta['gpu_arch']} (hipBLASLt {meta['hipblaslt_version']} "
        f"{meta['hipblaslt_revision']}); per run, the best of wrap_gemm's own candidates over the "
        f"entry: min {gains[0]:.3f}x, median {gains[len(gains) // 2]:.3f}x, max {gains[-1]:.3f}x"
    )
    for e in slower:
        print(
            f"  slower than wrap_gemm's best in a run: M={e['m']} N={e['n']} K={e['k']} ({e['us']} us)"
        )
    for e in split:
        print(
            f"  runs split ({e['agree']}): M={e['m']} N={e['n']} K={e['k']} -> solution {e['solution']}"
        )


def write_lut(path, doc):
    """One entry per line, the kilobyte kernel name last, so diffs stay readable."""
    head = {k: v for k, v in doc.items() if k != "entries"}
    lines = ["{"]
    lines += [f"  {json.dumps(k)}: {json.dumps(v)}," for k, v in head.items()]
    lines.append('  "entries": [')
    body = [f"    {json.dumps(e)}" for e in doc["entries"]]
    lines.append(",\n".join(body))
    lines.append("  ]")
    lines.append("}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", newline="\n")


def check_lut(path):
    """Reject a table lib/Runtime/CMakeLists.txt or the runtime would read differently."""
    doc = json.loads(Path(path).read_text())
    errors = []
    if doc.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"schema_version {doc.get('schema_version')}, expected {SCHEMA_VERSION}"
        )
    arch = doc.get("gpu_arch", "")
    if not re.fullmatch(r"gfx[0-9a-f]+", arch):
        errors.append(f"gpu_arch {arch!r}")
    if (
        not isinstance(doc.get("hipblaslt_version"), int)
        or doc["hipblaslt_version"] <= 0
    ):
        errors.append(f"hipblaslt_version {doc.get('hipblaslt_version')!r}")
    if not doc.get("hipblaslt_revision") or '"' in doc["hipblaslt_revision"]:
        errors.append(f"hipblaslt_revision {doc.get('hipblaslt_revision')!r}")
    if "tensile_library_sha256" in doc and not re.fullmatch(
        r"[0-9a-f]{64}", str(doc["tensile_library_sha256"])
    ):
        errors.append(f"tensile_library_sha256 {doc['tensile_library_sha256']!r}")
    seen = set()
    for i, e in enumerate(doc.get("entries", [])):
        where = f"entry {i}"
        for f in ("m", "n", "k", "solution"):
            if (
                not isinstance(e.get(f), int)
                or isinstance(e.get(f), bool)
                or e[f] < (1 if f != "solution" else 0)
            ):
                errors.append(f"{where}: {f} {e.get(f)!r}")
        for f in ("trans_a", "trans_b"):
            if e.get(f) not in (0, 1) or isinstance(e.get(f), bool):
                errors.append(f"{where}: {f} {e.get(f)!r}")
        if e.get("type") not in TYPE_CODES:
            errors.append(f"{where}: type {e.get('type')!r}")
        if not isinstance(e.get("bias"), bool) or (
            e["bias"] and e.get("type") == "f64"
        ):
            errors.append(
                f"{where}: bias {e.get('bias')!r} with type {e.get('type')!r}"
            )
        if not re.fullmatch(r"0x[0-9a-f]{16}", str(e.get("kernel_hash"))):
            errors.append(f"{where}: kernel_hash {e.get('kernel_hash')!r}")
        elif e.get("kernel") and kernel_hash(e["kernel"]) != e["kernel_hash"]:
            errors.append(f"{where}: kernel_hash does not match kernel")
        key = tuple(e.get(f) for f in KEY_FIELDS)
        if key in seen:
            errors.append(f"{where}: duplicate key {key}")
        seen.add(key)
    if errors:
        sys.exit(f"{path}:\n  " + "\n  ".join(errors))
    return doc


def lut_applies(doc, sdk):
    """Whether lib/Runtime/CMakeLists.txt would let a table apply to the SDK at sdk:
    (True, why) when the stamps match or the arch's Tensile library is the one
    measured, else (False, why)."""
    stamp = sdk_stamp(sdk)
    lib_hash = doc.get("tensile_library_sha256")
    sdk_hash = tensile_library_hash(sdk, doc["gpu_arch"])
    if stamp is None:
        # A package without headers, e.g. the CI gpu-test-package: only the
        # Tensile library can tell.
        if lib_hash and lib_hash == sdk_hash:
            return True, f"the {doc['gpu_arch']} Tensile library measured"
        return False, (
            f"stale: {sdk} has no include/hipblaslt-version.h and "
            + (
                f"its {doc['gpu_arch']} Tensile library differs"
                if lib_hash and sdk_hash
                else f"no {doc['gpu_arch']} Tensile library to compare"
            )
        )
    if (doc["hipblaslt_version"], doc["hipblaslt_revision"]) == stamp:
        return True, f"hipBLASLt {stamp[0]} {stamp[1]}, as measured"
    if lib_hash and lib_hash == sdk_hash:
        return True, (
            f"hipBLASLt {stamp[0]} {stamp[1]} ships the {doc['gpu_arch']} Tensile "
            f"library measured with {doc['hipblaslt_version']} {doc['hipblaslt_revision']}"
        )
    if not lib_hash:
        why = "the table records no tensile_library_sha256"
    elif not sdk_hash:
        why = f"the SDK has no {doc['gpu_arch']} Tensile library"
    else:
        why = f"its {doc['gpu_arch']} Tensile library differs"
    return False, (
        f"stale: measured with hipBLASLt {doc['hipblaslt_version']} "
        f"{doc['hipblaslt_revision']} ({doc.get('sdk', 'an unrecorded SDK')}), the SDK "
        f"has {stamp[0]} {stamp[1]} and {why}"
    )


def cmd_check(args):
    stale = 0
    for path in args.lut or sorted(LUT_DIR.glob("*.json")):
        doc = check_lut(path)
        line = f"{path}: ok, {len(doc['entries'])} entries"
        if args.sdk:
            applies, why = lut_applies(doc, args.sdk)
            stale += not applies
            line += (
                f"; {'applies' if applies else 'does not apply'} to {args.sdk}: {why}"
            )
        print(line)
    return STALE_EXIT if stale else 0


def cmd_summary(args):
    """Markdown summary of a table, against the committed one it replaces."""
    doc = check_lut(args.lut)
    ratios = sorted(
        e["main_us"] / e["us"]
        for e in doc["entries"]
        if e.get("us") and e.get("main_us")
    )
    split = [
        e for e in doc["entries"] if len(set(e.get("agree", "1/1").split("/"))) > 1
    ]
    lines = [
        f"- `{doc['gpu_arch']}`, hipBLASLt {doc['hipblaslt_version']} "
        f"`{doc['hipblaslt_revision']}`, SDK `{doc.get('sdk', '?')}`",
        f"- Tensile library `{doc.get('tensile_library_sha256', '?')}`",
        f"- {len(doc['entries'])} entries; {len(split)} where the final runs split",
    ]
    if ratios:
        lines.append(
            "- wrap_gemm's own best candidate / the entry, per problem: "
            f"min {ratios[0]:.3f}x, median {ratios[len(ratios) // 2]:.3f}x, "
            f"max {ratios[-1]:.3f}x"
        )
    if args.old and Path(args.old).is_file():
        old = json.loads(Path(args.old).read_text())
        lines.append(
            f"- replaces the table of hipBLASLt {old.get('hipblaslt_version')} "
            f"`{old.get('hipblaslt_revision')}` ({len(old.get('entries', []))} entries)"
        )
    print("\n".join(lines))


def cmd_libhash(args):
    """Print the SDK's Tensile library hash of each table's arch; with --write, record
    it in the table. Only for an SDK whose hipBLASLt the table was measured with, or
    one checked to give the same rows: the hash then lets the table carry over."""
    for path in args.lut or sorted(LUT_DIR.glob("*.json")):
        doc = check_lut(path)
        lib_hash = tensile_library_hash(args.sdk, doc["gpu_arch"])
        if not lib_hash:
            sys.exit(f"{args.sdk} has no {doc['gpu_arch']} Tensile library")
        print(f"{path}: {doc['gpu_arch']} {lib_hash}")
        if args.write and doc.get("tensile_library_sha256") != lib_hash:
            head = {
                k: v
                for k, v in doc.items()
                if k not in ("tensile_library_sha256", "sdk", "note", "entries")
            }
            head["tensile_library_sha256"] = lib_hash
            for k in ("sdk", "note"):
                if k in doc:
                    head[k] = doc[k]
            write_lut(path, {**head, "entries": doc["entries"]})
            check_lut(path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="HIPDNN_EP_DEBUG=1 logs -> inventory")
    c.add_argument("--log", nargs="+", required=True)
    c.add_argument(
        "--model", required=True, help="tag recorded for these problems, e.g. sd15"
    )
    c.add_argument("--shapes", help="inventory csv to merge into (omit to only print)")
    c.set_defaults(func=cmd_collect)

    e = sub.add_parser("extract", help="ONNX graphs -> inventory")
    e.add_argument("--onnx", nargs="+", required=True)
    e.add_argument("--model", required=True)
    e.add_argument(
        "--dim", nargs="*", help="name=value for symbolic dims, to size 2-D Gemms"
    )
    e.add_argument("--shapes")
    e.set_defaults(func=cmd_extract)

    for name, help_text in (
        (
            "picks",
            "the solutions wrap_gemm picks in hip-ep sessions -> logs for finalists",
        ),
        ("picks-one", "one hip-ep process of picks (run by picks)"),
    ):
        k = sub.add_parser(name, help=help_text)
        k.add_argument("--ep-dir", required=True, help="the folder with hipgpu.dll")
        k.add_argument("--rocm-bin", help="the TheRock bin folder, if not --ep-dir")
        k.add_argument("--shapes", required=True)
        if name == "picks":
            k.add_argument("--processes", type=int, default=3)
            k.add_argument(
                "--out", required=True, help="log prefix: <out>1.log, <out>2.log, ..."
            )
            k.set_defaults(func=cmd_picks)
        else:
            k.add_argument("--seed", type=int, default=1)
            k.set_defaults(func=cmd_picks_one)

    m = sub.add_parser("measure", help="run gemm-lut-sweep over an inventory")
    m.add_argument("--sweep", required=True, help="the gemm-lut-sweep executable")
    m.add_argument("--shapes", required=True)
    m.add_argument("--out", required=True, help="results csv")
    m.add_argument(
        "--sweep-args", nargs=argparse.REMAINDER, help="passed through to the sweep"
    )
    m.set_defaults(func=cmd_measure)

    f = sub.add_parser(
        "finalists", help="sweep results -> inventory with finalists, for a final run"
    )
    f.add_argument("--results", nargs="+", required=True)
    f.add_argument("--shapes", required=True, help="the inventory the runs measured")
    f.add_argument("--top", type=int, default=4, help="leaders taken from each run")
    f.add_argument(
        "--picks",
        nargs="*",
        help="HIPDNN_EP_DEBUG=1 logs of HIPDNN_EP_GEMM_LUT=0 sessions",
    )
    f.add_argument("--out", required=True)
    f.set_defaults(func=cmd_finalists)

    b = sub.add_parser("build", help="sweep results -> lut/<arch>.json")
    b.add_argument(
        "--results", nargs="+", required=True, help="results of one or more sweep runs"
    )
    b.add_argument(
        "--sdk", required=True, help="the ROCm SDK package measured, for the record"
    )
    b.add_argument(
        "--library-dir",
        help="the measured SDK, or its hipblaslt/library folder: records the "
        "Tensile library hash that lets the table carry over to other SDKs",
    )
    b.add_argument("--out", help="default: lut/<gpu_arch>.json")
    b.set_defaults(func=cmd_build)

    k = sub.add_parser("check", help="validate lut/*.json")
    k.add_argument("--lut", nargs="*")
    k.add_argument(
        "--sdk",
        help="a ROCm SDK (THEROCK_DIST) or a package with bin/hipblaslt: also report "
        f"whether each table applies to it, and exit {STALE_EXIT} if one is stale",
    )
    k.set_defaults(func=cmd_check)

    s = sub.add_parser(
        "summary", help="markdown summary of a table, for a pull request"
    )
    s.add_argument("--lut", required=True)
    s.add_argument("--old", help="the committed table it replaces")
    s.set_defaults(func=cmd_summary)

    h = sub.add_parser("libhash", help="an SDK's Tensile library hash -> lut/*.json")
    h.add_argument("--sdk", required=True, help="the SDK, or its hipblaslt/library")
    h.add_argument("--lut", nargs="*")
    h.add_argument("--write", action="store_true", help="record it in the tables")
    h.set_defaults(func=cmd_libhash)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
