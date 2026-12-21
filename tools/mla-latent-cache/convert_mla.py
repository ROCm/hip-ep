#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Convert an OGA export with latent attention (MLA) to its latent-cache form.

Supported: Mistral-Small-4 and GLM-4.7-Flash, or any export whose
GroupQueryAttention layers get K and V from the same MLA expansion. Each
layer is rewritten so the KV cache holds the latent row
[kv_a_layernorm(c) (L), roped k_pe (R)] instead of H heads of expanded K/V.
The cache is a fixed [B, 1, max_length, L + R] buffer shared between past
and present (genai past_present_share_buffer):
  nonpad      = ReduceSum(attention_mask)
  present.key = TensorScatter(past.key, latent, nonpad - S, axis 2)
  K, V        = expand(present.key) with the k_nope / v rows of kv_b_proj
  out         = Attention(q, K, V, nonpad_kv_seqlen = nonpad), causal
hip-ep's hip-fusion-transform recognizes this expansion and runs it as one
hip.mla_attention op that decodes over the latent cache directly. genai pairs
every key cache with a value cache of the same shape, so the value cache is a
copy of the key cache that the graph never reads.

The geometry (H, nope, rope, v and latent widths) is read from the graph.
A symmetric int4 kv_b_proj keeps its int4 rows. One with zero points (GPTQ
asym, as in GLM-4.7-Flash) is dequantized to fp16 MatMul weights, because
hip.mla_attention's fusion takes no zero points; it dequantizes int4 to fp16
itself, so this changes nothing at runtime.

A Mistral-Small-4 source must be an export with a residual-scaled decoder
(the fix for the fp16 overflow on the BOS token).

The model is decoder/model.onnx if the source has one, else model.onnx. The
destination symlinks every other entry of the source except the
genai_config*.json files, hard-links the model's external data (ORT rejects
external data that resolves outside the model directory) and writes the new
tensors to mla_latent.data next to the model.

  convert_mla.py <src model dir> <dst model dir> [--copy-data]
"""

import argparse
import errno
import json
import os
import shutil
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

F16 = TensorProto.FLOAT16


def fail(msg):
    sys.exit(f"error: {msg}")


def ext_info(t):
    return {e.key: e.value for e in t.external_data}


def set_external(t, location, offset, length):
    del t.external_data[:]
    t.data_location = TensorProto.EXTERNAL
    for k, v in (
        ("location", location),
        ("offset", str(offset)),
        ("length", str(length)),
    ):
        e = t.external_data.add()
        e.key, e.value = k, v


def external_tensor(name, dims, dtype, location, offset, length):
    t = TensorProto(name=name, dims=dims, data_type=dtype)
    set_external(t, location, offset, length)
    return t


def new_data_file(path):
    # The model's data files are hard links into the source model: replace
    # the directory entry instead of truncating a shared inode.
    if os.path.lexists(path):
        os.unlink(path)
    return open(path, "wb")


def read_tensor(t, ddir):
    dtype = {TensorProto.UINT8: np.uint8, TensorProto.FLOAT16: np.float16}[t.data_type]
    ext = ext_info(t)
    if not ext:
        return numpy_helper.to_array(t)
    return np.fromfile(
        os.path.join(ddir, ext["location"]),
        dtype=dtype,
        count=int(np.prod(t.dims)),
        offset=int(ext["offset"]),
    ).reshape(t.dims)


def const(init, name):
    return numpy_helper.to_array(init[name]).tolist()


# ---------------------------------------------------------------------------
# Destination layout
# ---------------------------------------------------------------------------


def is_within(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    try:
        return os.path.commonpath([root, path]) == root
    except ValueError:  # different drives on Windows
        return False


def model_subdir(src):
    for sub in ("decoder", ""):
        if os.path.isfile(os.path.join(src, sub, "model.onnx")):
            return sub
    fail(f"{src} has neither decoder/model.onnx nor model.onnx")


def link_or_copy(src, dst, copy):
    if copy:
        shutil.copyfile(src, dst)
        return
    try:
        os.link(src, dst)
    except OSError as e:
        if e.errno == errno.EXDEV:
            fail(
                f"cannot hard-link {src} into {os.path.dirname(dst)}: different "
                "filesystems. Put the destination on the source's filesystem, or "
                f"pass --copy-data to copy it ({os.path.getsize(src) / 1e9:.0f} GB)."
            )
        raise


def check_dst(src, dst):
    # A dst inside src would show up in src's listing and be linked into
    # itself.
    if is_within(dst, src):
        fail(f"{dst} is {src} or inside it; choose a directory outside the source")
    # Anything already there (a failed run, links into another model) would
    # mix with the new model, and writing through a link would change the
    # source.
    if os.path.lexists(dst) and (not os.path.isdir(dst) or os.listdir(dst)):
        fail(f"{dst} exists and is not an empty directory; choose a new one")


def prepare_dst(src, dst, sub, data_files, copy):
    os.makedirs(os.path.join(dst, sub), exist_ok=True)

    def place(sdir, ddir, name):
        s = os.path.realpath(os.path.join(sdir, name))
        if name in data_files:
            link_or_copy(s, os.path.join(ddir, name), copy)
        else:
            os.symlink(s, os.path.join(ddir, name))

    for name in os.listdir(src):
        if name.startswith("genai_config") or (sub and name == sub):
            continue
        if not sub and name == "model.onnx":
            continue
        place(src, dst, name)
    if sub:
        sdir = os.path.join(src, sub)
        for name in os.listdir(sdir):
            if name != "model.onnx":
                place(sdir, os.path.join(dst, sub), name)


def write_genai_configs(src, dst, width):
    names = [
        n
        for n in os.listdir(src)
        if n.startswith("genai_config") and n.endswith(".json")
    ]
    if "genai_config.json" not in names:
        fail(f"{src} has no genai_config.json")
    for name in names:
        with open(os.path.join(src, name)) as f:
            cfg = json.load(f)
        cfg["model"]["decoder"]["num_key_value_heads"] = 1
        cfg["model"]["decoder"]["head_size"] = width
        cfg["search"]["past_present_share_buffer"] = True
        with open(os.path.join(dst, name), "w") as f:
            json.dump(cfg, f, indent=4)


# ---------------------------------------------------------------------------
# Static latent (MLA) cache
# ---------------------------------------------------------------------------


def split_kv_b(node, init, sdir, H, dn, dv):
    """kv_b_proj MatMulNBits -> the k_nope and v rows. Rows are head-major
    [h][dn k_nope | dv v] and blocks run along K, so selecting rows keeps
    every block intact. Without zero points each part is (packed, scales) of
    an int4 MatMulNBits; with zero points it is one fp16 MatMul weight
    [L, n]."""
    attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    n = H * (dn + dv)
    if attrs["bits"] != 4 or len(node.input) not in (3, 4):
        fail(f"{node.name}: expected an int4 kv_b_proj without g_idx or bias")
    if attrs["N"] != n:
        fail(f"{node.name}: kv_b_proj N={attrs['N']}, expected {H} x ({dn} + {dv})")
    rows = np.arange(n).reshape(H, dn + dv)
    sels = (rows[:, :dn].reshape(-1), rows[:, dn:].reshape(-1))
    q = read_tensor(init[node.input[1]], sdir)
    s = read_tensor(init[node.input[2]], sdir)
    if len(node.input) == 3:
        s2 = s.reshape(n, -1)
        out = []
        for sel in sels:
            ss = (
                s2[sel].reshape((len(sel),) + s.shape[1:])
                if s.ndim > 1
                else s2[sel].reshape(-1)
            )
            out.append((np.ascontiguousarray(q[sel]), np.ascontiguousarray(ss)))
        return out, attrs
    k, blk = attrs["K"], attrs["block_size"]
    nb = k // blk
    q = q.reshape(n, nb, blk // 2)
    s = s.reshape(n, nb).astype(np.float32)
    z = read_tensor(init[node.input[3]], sdir).reshape(n, -1)
    w = np.stack([q & 0xF, q >> 4], axis=-1).reshape(n, nb, blk).astype(np.float32)
    zp = np.stack([z & 0xF, z >> 4], axis=-1).reshape(n, -1)[:, :nb].astype(np.float32)
    w = ((w - zp[:, :, None]) * s[:, :, None]).reshape(n, k)
    return [(np.ascontiguousarray(w[sel].T.astype(np.float16)),) for sel in sels], attrs


def mla_consts(H, dn, R, L):
    c = numpy_helper.from_array
    return [
        c(np.array([1], np.int64), "mla/axis1"),
        c(np.array([L, R], np.int64), "mla/split"),
        c(np.array([0, 0, H, dn], np.int64), "mla/shape_kn"),
        c(np.array([0, 0, 1, R], np.int64), "mla/shape_kr"),
        c(np.array([1, 1, H, 1], np.int64), "mla/heads"),
        c(np.array([0, 0, -1], np.int64), "mla/shape_flat"),
    ]


def mla_shared_nodes(mask, x):
    """Valid rows and write position of the static cache: the mask holds ones
    for the attended prefix ([B, max_length] under a shared buffer)."""
    p = "mla/"

    def mk(op, ins, out, **kw):
        return helper.make_node(op, ins, [p + out], name=p + out, **kw)

    return [
        mk("ReduceSum", [mask, p + "axis1"], "nonpad", keepdims=0),
        mk("Shape", [x], "S", start=1, end=2),
        mk("Sub", [p + "nonpad", p + "S"], "write_idx"),
    ]


def mla_layer_nodes(
    p, c_norm, k_pe, q, past_k, past_v, pres_k, pres_v, out, w, nbits, geom, scale
):
    H, dn, R, dv, L = geom

    def mk(op, ins, o, **kw):
        return helper.make_node(op, ins, [p + o], name=p + o, **kw)

    cache = [
        helper.make_node(
            "TensorScatter",
            [past, p + "latent4", "mla/write_idx"],
            [pres],
            name=p + name,
            axis=2,
        )
        for past, pres, name in (
            (past_k, pres_k, "cache_k"),
            (past_v, pres_v, "cache_v"),
        )
    ]
    attn = helper.make_node(
        "Attention",
        [q, p + "k", p + "v", "", "", "", "mla/nonpad"],
        [out],
        name=p + "attn",
        q_num_heads=H,
        kv_num_heads=H,
        scale=scale,
        is_causal=1,
    )

    def mm(key, o, n_):
        if key + "_s" not in w:
            return mk("MatMul", [p + "c", w[key]], o)
        return helper.make_node(
            "MatMulNBits",
            [p + "c", w[key], w[key + "_s"]],
            [p + o],
            name=p + o,
            domain="com.microsoft",
            K=L,
            N=n_,
            bits=4,
            block_size=nbits["block_size"],
            accuracy_level=nbits.get("accuracy_level", 4),
        )

    return [
        mk("Concat", [c_norm, k_pe], "latent", axis=-1),
        mk("Unsqueeze", [p + "latent", "mla/axis1"], "latent4"),
        *cache,
        mk("Squeeze", [pres_k, "mla/axis1"], "lat"),
        helper.make_node(
            "Split",
            [p + "lat", "mla/split"],
            [p + "c", p + "k_r"],
            name=p + "split",
            axis=-1,
        ),
        mm("kb", "k_nope", H * dn),
        mk("Reshape", [p + "k_nope", "mla/shape_kn"], "k_nope4"),
        mk("Reshape", [p + "k_r", "mla/shape_kr"], "k_r4"),
        mk("Expand", [p + "k_r4", "mla/heads"], "k_rh"),
        mk("Concat", [p + "k_nope4", p + "k_rh"], "k4", axis=-1),
        mk("Reshape", [p + "k4", "mla/shape_flat"], "k"),
        mm("vb", "v", H * dv),
        attn,
    ]


def to_latent_cache(g, sdir):
    """Rewrite g in place; returns the cache row width and the contents of
    mla_latent.data."""
    init = {t.name: t for t in g.initializer}
    prod = {o: n for n in g.node for o in n.output}

    def up(t, op):
        n = prod.get(t)
        if n is None or n.op_type != op:
            fail(
                f"unexpected attention graph: {t} is produced by "
                f"{n.op_type if n else 'nothing'}, expected {op}"
            )
        return n

    x_in = next(i.name for i in g.input if i.name in ("inputs_embeds", "input_ids"))
    consts, blobs, off = [], [], 0
    remove, inserts = set(), {}
    geom = None
    gqas = [n for n in g.node if n.op_type == "GroupQueryAttention"]
    for li, gqa in enumerate(gqas):
        p = f"mla/l{li}/"
        r49 = up(gqa.input[1], "Reshape")
        c47 = up(r49.input[0], "Concat")
        s39 = up(c47.input[0], "Split")
        e44 = up(c47.input[1], "Expand")
        r43 = up(e44.input[0], "Reshape")
        k_pe = r43.input[0]  # roped [B, S, R]
        r38 = up(s39.input[0], "Reshape")
        kvb = up(r38.input[0], "MatMulNBits")
        c_norm = kvb.input[0]  # [B, S, L]
        r40 = up(gqa.input[2], "Reshape")
        up(k_pe, "RotaryEmbedding")
        up(c_norm, "RMSNormalization")
        attrs = {a.name: helper.get_attribute_value(a) for a in gqa.attribute}
        H = attrs["num_heads"]
        if attrs.get("do_rotary", 0) != 0 or attrs["kv_num_heads"] != H:
            fail(f"layer {li}: unexpected GroupQueryAttention attributes {attrs}")
        dn, dv = const(init, s39.input[1])
        R = const(init, r43.input[1])[3]
        L = helper.get_attribute_value(next(a for a in kvb.attribute if a.name == "K"))
        if (
            r40.input[0] != s39.output[1]
            or const(init, r38.input[1]) != [0, 0, H, dn + dv]
            or const(init, e44.input[1]) != [1, 1, H, 1]
        ):
            fail(f"layer {li}: kv_b_proj split does not match the MLA layout")
        if geom is None:
            geom = (H, dn, R, dv, L)
            print(f"geometry: heads={H} nope={dn} rope={R} v={dv} latent={L}")
            consts += mla_consts(H, dn, R, L)
        elif (H, dn, R, dv, L) != geom:
            fail(
                f"layer {li}: geometry {(H, dn, R, dv, L)} differs from layer 0 {geom}"
            )

        parts, nbits = split_kv_b(kvb, init, sdir, H, dn, dv)
        names = {}
        for key, part in zip(("kb", "vb"), parts):
            for sfx, arr in zip(("", "_s"), part):
                dt = TensorProto.UINT8 if arr.dtype == np.uint8 else F16
                consts.append(
                    external_tensor(
                        p + key + sfx, arr.shape, dt, "mla_latent.data", off, arr.nbytes
                    )
                )
                blobs.append(arr.tobytes())
                off += arr.nbytes
                pad = (-off) % 64
                blobs.append(b"\0" * pad)
                off += pad
                names[key + sfx] = p + key + sfx

        new = mla_layer_nodes(
            p,
            c_norm,
            k_pe,
            gqa.input[0],
            gqa.input[3],
            gqa.input[4],
            gqa.output[1],
            gqa.output[2],
            gqa.output[0],
            names,
            nbits,
            geom,
            attrs["scale"],
        )
        for n in (r49, c47, s39, e44, r43, r38, kvb, r40, gqa):
            remove.add(id(n))
        inserts[id(gqa)] = (
            mla_shared_nodes("attention_mask", x_in) if li == 0 else []
        ) + new

    nodes = []
    for n in g.node:
        if id(n) in inserts:
            nodes.extend(inserts[id(n)])
        elif id(n) not in remove:
            nodes.append(n)
    outs = {o.name for o in g.output}
    while True:  # the GQA sequence-length inputs are dead now
        used = {i for n in nodes for i in n.input} | outs
        live = [n for n in nodes if any(o in used for o in n.output)]
        if len(live) == len(nodes):
            break
        nodes = live
    del g.node[:]
    g.node.extend(nodes)

    used = {i for n in g.node for i in n.input}
    keep = [t for t in g.initializer if t.name in used]
    del g.initializer[:]
    g.initializer.extend(keep + consts)

    width = geom[4] + geom[2]
    past_seq = None
    for vi in list(g.input) + list(g.output):
        if vi.name.startswith(("past_key_values.", "present.")):
            d = vi.type.tensor_type.shape.dim
            d[1].dim_value = 1
            d[3].dim_value = width
            # present is past written in place: same buffer, same length.
            if vi.name.startswith("past_key_values."):
                past_seq = past_seq or d[2].dim_param
            else:
                d[2].dim_param = past_seq
    del g.value_info[:]
    print(
        f"latent cache: rewrote {len(gqas)} attention layers, mla_latent.data "
        f"{off / 2**20:.0f} MiB"
    )
    return width, blobs


def precheck(m, src):
    """Reject an unsuitable source before anything is written."""
    g = m.graph
    opset = next((o.version for o in m.opset_import if o.domain in ("", "ai.onnx")), 0)
    if opset < 24:
        fail(
            f"the model imports ONNX opset {opset}; TensorScatter and "
            "Attention with nonpad_kv_seqlen need opset 24 (use a current export)"
        )
    if not any(n.op_type == "GroupQueryAttention" for n in g.node):
        fail("no GroupQueryAttention layers; is the model already converted?")
    with open(os.path.join(src, "genai_config.json")) as f:
        model_type = json.load(f)["model"]["type"]
    norms = [n for n in g.node if n.op_type == "SkipSimplifiedLayerNormalization"]
    if model_type == "mistral3" and norms and norms[0].input[0] == "inputs_embeds":
        fail(
            "the decoder's residual stream is not scaled, so prompts that start "
            "with BOS overflow fp16 and give NaN logits; use a current export"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", help="OGA model directory")
    ap.add_argument("dst", help="new model directory (same filesystem as src)")
    ap.add_argument(
        "--copy-data",
        action="store_true",
        help="copy the model's external data instead of hard-linking it",
    )
    a = ap.parse_args()

    src, dst = os.path.abspath(a.src), os.path.abspath(a.dst)
    check_dst(src, dst)
    if not os.path.isfile(os.path.join(src, "genai_config.json")):
        fail(f"{src} has no genai_config.json")
    sub = model_subdir(src)
    sdir = os.path.join(src, sub)
    m = onnx.load(os.path.join(sdir, "model.onnx"), load_external_data=False)
    g = m.graph
    precheck(m, src)
    data_files = {ext_info(t)["location"] for t in g.initializer if ext_info(t)}
    width, blobs = to_latent_cache(g, sdir)
    prepare_dst(src, dst, sub, data_files, a.copy_data)
    ddir = os.path.join(dst, sub)
    with new_data_file(os.path.join(ddir, "mla_latent.data")) as f:
        for b in blobs:
            f.write(b)
    onnx.save(m, os.path.join(ddir, "model.onnx"))
    write_genai_configs(src, dst, width)
    print(f"wrote {dst} ({len(g.node)} nodes)")


if __name__ == "__main__":
    main()
