#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Rotary position embedding written as primitives: q * cos + rotate_half(q)
* sin, with rotate_half(q) = Concat(Neg(q[..., d/2:]), q[..., :d/2]) and cos,
sin = Cos, Sin(Concat(freqs, freqs)), as a Llama-style export writes it.

The canonicalization of hip.add recognizes it as one hip.rope
(lib/Dialect/Hip/IR/HipAddCanonicalize.cpp). The models here compute freqs from
position_ids as the export does, for q in [batch, heads, seq, head_dim], in
[batch, seq, heads, head_dim] and with one head, and with tables of lower rank
than q; cos and sin given as inputs
cannot be proven to repeat their halves and stay as written.

The form that rotates neighbours, (a, b) to (-b, a), with cos and sin that
hold each value twice in a row, becomes an interleaved hip.rope.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

_RNG = np.random.default_rng(2026)


def _rotate_half_nodes(q, d, out):
    """Concat(Neg(q[..., d/2:]), q[..., :d/2]) on the last axis."""
    return [
        helper.make_node("Slice", [q, "zero", "half", "last"], [q + "_lo"]),
        helper.make_node("Slice", [q, "half", "dim", "last"], [q + "_hi"]),
        helper.make_node("Neg", [q + "_hi"], [q + "_nhi"]),
        helper.make_node("Concat", [q + "_nhi", q + "_lo"], [out], axis=-1),
    ]


def _model(dtype, batch, seq, heads, d, layout, table_batch, rotary=None, scale=None):
    """x [batch, seq, heads * d] -> q in `layout`; position_ids
    [table_batch, seq] -> freqs = inv_freq x positions -> cos, sin =
    Cos, Sin(Concat(freqs, freqs)) cast to `dtype`; y = q * cos +
    rotate_half(q) * sin. With `rotary` < d only the first `rotary` channels
    of each head rotate and the rest are concatenated back (partial rotary
    embedding); with `scale` the result is multiplied by it."""
    tp = np_to_onnx_type(dtype)
    rd = rotary or d
    half = rd // 2
    inv_freq = (
        1.0 / (10000.0 ** (np.arange(0, rd, 2, dtype=np.float32) / rd))
    ).reshape(1, half, 1)
    inits = [
        numpy_helper.from_array(inv_freq, "inv_freq"),
        numpy_helper.from_array(
            np.array([table_batch, half, 1], np.int64), "freq_shape"
        ),
        numpy_helper.from_array(np.array([1], np.int64), "axis1"),
        numpy_helper.from_array(np.array([0], np.int64), "zero"),
        numpy_helper.from_array(np.array([half], np.int64), "half"),
        numpy_helper.from_array(np.array([rd], np.int64), "dim"),
        numpy_helper.from_array(np.array([-1], np.int64), "last"),
    ]
    nodes = [
        # freqs [table_batch, seq, half]
        helper.make_node("Unsqueeze", ["position_ids", "axis1"], ["pos3"]),
        helper.make_node("Cast", ["pos3"], ["posf"], to=TensorProto.FLOAT),
        # inv_freq[None, :, None].expand(batch, -1, 1), as the export writes
        # it, so both MatMul operands carry the batch.
        helper.make_node("Expand", ["inv_freq", "freq_shape"], ["inv_freq_b"]),
        helper.make_node("MatMul", ["inv_freq_b", "posf"], ["fT"]),
        helper.make_node("Transpose", ["fT"], ["freqs"], perm=[0, 2, 1]),
        helper.make_node("Concat", ["freqs", "freqs"], ["emb"], axis=-1),
        helper.make_node("Cos", ["emb"], ["cos32"]),
        helper.make_node("Sin", ["emb"], ["sin32"]),
        helper.make_node("Cast", ["cos32"], ["cos3"], to=tp),
        helper.make_node("Cast", ["sin32"], ["sin3"], to=tp),
    ]
    if layout == "one_head":
        assert heads == 1
        nodes += [
            helper.make_node("Identity", ["x"], ["q"]),
            helper.make_node("Identity", ["cos3"], ["cos"]),
            helper.make_node("Identity", ["sin3"], ["sin"]),
        ]
        out_shape = [batch, seq, d]
    else:
        head_axis = 2 if layout == "bsnh" else 1
        inits.append(
            numpy_helper.from_array(
                np.array([batch, seq, heads, d], np.int64), "qshape"
            )
        )
        nodes.append(helper.make_node("Reshape", ["x", "qshape"], ["q4"]))
        if layout == "bnsh_seq_table":
            # cos, sin [seq, d], broadcast onto q without their leading axes.
            assert table_batch == 1
            inits.append(numpy_helper.from_array(np.array([0], np.int64), "axis0"))
            nodes += [
                helper.make_node("Squeeze", ["cos3", "axis0"], ["cos"]),
                helper.make_node("Squeeze", ["sin3", "axis0"], ["sin"]),
            ]
        else:
            inits.append(
                numpy_helper.from_array(np.array([head_axis], np.int64), "head_axis")
            )
            nodes += [
                helper.make_node("Unsqueeze", ["cos3", "head_axis"], ["cos"]),
                helper.make_node("Unsqueeze", ["sin3", "head_axis"], ["sin"]),
            ]
        if layout != "bsnh":
            nodes.append(
                helper.make_node("Transpose", ["q4"], ["q"], perm=[0, 2, 1, 3])
            )
            out_shape = [batch, heads, seq, d]
        else:
            nodes.append(helper.make_node("Identity", ["q4"], ["q"]))
            out_shape = [batch, seq, heads, d]
    rotated = "q"
    if rd < d:
        inits.append(numpy_helper.from_array(np.array([d], np.int64), "full"))
        nodes += [
            helper.make_node("Slice", ["q", "zero", "dim", "last"], ["qr"]),
            helper.make_node("Slice", ["q", "dim", "full", "last"], ["qp"]),
        ]
        rotated = "qr"
    nodes += _rotate_half_nodes(rotated, rd, "rot")
    nodes += [
        helper.make_node("Mul", [rotated, "cos"], ["qc"]),
        helper.make_node("Mul", ["rot", "sin"], ["rs"]),
        helper.make_node("Add", ["qc", "rs"], ["qe"]),
    ]
    last = "qe"
    if rd < d:
        nodes.append(helper.make_node("Concat", ["qe", "qp"], ["qcat"], axis=-1))
        last = "qcat"
    if scale is not None:
        inits.append(numpy_helper.from_array(np.array(scale, dtype), "scale"))
        nodes.append(helper.make_node("Mul", [last, "scale"], ["y"]))
    else:
        nodes.append(helper.make_node("Identity", [last], ["y"]))
    return make_model_from_nodes(
        nodes,
        [
            helper.make_tensor_value_info("x", tp, [batch, seq, heads * d]),
            helper.make_tensor_value_info(
                "position_ids", TensorProto.INT64, [table_batch, seq]
            ),
        ],
        [helper.make_tensor_value_info("y", tp, out_shape)],
        initializers=inits,
        opset=18,
    )


def _given_tables_model(dtype, seq, d):
    """The same expression with cos and sin as graph inputs."""
    tp = np_to_onnx_type(dtype)
    half = d // 2
    inits = [
        numpy_helper.from_array(np.array([0], np.int64), "zero"),
        numpy_helper.from_array(np.array([half], np.int64), "half"),
        numpy_helper.from_array(np.array([d], np.int64), "dim"),
        numpy_helper.from_array(np.array([-1], np.int64), "last"),
    ]
    nodes = _rotate_half_nodes("q", d, "rot") + [
        helper.make_node("Mul", ["q", "cos"], ["qc"]),
        helper.make_node("Mul", ["rot", "sin"], ["rs"]),
        helper.make_node("Add", ["qc", "rs"], ["y"]),
    ]
    shape = [1, seq, d]
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info(n, tp, shape) for n in ("q", "cos", "sin")],
        [helper.make_tensor_value_info("y", tp, shape)],
        initializers=inits,
        opset=18,
    )


def _compiled_ir(dump_dir: Path) -> str:
    dumps = sorted(dump_dir.glob("*.mlir"))
    if not dumps:
        pytest.fail(
            "HIPDNN_EP_IR_DUMP_PATH produced no IR, so the rewrite was not checked"
        )
    return "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in dumps)


def _run(model_runner, monkeypatch, model, inputs):
    with tempfile.TemporaryDirectory(prefix="rotate-half-rope-") as dump_dir:
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(Path(dump_dir) / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        actual, expected = model_runner.run_sample(model, inputs)
        ir = _compiled_ir(Path(dump_dir))
    return actual, expected, ir


class TestRotateHalfRope:
    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize(
        "layout,batch,seq,heads,d,table_batch",
        [
            ("bnsh", 1, 16, 4, 32, 1),
            ("bsnh", 1, 16, 4, 32, 1),
            ("bnsh", 2, 12, 2, 64, 2),
            ("bsnh", 2, 7, 3, 16, 1),
            ("one_head", 2, 9, 1, 8, 1),
            ("bnsh_seq_table", 2, 10, 2, 16, 1),
        ],
        ids=[
            "bnsh",
            "bsnh",
            "bnsh_batch2",
            "bsnh_shared_table",
            "one_head",
            "bnsh_seq_table",
        ],
    )
    def test_recognized(
        self,
        model_runner,
        monkeypatch,
        dtype,
        layout,
        batch,
        seq,
        heads,
        d,
        table_batch,
    ):
        """One hip.rope, against ORT CPU on the primitives. With a table
        batch of one the tables are broadcast to the batch of q; in
        bnsh_seq_table they are [seq, head_dim]."""
        model = _model(dtype, batch, seq, heads, d, layout, table_batch)
        x = _RNG.uniform(-2.0, 2.0, [batch, seq, heads * d]).astype(dtype)
        pos = np.tile(np.arange(3, 3 + seq, dtype=np.int64), (table_batch, 1))
        if table_batch > 1:
            pos[1] += 5
        actual, expected, ir = _run(model_runner, monkeypatch, model, [x, pos])
        assert "hip.rope" in ir, "the rotate_half expression was not recognized"
        tol = 1e-5 if dtype == np.float32 else 1e-2
        compare_outputs(actual, expected, atol=tol, rtol=tol)

    def test_given_tables_kept(self, model_runner, monkeypatch):
        """cos and sin as inputs need not repeat their first half; kept as
        written, and with halves that differ the result is still right."""
        seq, d = 8, 16
        model = _given_tables_model(np.float32, seq, d)
        q, cos, sin = (
            _RNG.uniform(-1.0, 1.0, [1, seq, d]).astype(np.float32) for _ in range(3)
        )
        actual, expected, ir = _run(model_runner, monkeypatch, model, [q, cos, sin])
        assert "hip.rope" not in ir
        compare_outputs(actual, expected, atol=1e-6, rtol=1e-6)


class TestPartialRotaryAndScale:
    """The rotation of the first channels of each head with the rest
    concatenated back (GPT-NeoX, Phi) is one hip.rope that rotates part of
    the head, and a scale of a fully rotated q moves onto the tables."""

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize(
        "layout,heads,d,rotary,scale",
        [
            ("bnsh", 4, 32, 16, None),
            ("bsnh", 2, 64, 16, None),
            ("bnsh", 4, 32, None, 0.125),
            ("bsnh", 2, 32, None, 0.5),
        ],
        ids=["partial_bnsh", "partial_bsnh", "scaled_bnsh", "scaled_bsnh"],
    )
    def test_folded(
        self, model_runner, monkeypatch, dtype, layout, heads, d, rotary, scale
    ):
        batch, seq = 1, 12
        model = _model(dtype, batch, seq, heads, d, layout, 1, rotary, scale)
        x = _RNG.uniform(-2.0, 2.0, [batch, seq, heads * d]).astype(dtype)
        pos = np.arange(5, 5 + seq, dtype=np.int64)[None, :]
        actual, expected, ir = _run(model_runner, monkeypatch, model, [x, pos])
        assert "hip.rope" in ir, "the rotary embedding was not recognized"
        tol = 1e-5 if dtype == np.float32 else 1e-2
        compare_outputs(actual, expected, atol=tol, rtol=tol)


def _pairs_model(dtype, seq, heads, d, layout, repeat):
    """q in `layout`; two position columns, each with its own frequencies for
    half of the head -> cos, sin with every value repeated twice in a row (a
    Tile of a new unit axis merged into the last one) -> the two parts
    concatenated and cast to `dtype`. `repeat` = False repeats the values
    behind each other instead, as rotate_half would need them."""
    tp = np_to_onnx_type(dtype)
    quarter = d // 4
    freq = (1.0 / (2000.0 ** (np.arange(quarter, dtype=np.float32) / quarter)))[None]
    inits = [
        numpy_helper.from_array(freq, "freq"),
        numpy_helper.from_array(np.array([2], np.int64), "axis2"),
        numpy_helper.from_array(np.array([-1], np.int64), "last"),
        numpy_helper.from_array(np.array([1, 1], np.int64), "ones"),
        numpy_helper.from_array(
            np.array([1, 1, 2] if repeat else [1, 2], np.int64), "repeats"
        ),
        numpy_helper.from_array(np.array([seq, d // 2], np.int64), "flat"),
        numpy_helper.from_array(
            np.array([1, seq, 1, d] if layout == "bsnh" else [1, 1, seq, d], np.int64),
            "tshape",
        ),
    ]
    nodes = [
        helper.make_node("Cast", ["position_ids"], ["posf"], to=TensorProto.FLOAT),
        helper.make_node("Split", ["posf", "ones"], ["pos0", "pos1"], axis=1),
    ]
    for fn in ("cos", "sin"):
        for i in (0, 1):
            t = f"{fn}{i}"
            nodes += [
                helper.make_node("Mul", [f"pos{i}", "freq"], [t + "_angle"]),
                helper.make_node(fn.capitalize(), [t + "_angle"], [t + "_once"]),
            ]
            if repeat:
                nodes += [
                    helper.make_node("Unsqueeze", [t + "_once", "axis2"], [t + "_u"]),
                    helper.make_node("Tile", [t + "_u", "repeats"], [t + "_t"]),
                    helper.make_node("Reshape", [t + "_t", "flat"], [t]),
                ]
            else:
                nodes.append(helper.make_node("Tile", [t + "_once", "repeats"], [t]))
        nodes += [
            helper.make_node("Concat", [f"{fn}0", f"{fn}1"], [fn + "_w"], axis=-1),
            helper.make_node("Cast", [fn + "_w"], [fn + "_c"], to=tp),
            helper.make_node("Reshape", [fn + "_c", "tshape"], [fn]),
        ]
    shape = [1, seq, heads, d] if layout == "bsnh" else [1, heads, seq, d]
    inits += [
        numpy_helper.from_array(np.array([*shape[:3], d // 2, 2], np.int64), "pairs"),
        numpy_helper.from_array(np.array(shape, np.int64), "qshape"),
    ]
    nodes += [
        helper.make_node("Reshape", ["q", "pairs"], ["q5"]),
        helper.make_node("Split", ["q5", "ones"], ["a5", "b5"], axis=-1),
        helper.make_node("Squeeze", ["b5", "last"], ["b"]),
        helper.make_node("Neg", ["b"], ["nb"]),
        helper.make_node("Unsqueeze", ["nb", "last"], ["nb5"]),
        helper.make_node("Concat", ["nb5", "a5"], ["rot5"], axis=-1),
        helper.make_node("Reshape", ["rot5", "qshape"], ["rot"]),
        helper.make_node("Mul", ["q", "cos"], ["qc"]),
        helper.make_node("Mul", ["rot", "sin"], ["rs"]),
        helper.make_node("Add", ["qc", "rs"], ["y"]),
    ]
    return make_model_from_nodes(
        nodes,
        [
            helper.make_tensor_value_info("q", tp, shape),
            helper.make_tensor_value_info("position_ids", TensorProto.INT64, [seq, 2]),
        ],
        [helper.make_tensor_value_info("y", tp, shape)],
        initializers=inits,
        opset=18,
    )


class TestRotatePairsRope:
    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize("layout", ["bsnh", "bnsh"])
    @pytest.mark.parametrize("repeat", [True, False], ids=["pairs", "halves"])
    def test_pairs(self, model_runner, monkeypatch, dtype, layout, repeat):
        """An interleaved hip.rope when cos and sin repeat neighbours; tables
        that repeat longer runs keep the ops, and both match ORT CPU."""
        seq, heads, d = 40, 3, 64
        model = _pairs_model(dtype, seq, heads, d, layout, repeat)
        shape = [1, seq, heads, d] if layout == "bsnh" else [1, heads, seq, d]
        q = _RNG.uniform(-2.0, 2.0, shape).astype(dtype)
        pos = _RNG.integers(0, 64, [seq, 2], dtype=np.int64)
        actual, expected, ir = _run(model_runner, monkeypatch, model, [q, pos])
        assert ("hip.rope" in ir) == repeat
        tol = 1e-5 if dtype == np.float32 else 1e-2
        compare_outputs(actual, expected, atol=tol, rtol=tol)
