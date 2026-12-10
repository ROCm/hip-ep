#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""FLUX.1's primitive interleaved RoPE and heads-major attention against CPU.

FLUX.1 exports diffusers' apply_rotary_emb as Reshape / Split / Squeeze / Neg
/ Unsqueeze / Concat / Reshape and x * cos + rot * sin on [B, N, S, D], with
the tables built by repeating each angle twice (Unsqueeze / Tile / Flatten).
The frontend rewrites the chain into RotaryEmbedding (hip.rope), and the
attention after it, whose Q and K are then heads-major, into
MultiHeadAttention on [B, N, S, D] operands.
"""

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

F16 = TensorProto.FLOAT16
F32 = TensorProto.FLOAT


def _const(name, array):
    return numpy_helper.from_array(np.asarray(array), name=name)


def _table_nodes(fn, seq, head_dim):
    """cos or sin of `ang` [S, D/2], each angle twice, as [1, 1, S, D] fp16."""
    t = fn.lower()
    return [
        helper.make_node(fn, ["ang"], [f"{t}_h"]),
        helper.make_node("Unsqueeze", [f"{t}_h", "ax_m1"], [f"{t}_u"]),
        helper.make_node("Tile", [f"{t}_u", "rep"], [f"{t}_t"]),
        helper.make_node("Flatten", [f"{t}_t"], [f"{t}_f"], axis=1),
        helper.make_node("Cast", [f"{t}_f"], [f"{t}_c"], to=F16),
        helper.make_node("Unsqueeze", [f"{t}_c", "ax_01"], [t]),
    ]


def _rope_nodes(x, out):
    """out = x * cos + rot(x) * sin with the interleaved rotation (re, im) ->
    (-im, re), spelled as FLUX.1 exports it."""
    return [
        helper.make_node("Reshape", [x, "pairs"], [f"{x}_p"]),
        helper.make_node("Split", [f"{x}_p", "ones"], [f"{x}_a", f"{x}_b"], axis=-1),
        helper.make_node("Squeeze", [f"{x}_a", "ax_m1"], [f"{x}_re"]),
        helper.make_node("Squeeze", [f"{x}_b", "ax_m1"], [f"{x}_im"]),
        helper.make_node("Neg", [f"{x}_im"], [f"{x}_nim"]),
        helper.make_node("Unsqueeze", [f"{x}_nim", "ax_m1"], [f"{x}_u1"]),
        helper.make_node("Unsqueeze", [f"{x}_re", "ax_m1"], [f"{x}_u2"]),
        helper.make_node("Concat", [f"{x}_u1", f"{x}_u2"], [f"{x}_cat"], axis=-1),
        helper.make_node("Reshape", [f"{x}_cat", "merge4"], [f"{x}_rot"]),
        helper.make_node("Mul", [x, "cos"], [f"{x}_xc"]),
        helper.make_node("Mul", [f"{x}_rot", "sin"], [f"{x}_rs"]),
        helper.make_node("Add", [f"{x}_xc", f"{x}_rs"], [out]),
    ]


def _inits(heads, seq, head_dim):
    return [
        _const("ax_m1", np.array([-1], np.int64)),
        _const("ax_01", np.array([0, 1], np.int64)),
        _const("rep", np.array([1, 1, 2], np.int64)),
        _const("ones", np.array([1, 1], np.int64)),
        _const("pairs", np.array([1, heads, seq, head_dim // 2, 2], np.int64)),
        _const("merge4", np.array([1, heads, seq, head_dim], np.int64)),
    ]


def _angles(seq, head_dim, rng):
    return rng.uniform(-np.pi, np.pi, (seq, head_dim // 2)).astype(np.float32)


class TestDecomposedRotaryEmbedding:
    @pytest.mark.parametrize("heads,seq,head_dim", [(4, 64, 64), (3, 77, 128)])
    def test_interleaved_rope(self, model_runner, heads, seq, head_dim):
        x = helper.make_tensor_value_info("x", F16, [1, heads, seq, head_dim])
        ang = helper.make_tensor_value_info("ang", F32, [seq, head_dim // 2])
        y = helper.make_tensor_value_info("y", F16, [1, heads, seq, head_dim])
        nodes = _table_nodes("Cos", seq, head_dim) + _table_nodes("Sin", seq, head_dim)
        nodes += _rope_nodes("x", "y")
        model = make_model_from_nodes(
            nodes, [x, ang], [y], initializers=_inits(heads, seq, head_dim)
        )
        rng = np.random.default_rng(5)
        xv = rng.standard_normal((1, heads, seq, head_dim)).astype(np.float16)
        actual, expected = model_runner.run_sample(
            model, [xv, _angles(seq, head_dim, rng)]
        )
        compare_outputs(actual, expected, atol=5e-3, rtol=5e-3)

    @pytest.mark.parametrize("seq,heads,head_dim", [(300, 4, 128), (256, 2, 64)])
    def test_flux_attention(self, model_runner, seq, heads, head_dim):
        """FLUX.1's attention: the head split, an RMSNorm and RoPE on Q and K,
        then attention. Both fusions, the attention on heads-major Q and K
        and a BSNH V."""
        hidden = heads * head_dim
        ios = [
            helper.make_tensor_value_info(n, F16, [1, seq, hidden])
            for n in ("q", "k", "v")
        ]
        ang = helper.make_tensor_value_info("ang", F32, [seq, head_dim // 2])
        out = helper.make_tensor_value_info("out", F16, [1, seq, hidden])
        rng = np.random.default_rng(9)
        inits = _inits(heads, seq, head_dim) + [
            _const("split4", np.array([1, seq, heads, head_dim], np.int64)),
            _const("merge3", np.array([1, seq, hidden], np.int64)),
            _const("s", np.array([head_dim**-0.25], np.float16)),
            _const("wq", rng.uniform(0.5, 1.5, head_dim).astype(np.float16)),
            _const("wk", rng.uniform(0.5, 1.5, head_dim).astype(np.float16)),
        ]
        nodes = _table_nodes("Cos", seq, head_dim) + _table_nodes("Sin", seq, head_dim)
        for n in ("q", "k", "v"):
            nodes += [
                helper.make_node("Reshape", [n, "split4"], [f"{n}r"]),
                helper.make_node("Transpose", [f"{n}r"], [f"{n}4"], perm=[0, 2, 1, 3]),
            ]
        # The norm also keeps ONNX Runtime's transpose optimizer from moving
        # the head-split Transpose into the RoPE, as in the FLUX.1 graph.
        for n in ("q", "k"):
            nodes.append(
                helper.make_node(
                    "SimplifiedLayerNormalization",
                    [f"{n}4", f"w{n}"],
                    [f"{n}n"],
                    axis=-1,
                    epsilon=1e-6,
                    stash_type=1,
                )
            )
        nodes += _rope_nodes("qn", "qe") + _rope_nodes("kn", "ke")
        nodes += [
            helper.make_node("Mul", ["qe", "s"], ["qs"]),
            helper.make_node("Transpose", ["ke"], ["kT"], perm=[0, 1, 3, 2]),
            helper.make_node("Mul", ["kT", "s"], ["ks"]),
            helper.make_node("MatMul", ["qs", "ks"], ["scores"]),
            helper.make_node("Softmax", ["scores"], ["probs"], axis=-1),
            helper.make_node("MatMul", ["probs", "v4"], ["o"]),
            helper.make_node("Transpose", ["o"], ["ot"], perm=[0, 2, 1, 3]),
            helper.make_node("Reshape", ["ot", "merge3"], ["out"]),
        ]
        # SimplifiedLayerNormalization is an ONNX Runtime contrib op in the
        # default domain, which the ONNX checker rejects; extra_opsets skips it.
        model = make_model_from_nodes(
            nodes,
            ios + [ang],
            [out],
            initializers=inits,
            extra_opsets=[helper.make_opsetid("com.microsoft", 1)],
        )
        feeds = [
            rng.standard_normal((1, seq, hidden)).astype(np.float16) for _ in range(3)
        ]
        actual, expected = model_runner.run_sample(
            model, feeds + [_angles(seq, head_dim, rng)]
        )
        # The reference rounds the rotated Q / K, their scaled copies and the
        # scores to fp16; hip.rope rotates in fp32 and the flash kernel keeps
        # the scores in fp32.
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2)
