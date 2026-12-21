#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""An attention that an exporter emitted as separate ops, as one rocMLIR kernel.

Many exporters do not emit an attention operator: the graph holds
``MatMul(Q, K) -> scale, biases, masks -> Softmax -> MatMul(., V)``. With the
rocMLIR path on, the fusion wraps such ops in one ``hip.rocmlir_attention`` and
outlines it into one attention kernel. ``FAMILIES`` holds one model for each
form the fusion takes, shaped after the model family that exports it, and each
test of it asserts, from the fusion report, that the ops ran as one attention
kernel: no softmax and no MatMul is left on the host, and no kernel fell back.
``UNFUSED`` holds the nearest forms the fusion must leave as they are; they run
as matmul kernels and a host softmax, as without the fusion.

The same tests run on the default path (rocMLIR off), where every op is a HIP
runtime op.

Reference: the same graph in float64 on ONNX Runtime CPU. The kernel computes
the scores in f32 for every element type, so an f16 model is closer to this
reference than its own f16 arithmetic would be; ``large_scores`` is a model
whose scaled scores are beyond the f16 range.

The models are f16 and f32. A bf16 MatMul or Softmax does not pass session
creation on either path; test_rocmlir_attention_pieces.cpp compiles the bf16
kernel. A Softmax over another axis than the last is not converted either, so
that form is covered by hip-fuse-rocmlir-attention-pieces.mlir alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pytest
from onnx import TensorProto, helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

F16 = np.dtype(np.float16)
F32 = np.dtype(np.float32)
F64 = np.dtype(np.float64)
DTYPES = {"f16": F16, "f32": F32}

# Against the float64 reference rounded to the stored type. The kernel is
# within a unit in the last place of that type; the default path computes an
# f16 softmax in f16, which the f16 limits allow for.
_TOLERANCE = {
    F32: dict(atol=1e-4, rtol=1e-3, cos_threshold=0.99999),
    F16: dict(atol=5e-3, rtol=1e-2, cos_threshold=0.9999),
}

_ATTENTION = "hip.rocmlir_attention"
_SOFTMAX = "hip.miopen.softmax"


class Net:
    """The nodes of one model. A family builds it twice from the same code:
    in `dtype` for the model under test, in float64 for the reference."""

    def __init__(self, dtype: np.dtype, reference: bool):
        self.dtype = dtype
        self.calc = F64 if reference else dtype
        self.reference = reference
        self.rng = np.random.default_rng(11)
        self.nodes: list = []
        self.initializers: list = []
        self.graph_inputs: list = []
        self.graph_outputs: list = []
        self.feeds: list[np.ndarray] = []
        self._names = 0

    def _name(self, hint: str) -> str:
        self._names += 1
        return f"{hint}_{self._names}"

    def node(self, op: str, inputs: list[str], **attrs) -> str:
        out = self._name(op.lower())
        self.nodes.append(helper.make_node(op, inputs, [out], **attrs))
        return out

    def uniform(self, shape, bound: float = 1.0) -> np.ndarray:
        return self.rng.uniform(-bound, bound, shape)

    def input(self, name: str, array: np.ndarray, shape: list | None = None) -> str:
        """A graph input fed with `array`. A float array is fed in the I/O
        type and read in the type the model computes in."""
        if array.dtype.kind != "f":
            self.graph_inputs.append(
                helper.make_tensor_value_info(
                    name, np_to_onnx_type(array.dtype), shape or list(array.shape)
                )
            )
            self.feeds.append(array)
            return name
        io = self.dtype
        self.graph_inputs.append(
            helper.make_tensor_value_info(
                name, np_to_onnx_type(io), shape or list(array.shape)
            )
        )
        self.feeds.append(array.astype(io))
        if io == self.calc:
            return name
        return self.node("Cast", [name], to=np_to_onnx_type(self.calc))

    def const(self, name: str, array) -> str:
        """An initializer; a float one has the type the model computes in."""
        array = np.asarray(array)
        if array.dtype.kind == "f":
            array = array.astype(self.calc)
        self.initializers.append(
            helper.make_tensor(
                name,
                np_to_onnx_type(array.dtype),
                list(array.shape),
                array.tobytes(),
                raw=True,
            )
        )
        return name

    def shape(self, dims: list[int]) -> str:
        return self.const(self._name("shape"), np.array(dims, dtype=np.int64))

    def reshape(self, value: str, dims: list[int]) -> str:
        return self.node("Reshape", [value, self.shape(dims)])

    def softmax(self, scores: str, in_f32: bool = False) -> str:
        """Softmax over the keys. `in_f32` puts it between a cast of the
        scores to f32 and a cast of the probabilities back, as a
        mixed-precision export does; the reference needs neither."""
        if not in_f32 or self.reference:
            return self.node("Softmax", [scores], axis=-1)
        wide = self.node("Cast", [scores], to=TensorProto.FLOAT)
        probabilities = self.node("Softmax", [wide], axis=-1)
        return self.node("Cast", [probabilities], to=np_to_onnx_type(self.calc))

    def output(self, value: str, shape: list, name: str = "y") -> None:
        io = self.dtype
        if io == self.calc:
            self.nodes.append(helper.make_node("Identity", [value], [name]))
        else:
            self.nodes.append(
                helper.make_node("Cast", [value], [name], to=np_to_onnx_type(io))
            )
        self.graph_outputs.append(
            helper.make_tensor_value_info(name, np_to_onnx_type(io), shape)
        )

    def model(self):
        return make_model_from_nodes(
            self.nodes, self.graph_inputs, self.graph_outputs, self.initializers
        )


def _qkv(net: Net, b: int, n: int, s: int, t: int, h: int, hv: int | None = None):
    """Q [B,N,S,H], K [B,N,H,T] and V [B,N,T,Hv] as graph inputs."""
    hv = hv or h
    q = net.input("q", net.uniform([b, n, s, h]))
    k = net.input("k", net.uniform([b, n, h, t]))
    v = net.input("v", net.uniform([b, n, t, hv]))
    return q, k, v


def _scale(net: Net, h: int) -> str:
    return net.const("scale", np.array(1.0 / np.sqrt(h)))


def _key_mask(net: Net, b: int, t: int, fill: float) -> str:
    """The additive padding mask [B,1,1,T] of a BERT export, computed in the
    graph from an int64 attention mask: (1 - mask) * fill."""
    mask = net.rng.integers(0, 2, size=[b, t]).astype(np.int64)
    mask[:, 0] = 1
    ids = net.input("attention_mask", mask)
    wide = net.node("Unsqueeze", [ids, net.const("mask_axes", np.array([1, 2]))])
    as_float = net.node("Cast", [wide], to=np_to_onnx_type(net.calc))
    inverted = net.node("Sub", [net.const("one", np.array(1.0)), as_float])
    return net.node("Mul", [inverted, net.const("mask_fill", np.array(fill))])


def vit(net: Net):
    """ViT-B: the plain scaled form, 197 tokens."""
    b, n, s, h = 1, 12, 197, 64
    q, k, v = _qkv(net, b, n, s, s, h)
    scores = net.node("Mul", [net.node("MatMul", [q, k]), _scale(net, h)])
    net.output(net.node("MatMul", [net.softmax(scores), v]), [b, n, s, h])


def bert(net: Net):
    """BERT: scores divided by sqrt(H), plus the padding mask
    (1 - mask) * -10000 as [B,1,1,T]."""
    b, n, s, h = 2, 12, 128, 64
    q, k, v = _qkv(net, b, n, s, s, h)
    scores = net.node(
        "Div", [net.node("MatMul", [q, k]), net.const("sqrt_h", np.array(np.sqrt(h)))]
    )
    scores = net.node("Add", [scores, _key_mask(net, b, s, -10000.0)])
    net.output(net.node("MatMul", [net.softmax(scores), v]), [b, n, s, h])


def gpt2(net: Net):
    """GPT-2: scores divided by sqrt(H), then a Where on the constant lower
    triangle that fills the later keys with -10000."""
    b, n, s, h = 2, 12, 64, 64
    q, k, v = _qkv(net, b, n, s, s, h)
    scores = net.node(
        "Div", [net.node("MatMul", [q, k]), net.const("sqrt_h", np.array(np.sqrt(h)))]
    )
    lower = net.const("lower", np.tril(np.ones([1, 1, s, s], dtype=bool)))
    scores = net.node(
        "Where", [lower, scores, net.const("masked_bias", np.array(-10000.0))]
    )
    net.output(net.node("MatMul", [net.softmax(scores), v]), [b, n, s, h])


def causal_added(net: Net):
    """A constant causal mask (0 / lowest value) added to the scaled scores."""
    b, n, s, h = 2, 4, 48, 32
    q, k, v = _qkv(net, b, n, s, s, h)
    scores = net.node("Mul", [net.node("MatMul", [q, k]), _scale(net, h)])
    lowest = float(np.finfo(np.float16).min)
    mask = np.triu(np.full([1, 1, s, s], lowest), k=1)
    scores = net.node("Add", [scores, net.const("causal", mask)])
    net.output(net.node("MatMul", [net.softmax(scores), v]), [b, n, s, h])


def t5(net: Net):
    """T5: no scale, a position bias [1,N,S,T] and a padding mask."""
    b, n, s, h = 2, 8, 96, 64
    q, k, v = _qkv(net, b, n, s, s, h)
    bias = net.input("position_bias", net.uniform([1, n, s, s], bound=2.0))
    scores = net.node("Add", [net.node("MatMul", [q, k]), bias])
    scores = net.node("Add", [scores, _key_mask(net, b, s, -3.0e4)])
    net.output(net.node("MatMul", [net.softmax(scores), v]), [b, n, s, h])


def swin(net: Net):
    """Swin: Q scaled in front of the product, a relative-position bias, and
    the shifted-window mask added to the scores viewed as
    [images, windows, heads, S, T]."""
    images, windows, n, s, h = 2, 4, 3, 49, 32
    b = images * windows
    q, k, v = _qkv(net, b, n, s, s, h)
    scores = net.node("MatMul", [net.node("Mul", [q, _scale(net, h)]), k])
    bias = net.const("relative_position_bias", net.uniform([1, n, s, s], bound=2.0))
    scores = net.node("Add", [scores, bias])
    window = np.where(
        net.rng.integers(0, 4, size=[1, windows, 1, s, s]) == 0, -100.0, 0.0
    )
    window[..., 0] = 0.0
    mask = net.const("window_mask", window)
    scores = net.reshape(scores, [images, windows, n, s, s])
    scores = net.reshape(net.node("Add", [scores, mask]), [b, n, s, s])
    net.output(net.node("MatMul", [net.softmax(scores), v]), [b, n, s, h])


def swin_v2(net: Net):
    """SwinV2 cosine attention: the scores times a logit scale for each head,
    plus a relative-position bias."""
    b, n, s, h = 4, 6, 64, 32
    q, k, v = _qkv(net, b, n, s, s, h)
    logit_scale = net.const("logit_scale", net.rng.uniform(5.0, 20.0, [n, 1, 1]))
    scores = net.node("Mul", [net.node("MatMul", [q, k]), logit_scale])
    scores = net.node("Mul", [scores, net.const("cosine", np.array(1.0 / h))])
    bias = net.const("relative_position_bias", net.uniform([1, n, s, s], bound=2.0))
    scores = net.node("Add", [scores, bias])
    net.output(net.node("MatMul", [net.softmax(scores), v]), [b, n, s, h])


def q_scale_enlarges(net: Net):
    """A scalar above 1 on Q in front of the product. The kernel keeps it
    there, as a prologue of Q: behind the product it would scale a product
    that can underflow to zero where the graph has a score."""
    b, n, s, h = 2, 4, 32, 32
    q = net.input("q", net.uniform([b, n, s, h], bound=0.125))
    k = net.input("k", net.uniform([b, n, h, s]))
    v = net.input("v", net.uniform([b, n, s, h]))
    scaled = net.node("Mul", [q, net.const("gain", np.array(4.0))])
    scores = net.node("Mul", [net.node("MatMul", [scaled, k]), _scale(net, h)])
    net.output(net.node("MatMul", [net.softmax(scores), v]), [b, n, s, h])


def tensor_scale_then_enlarge(net: Net):
    """A logit scale for each head, then a scalar above 1 on the scores: the
    kernel keeps the order of the graph, tensor scale first."""
    b, n, s, h = 2, 4, 32, 32
    q, k, v = _qkv(net, b, n, s, s, h)
    logit_scale = net.const("logit_scale", net.rng.uniform(0.02, 0.1, [n, 1, 1]))
    scores = net.node("Mul", [net.node("MatMul", [q, k]), logit_scale])
    scores = net.node("Mul", [scores, net.const("gain", np.array(4.0))])
    net.output(net.node("MatMul", [net.softmax(scores), v]), [b, n, s, h])


def _sam(net: Net, groups: int, side: int, h: int):
    """SAM image encoder: rank-3 operands, and a decomposed relative-position
    bias (rel_h and rel_w) added to the scores viewed as [G, h, w, h, w]."""
    s = side * side
    q = net.input("q", net.uniform([groups, s, h]))
    k = net.input("k", net.uniform([groups, h, s]))
    v = net.input("v", net.uniform([groups, s, h]))
    rel_h = net.input("rel_h", net.uniform([groups, side, side, side, 1], bound=2.0))
    rel_w = net.input("rel_w", net.uniform([groups, side, side, 1, side], bound=2.0))
    scores = net.node("MatMul", [net.node("Mul", [q, _scale(net, h)]), k])
    scores = net.reshape(scores, [groups, side, side, side, side])
    scores = net.node("Add", [net.node("Add", [scores, rel_h]), rel_w])
    scores = net.reshape(scores, [groups, s, s])
    net.output(net.node("MatMul", [net.softmax(scores), v]), [groups, s, h])


def sam_window(net: Net):
    """A windowed SAM block: 14 x 14 tokens, 12 heads folded into the batch."""
    _sam(net, groups=12, side=14, h=64)


def sam_global(net: Net):
    """A global SAM block at 32 x 32 = 1024 tokens."""
    _sam(net, groups=2, side=32, h=64)


def softmax_f32(net: Net):
    """A mixed-precision export: the scaled and masked scores are cast to f32
    for the softmax and the probabilities are cast back."""
    b, n, s, h = 2, 4, 64, 32
    q, k, v = _qkv(net, b, n, s, s, h)
    scores = net.node("Mul", [net.node("MatMul", [q, k]), _scale(net, h)])
    scores = net.node("Add", [scores, _key_mask(net, b, s, -10000.0)])
    net.output(net.node("MatMul", [net.softmax(scores, in_f32=True), v]), [b, n, s, h])


def mask_twice(net: Net):
    """One mask input added to the scores twice."""
    b, n, s, h = 2, 4, 32, 32
    q, k, v = _qkv(net, b, n, s, s, h)
    mask = net.input("mask", net.uniform([b, 1, 1, s], bound=3.0))
    scores = net.node("Mul", [net.node("MatMul", [q, k]), _scale(net, h)])
    scores = net.node("Add", [net.node("Add", [scores, mask]), mask])
    net.output(net.node("MatMul", [net.softmax(scores), v]), [b, n, s, h])


def bias_two_views(net: Net):
    """One bias input read through two views: as it is for each head, and
    transposed (keys and queries exchanged)."""
    b, n, s, h = 2, 4, 32, 32
    q, k, v = _qkv(net, b, n, s, s, h)
    bias = net.input("bias", net.uniform([n, s, s], bound=2.0))
    scores = net.node("Mul", [net.node("MatMul", [q, k]), _scale(net, h)])
    scores = net.node("Add", [scores, net.reshape(bias, [1, n, s, s])])
    flipped = net.node("Transpose", [bias], perm=[0, 2, 1])
    scores = net.node("Add", [scores, net.reshape(flipped, [1, n, s, s])])
    net.output(net.node("MatMul", [net.softmax(scores), v]), [b, n, s, h])


def key_transposed(net: Net):
    """K given as [B,N,T,H] with a Transpose in front of the product, and
    more keys than queries."""
    b, n, s, t, h = 2, 4, 24, 40, 32
    q = net.input("q", net.uniform([b, n, s, h]))
    k = net.input("k", net.uniform([b, n, t, h]))
    v = net.input("v", net.uniform([b, n, t, 16]))
    k = net.node("Transpose", [k], perm=[0, 1, 3, 2])
    scores = net.node("Mul", [net.node("MatMul", [q, k]), _scale(net, h)])
    net.output(net.node("MatMul", [net.softmax(scores), v]), [b, n, s, 16])


def heads_folded(net: Net):
    """Heads folded into the batch between the products: the softmax and the
    second product read [B*N, S, T]."""
    b, n, s, h = 2, 4, 32, 32
    q = net.input("q", net.uniform([b, n, s, h]))
    k = net.input("k", net.uniform([b, n, h, s]))
    v = net.input("v", net.uniform([b * n, s, h]))
    scores = net.node("Mul", [net.node("MatMul", [q, k]), _scale(net, h)])
    scores = net.reshape(scores, [b * n, s, s])
    net.output(net.node("MatMul", [net.softmax(scores), v]), [b * n, s, h])


def masked_fill(net: Net):
    """A masked_fill export: Where(Equal(mask, 0), -inf, scores) on a padding
    mask [B,1,1,T]."""
    b, n, s, h = 2, 4, 48, 32
    q, k, v = _qkv(net, b, n, s, s, h)
    mask = net.rng.integers(0, 2, size=[b, 1, 1, s]).astype(np.int64)
    mask[..., 0] = 1
    padded = net.node(
        "Equal",
        [net.input("mask", mask), net.const("zero", np.array(0, dtype=np.int64))],
    )
    scores = net.node("Mul", [net.node("MatMul", [q, k]), _scale(net, h)])
    scores = net.node("Where", [padded, net.const("fill", np.array(-np.inf)), scores])
    net.output(net.node("MatMul", [net.softmax(scores), v]), [b, n, s, h])


def keep_flags(net: Net):
    """A Where that keeps the scores where a bool mask [B,1,S,T] is set and
    fills the rest with -inf."""
    b, n, s, h = 2, 4, 32, 32
    q, k, v = _qkv(net, b, n, s, s, h)
    keep = net.rng.integers(0, 2, size=[b, 1, s, s]).astype(bool)
    keep[..., 0] = True
    scores = net.node("Mul", [net.node("MatMul", [q, k]), _scale(net, h)])
    scores = net.node(
        "Where", [net.input("keep", keep), scores, net.const("fill", np.array(-np.inf))]
    )
    net.output(net.node("MatMul", [net.softmax(scores), v]), [b, n, s, h])


def _masked_fill(net: Net, fill: float):
    b, n, s, h = 2, 4, 48, 32
    q, k, v = _qkv(net, b, n, s, s, h)
    mask = net.rng.integers(0, 2, size=[b, 1, 1, s]).astype(np.int64)
    mask[..., 0] = 1
    padded = net.node(
        "Equal",
        [net.input("mask", mask), net.const("zero", np.array(0, dtype=np.int64))],
    )
    scores = net.node("Mul", [net.node("MatMul", [q, k]), _scale(net, h)])
    scores = net.node("Where", [padded, net.const("fill", np.array(fill)), scores])
    net.output(net.node("MatMul", [net.softmax(scores), v]), [b, n, s, h])


def masked_fill_lowest(net: Net):
    """A masked_fill with the lowest value of the type (torch.finfo.min). The
    kernel keeps the selection, so a finite fill value is the score of a
    masked key as it is in the graph."""
    _masked_fill(net, float(np.finfo(net.dtype).min))


def masked_fill_weak(net: Net):
    """A fill value that does not mask a key: the selection gives it all the
    same, and the filled keys keep a weight."""
    _masked_fill(net, 0.5)


def masked_fill_non_finite_score(net: Net):
    """A masked key whose score is not finite, next to valid keys. Q holds
    one large value and the K of a masked key holds it too, so their product
    overflows the type of the model (f32 in the kernel for an f32 model; the
    f16 MatMul of the default path for an f16 model). The Where replaces that
    score by -inf whatever it holds; an addition of -inf would give NaN."""
    b, n, s, h = 2, 4, 32, 32
    big = 200.0 if net.dtype == F16 else 3.0e19
    mask = net.rng.integers(0, 2, size=[b, 1, 1, s]).astype(np.int64)
    mask[..., 0] = 1
    keys = net.uniform([b, n, h, s]) / big
    keys = np.where(mask == 0, big, keys)
    q = net.input("q", np.full([b, n, s, h], big))
    k = net.input("k", keys)
    v = net.input("v", net.uniform([b, n, s, h]))
    padded = net.node(
        "Equal",
        [net.input("mask", mask), net.const("zero", np.array(0, dtype=np.int64))],
    )
    scores = net.node("Mul", [net.node("MatMul", [q, k]), _scale(net, h)])
    scores = net.node("Where", [padded, net.const("fill", np.array(-np.inf)), scores])
    net.output(net.node("MatMul", [net.softmax(scores), v]), [b, n, s, h])


def masked_fill_viewed(net: Net):
    """A masked_fill on a bool mask [B,T] that a Reshape takes to [B,1,1,T],
    as an exporter unsqueezes a padding mask. The kernel reads the mask
    through that view, so its argument is the bool tensor itself."""
    b, n, s, h = 2, 4, 48, 32
    q, k, v = _qkv(net, b, n, s, s, h)
    padded = net.rng.integers(0, 2, size=[b, s]).astype(bool)
    padded[..., 0] = False
    padded = net.reshape(net.input("padded", padded), [b, 1, 1, s])
    scores = net.node("Mul", [net.node("MatMul", [q, k]), _scale(net, h)])
    scores = net.node("Where", [padded, net.const("fill", np.array(-np.inf)), scores])
    net.output(net.node("MatMul", [net.softmax(scores), v]), [b, n, s, h])


def _causal_masked_fill(net: Net, causal_fill: float):
    b, n, s, h = 2, 4, 48, 32
    q, k, v = _qkv(net, b, n, s, s, h)
    mask = net.rng.integers(0, 2, size=[b, 1, 1, s]).astype(np.int64)
    # Key 0 stays valid, so every query sees a valid key.
    mask[..., 0] = 1
    padded = net.node(
        "Equal",
        [net.input("mask", mask), net.const("zero", np.array(0, dtype=np.int64))],
    )
    scores = net.node("Mul", [net.node("MatMul", [q, k]), _scale(net, h)])
    causal = np.triu(np.full([1, 1, s, s], causal_fill), k=1)
    scores = net.node("Add", [scores, net.const("causal", causal)])
    scores = net.node("Where", [padded, net.const("fill", np.array(-np.inf)), scores])
    net.output(net.node("MatMul", [net.softmax(scores), v]), [b, n, s, h])


def causal_masked_fill(net: Net):
    """A constant causal mask that fills with -inf, added to the scores, and
    a masked_fill with -inf on a padding mask [B,1,1,T]: both drop their
    keys, so the causal mask is the kernel's own next to the flags."""
    _causal_masked_fill(net, -np.inf)


def causal_finite_fill_masked_fill(net: Net):
    """The same with the lowest value as the fill of the causal mask: the
    kernel drops the keys behind the query all the same. Every query here
    sees a valid key; a row without one is a documented difference."""
    _causal_masked_fill(net, float(np.finfo(np.float16).min))


def causal_then_unmasking_fill(net: Net):
    """A constant causal mask added to the scores, then a Where on run-time
    flags that fills with 0: a flagged key behind the query has a score again.
    The causal mask of the kernel would drop it, so the triangle is a term of
    the kernel here, in front of the selection."""
    b, n, s, h = 2, 4, 32, 32
    q, k, v = _qkv(net, b, n, s, s, h)
    flags = net.rng.integers(0, 2, size=[b, 1, 1, s]).astype(bool)
    scores = net.node("Mul", [net.node("MatMul", [q, k]), _scale(net, h)])
    causal = np.triu(np.full([1, 1, s, s], -np.inf), k=1)
    scores = net.node("Add", [scores, net.const("causal", causal)])
    scores = net.node(
        "Where", [net.input("flags", flags), net.const("fill", np.array(0.0)), scores]
    )
    net.output(net.node("MatMul", [net.softmax(scores), v]), [b, n, s, h])


def two_blocks(net: Net):
    """Two identical blocks in a row: the second reads the first as its Q."""
    b, n, s, h = 2, 4, 32, 32
    q, k, v = _qkv(net, b, n, s, s, h)
    k2 = net.input("k2", net.uniform([b, n, h, s]))
    v2 = net.input("v2", net.uniform([b, n, s, h]))
    scale = _scale(net, h)
    for keys, values in ((k, v), (k2, v2)):
        scores = net.node("Mul", [net.node("MatMul", [q, keys]), scale])
        q = net.node("MatMul", [net.softmax(scores), values])
    net.output(q, [b, n, s, h])


def large_scores(net: Net):
    """Scores beyond the f16 range. Q and K hold small integers, so the
    products are exact in f16; the scale takes them to 2^17 and the two masks
    sum to -60000. The scaled scores do not fit f16; in f32 they are exact, so
    each row is its largest score (or an even split of a tie)."""
    b, n, s, h = 2, 2, 16, 16
    q = net.input("q", net.rng.integers(-4, 5, size=[b, n, s, h]).astype(np.float64))
    k = net.input("k", net.rng.integers(-4, 5, size=[b, n, h, s]).astype(np.float64))
    v = net.input("v", net.uniform([b, n, s, h]))
    mask = net.rng.integers(0, 2, size=[b, 1, 1, s]) * -30000.0
    mask[..., 0] = 0.0
    mask = net.input("mask", mask)
    scores = net.node(
        "Mul", [net.node("MatMul", [q, k]), net.const("scale", np.array(512.0))]
    )
    scores = net.node("Add", [net.node("Add", [scores, mask]), mask])
    net.output(net.node("MatMul", [net.softmax(scores), v]), [b, n, s, h])


# The forms the fusion must leave as the ops they are.


def probabilities_output(net: Net):
    """The probabilities are a graph output too, so they must exist."""
    b, n, s, h = 2, 4, 32, 32
    q, k, v = _qkv(net, b, n, s, s, h)
    scores = net.node("Mul", [net.node("MatMul", [q, k]), _scale(net, h)])
    probabilities = net.softmax(scores)
    net.output(net.node("MatMul", [probabilities, v]), [b, n, s, h])
    net.output(probabilities, [b, n, s, s], name="p")


def probabilities_transposed(net: Net):
    """The second product reads the transposed probabilities: it sums over
    the queries, which the softmax did not normalize."""
    b, n, s, h = 2, 4, 32, 32
    q, k, v = _qkv(net, b, n, s, s, h)
    scores = net.node("Mul", [net.node("MatMul", [q, k]), _scale(net, h)])
    probabilities = net.node("Transpose", [net.softmax(scores)], perm=[0, 1, 3, 2])
    net.output(net.node("MatMul", [probabilities, v]), [b, n, s, h])


def dynamic_batch(net: Net):
    """A symbolic batch dimension."""
    b, n, s, h = 2, 4, 32, 32
    q = net.input("q", net.uniform([b, n, s, h]), shape=["B", n, s, h])
    k = net.input("k", net.uniform([b, n, h, s]), shape=["B", n, h, s])
    v = net.input("v", net.uniform([b, n, s, h]), shape=["B", n, s, h])
    scores = net.node("Mul", [net.node("MatMul", [q, k]), _scale(net, h)])
    net.output(net.node("MatMul", [net.softmax(scores), v]), ["B", n, s, h])


@dataclass(frozen=True)
class Family:
    build: Callable[[Net], None]
    # The attention kernel dispatches of the model.
    kernels: int = 1
    # The inputs of the attention kernel; None when views or pointwise ops
    # around the attention make it depend on the planner.
    kernel_inputs: int | None = None
    dtypes: tuple = (F16, F32)


FAMILIES = {
    "vit": Family(vit, kernel_inputs=3),
    "bert": Family(bert),
    # Q, K and V only: the causal mask is the kernel's own.
    "gpt2": Family(gpt2, kernel_inputs=3),
    "causal_added": Family(causal_added, kernel_inputs=3),
    "t5": Family(t5),
    "swin": Family(swin),
    "swin_v2": Family(swin_v2),
    "tensor_scale_then_enlarge": Family(tensor_scale_then_enlarge),
    "q_scale_enlarges": Family(q_scale_enlarges),
    "sam_window": Family(sam_window),
    "sam_global": Family(sam_global),
    "softmax_f32": Family(softmax_f32, dtypes=(F16,)),
    "mask_twice": Family(mask_twice),
    "bias_two_views": Family(bias_two_views),
    "key_transposed": Family(key_transposed),
    "heads_folded": Family(heads_folded),
    "masked_fill": Family(masked_fill),
    "keep_flags": Family(keep_flags),
    # The Where stays a selection in the kernel: any fill value, and a score
    # that is not finite under the mask.
    "masked_fill_lowest": Family(masked_fill_lowest),
    "masked_fill_weak": Family(masked_fill_weak),
    "masked_fill_non_finite_score": Family(masked_fill_non_finite_score),
    "masked_fill_viewed": Family(masked_fill_viewed),
    # The causal mask is the kernel's own next to the flags.
    "causal_masked_fill": Family(causal_masked_fill),
    "causal_finite_fill_masked_fill": Family(causal_finite_fill_masked_fill),
    # The triangle is a term in front of the selection, not the causal mask
    # of the kernel.
    "causal_then_unmasking_fill": Family(causal_then_unmasking_fill),
    "two_blocks": Family(two_blocks, kernels=2),
    "large_scores": Family(large_scores, dtypes=(F16,)),
}

UNFUSED = {
    "probabilities_output": probabilities_output,
    "probabilities_transposed": probabilities_transposed,
    "dynamic_batch": dynamic_batch,
}

_CASES = [
    pytest.param(family, dtype, id=f"{name}-{dtype_name}")
    for name, family in FAMILIES.items()
    for dtype_name, dtype in DTYPES.items()
    if dtype in family.dtypes
]


class _Pieces:
    """Runs one model and asserts where its attention ran."""

    def __init__(self, model_runner, rocmlir_fusion):
        self._runner = model_runner
        self._fusion = rocmlir_fusion

    @property
    def on_rocmlir(self) -> bool:
        return self._fusion.active

    def run(self, build: Callable[[Net], None], dtype: np.dtype):
        model, reference = Net(dtype, reference=False), Net(dtype, reference=True)
        build(model)
        build(reference)
        self._fusion.start()
        return self._runner.run_sample(
            model.model(),
            model.feeds,
            reference="cpu",
            reference_model=reference.model(),
        )

    def assert_one_kernel(self, family: Family):
        """Each compile ran the attention as rocMLIR attention kernels alone."""
        for compiled in self._fusion.compiles():
            assert not compiled.fallbacks, (
                f"rocMLIR failed to compile a kernel: {compiled.fallbacks}"
            )
            kernels = compiled.kernels_anchored_on(_ATTENTION)
            on_host = {
                op: count
                for op, count in compiled.host_ops.items()
                if op in (_SOFTMAX, _ATTENTION, "hip.matmul")
            }
            assert len(kernels) == family.kernels and not on_host, (
                f"expected {family.kernels} rocMLIR attention kernel(s) and no "
                f"softmax or matmul on the host; the fusion report shows "
                f"{len(kernels)} kernel(s) and the host ops {on_host}"
            )
            for kernel in kernels:
                assert kernel["ops"].get(_SOFTMAX) == 1
                if family.kernel_inputs is not None:
                    assert len(kernel["inputs"]) == family.kernel_inputs, (
                        f"the attention kernel reads {kernel['inputs']}"
                    )

    def assert_unfused(self):
        """No compile holds an attention kernel."""
        for compiled in self._fusion.compiles():
            assert not compiled.fallbacks
            assert not compiled.kernels_anchored_on(_ATTENTION)
            assert not compiled.host_ops.get(_ATTENTION, 0)


@pytest.fixture
def pieces(model_runner, rocmlir_fusion, monkeypatch):
    # The switch that keeps the ops apart must be off. These tests check the
    # kernel for each family, on small shapes, so the kernel is taken also
    # where it does not pay. The profitability rule applies to an attention
    # in pieces only; test/lit/Dialect/hip-fuse-rocmlir-attention-choice.mlir
    # and RocMlirAttentionProfitUnit check it.
    monkeypatch.delenv("HIPDNN_EP_ROCMLIR_NO_ATTENTION", raising=False)
    rocmlir_fusion.force_attention()
    return _Pieces(model_runner, rocmlir_fusion)


class TestAttentionPiecesKernel:
    @pytest.mark.parametrize("family,dtype", _CASES)
    def test_family(self, pieces, family, dtype):
        """The ops of a family run as one rocMLIR attention kernel."""
        actual, expected = pieces.run(family.build, dtype)
        if pieces.on_rocmlir:
            pieces.assert_one_kernel(family)
        compare_outputs(actual, expected, **_TOLERANCE[dtype])


class TestAttentionPiecesUnfused:
    @pytest.mark.parametrize("build", UNFUSED.values(), ids=UNFUSED.keys())
    @pytest.mark.parametrize("dtype", [F16, F32], ids=["f16", "f32"])
    def test_stays_apart(self, pieces, build, dtype):
        """A form that is not one attention stays as its ops and is right."""
        actual, expected = pieces.run(build, dtype)
        if pieces.on_rocmlir:
            pieces.assert_unfused()
        compare_outputs(actual, expected, **_TOLERANCE[dtype])

    def test_switch_keeps_the_ops_apart(self, pieces, monkeypatch):
        """HIPDNN_EP_ROCMLIR_NO_ATTENTION=1 leaves a supported form as two
        matmul kernels and a host softmax."""
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_NO_ATTENTION", "1")
        actual, expected = pieces.run(bert, F16)
        if pieces.on_rocmlir:
            pieces.assert_unfused()
            for compiled in pieces._fusion.compiles():
                assert compiled.host_ops.get(_SOFTMAX) == 1
        compare_outputs(actual, expected, **_TOLERANCE[F16])
