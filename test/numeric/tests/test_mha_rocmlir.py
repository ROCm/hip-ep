#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""com.microsoft.MultiHeadAttention as a rocMLIR attention kernel.

With the rocMLIR path on, a MultiHeadAttention that a rocMLIR attention kernel
takes is outlined into a kernel of its own; every other form stays on the HIP
runtime kernel. ``FORMS`` holds one entry per supported form, and each test of
it asserts, from the fusion report, that the operation ran as one rocMLIR
attention kernel and was not left to the runtime. ``RUNTIME_FORMS`` holds forms
the kernel does not take, which must stay on the runtime.

The same tests run on the default path (rocMLIR off), where the HIP runtime
runs the operation. The runtime implements a subset (``_hip_runtime_gap``); a
form outside it is an expected failure there.

Reference: ONNX Runtime CPU. Its MultiHeadAttention rejects the packed
layouts, and for f16 it computes in f16, so the reference is an equivalent
graph: every float input is cast to f32, a packed operand is split into
separate Q, K and V, a float32 MultiHeadAttention runs, and the result is cast
back. It also rejects a value split into heads of another size than the key's;
the reference then joins the heads of K and V again.

The bf16 models take and return f32 and cast to and from bf16 around the
operation, because onnxruntime's Python binding does not take a bf16 numpy
array with every numpy version.

No input of ``FORMS`` masks every key that a query sees. For such a row ONNX
Runtime returns the softmax of the unmasked scores, and under a causal mask
the keys behind the query take the weight; ``TestRowsWithoutAValidKey``
checks those rows, and ``TestRowsWithoutAVisibleKey`` the ones where the
kernel differs by design.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import ml_dtypes
import numpy as np
import onnxruntime as ort
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

F16 = np.dtype(np.float16)
F32 = np.dtype(np.float32)
BF16 = np.dtype(ml_dtypes.bfloat16)
DTYPES = {"f16": F16, "f32": F32, "bf16": BF16}

# The kernel reads f16 or bf16 operands, widens the scores to f32 before the
# scale and the softmax, and stores f16 or bf16. Against the f32 reference,
# rounded to the stored type, the results differ by at most one unit in the
# last place of that type for values in [1, 2): 2^-10 for f16, 2^-7 for bf16
# (the HIP runtime kernel, f16 only, stays within the same unit). The limits
# allow four units. For f32 the difference is the order of the sums.
_TOLERANCE = {
    F32: dict(atol=1e-5, rtol=1e-5, cos_threshold=0.99999),
    F16: dict(atol=4e-3, rtol=4e-3, cos_threshold=0.9999),
    BF16: dict(atol=3e-2, rtol=3e-2, cos_threshold=0.9999),
}

_ATTENTION_OP = "hip.multi_head_attention"


@dataclass(frozen=True)
class Form:
    """One MultiHeadAttention node. B batch, S queries, T keys, N heads."""

    batch: int = 2
    seq_q: int = 8
    # None: as many keys as queries.
    seq_kv: int | None = None
    heads: int = 4
    head: int = 16
    # Head size of the value; None: `head`.
    head_v: int | None = None
    # separate: query [B,S,D], key [B,T,D], value [B,T,Dv]
    # split_heads: key [B,N,T,H], value [B,N,T,Hv]
    # packed_qkv: query [B,S,N,3,H]
    # packed_kv: query [B,S,D], key [B,T,N,2,H]
    layout: str = "separate"
    # One graph input is the query, the key and the value.
    shared_qkv: bool = False
    # None: the attribute is absent, 1/sqrt(head).
    scale: float | None = None
    # Projection bias [D + D + Dv].
    bias: bool = False
    # (one per batch, one per head); False broadcasts that axis.
    attention_bias: tuple[bool, bool] | None = None
    # lengths [B], per_key [B,T] or per_query_key [B,S,T].
    mask: str | None = None
    mask_filter_value: float | None = None
    causal: bool = False
    # The sequence dimensions are symbolic in the model.
    dynamic_sequence: bool = False
    # The batch dimension is symbolic in the model.
    dynamic_batch: bool = False

    @property
    def keys(self) -> int:
        return self.seq_kv if self.seq_kv is not None else self.seq_q

    @property
    def hidden(self) -> int:
        return self.heads * self.head

    @property
    def hidden_v(self) -> int:
        return self.heads * (self.head_v if self.head_v is not None else self.head)


# Every form a rocMLIR attention kernel takes.
FORMS = {
    "self": Form(),
    "cross": Form(seq_kv=6),
    "cross_other_value_size": Form(seq_q=4, seq_kv=6, head_v=8),
    "explicit_scale": Form(scale=0.3),
    "projection_bias": Form(seq_kv=6, head_v=8, bias=True),
    # With a projection bias: an attention_bias alone on separate K and V of
    # one hidden size is imported as hip.gqa (GQA_FORMS).
    "attention_bias": Form(seq_kv=6, bias=True, attention_bias=(True, True)),
    "attention_bias_one_batch": Form(seq_kv=6, bias=True, attention_bias=(False, True)),
    "attention_bias_one_head": Form(seq_kv=6, bias=True, attention_bias=(True, False)),
    "attention_bias_one_of_each": Form(
        seq_kv=6, bias=True, attention_bias=(False, False)
    ),
    # A value of another hidden size than the key keeps the operation too.
    "attention_bias_other_value_size": Form(
        seq_kv=6, head_v=8, attention_bias=(True, True)
    ),
    # Lengths with a filter value that masks (at most -10000, the default
    # too) become the kernel's lastValidKVIndex, also under a causal mask;
    # with a smaller value (lengths_mild_filter) they are a body input.
    "lengths": Form(batch=3, seq_kv=6, mask="lengths"),
    "lengths_neg_inf_filter": Form(
        batch=3, seq_kv=6, mask="lengths", mask_filter_value=float("-inf")
    ),
    "lengths_large_filter": Form(batch=3, mask="lengths", mask_filter_value=-30000.0),
    "lengths_mild_filter": Form(batch=3, mask="lengths", mask_filter_value=-2.0),
    "key_mask": Form(seq_kv=6, mask="per_key"),
    "key_mask_mild_filter": Form(seq_kv=6, mask="per_key", mask_filter_value=-2.0),
    "query_key_mask": Form(seq_kv=6, mask="per_query_key"),
    "causal": Form(causal=True),
    "causal_lengths": Form(batch=3, causal=True, mask="lengths"),
    "causal_key_mask": Form(causal=True, mask="per_key"),
    # The causal mask is the kernel's next to every mask and filter value.
    "causal_lengths_neg_inf_filter": Form(
        batch=3, causal=True, mask="lengths", mask_filter_value=float("-inf")
    ),
    "causal_key_mask_lowest_filter": Form(
        causal=True, mask="per_key", mask_filter_value=float(np.finfo(np.float32).min)
    ),
    "lengths_lowest_filter": Form(
        batch=3,
        seq_kv=6,
        mask="lengths",
        mask_filter_value=float(np.finfo(np.float32).min),
    ),
    "packed_qkv": Form(layout="packed_qkv"),
    "packed_qkv_bias_causal": Form(layout="packed_qkv", bias=True, causal=True),
    # A packed key takes no projection bias.
    "packed_kv": Form(seq_kv=6, layout="packed_kv"),
    "packed_kv_key_mask": Form(seq_kv=6, layout="packed_kv", mask="per_key"),
    "split_heads": Form(seq_kv=6, layout="split_heads"),
    # Only the query takes the projection bias: K and V arrive projected.
    "split_heads_bias": Form(seq_kv=6, layout="split_heads", bias=True),
    "split_heads_other_value_size": Form(seq_kv=6, layout="split_heads", head_v=8),
    "shared_qkv": Form(shared_qkv=True),
    "one_batch": Form(batch=1),
    "many_batches": Form(batch=5, seq_kv=6),
    "one_head": Form(heads=1, head=32),
    "many_heads": Form(heads=32, head=8),
    "one_query": Form(seq_q=1, seq_kv=8),
    # A single query is never masked, so the flag has no effect.
    "one_query_unidirectional": Form(seq_q=1, seq_kv=8, causal=True),
    "one_key": Form(seq_kv=1),
    "vit_size": Form(batch=1, seq_q=197, heads=12, head=64),
    "bert_size_lengths": Form(batch=2, seq_q=128, heads=12, head=64, mask="lengths"),
    "bert_size_key_mask": Form(batch=2, seq_q=128, heads=12, head=64, mask="per_key"),
    "llama_size_causal": Form(batch=1, seq_q=128, heads=32, head=128, causal=True),
    # Every feature at once, on each operand layout. The causal mask and the
    # lengths are the kernel's own (causal, lastValidKVIndex).
    "all_features_native": Form(
        batch=3,
        head_v=8,
        scale=0.2,
        bias=True,
        attention_bias=(False, True),
        mask="lengths",
        mask_filter_value=float("-inf"),
        causal=True,
    ),
    "all_features_body": Form(
        batch=3,
        seq_q=4,
        seq_kv=6,
        head_v=8,
        scale=0.2,
        bias=True,
        attention_bias=(True, False),
        mask="per_query_key",
        mask_filter_value=-3.0,
    ),
    "all_features_packed_qkv": Form(
        batch=3,
        layout="packed_qkv",
        scale=0.2,
        bias=True,
        attention_bias=(False, True),
        mask="lengths",
        causal=True,
    ),
    "all_features_packed_kv": Form(
        batch=3,
        seq_q=4,
        seq_kv=6,
        layout="packed_kv",
        scale=0.2,
        attention_bias=(True, False),
        mask="per_query_key",
        mask_filter_value=-3.0,
    ),
    "all_features_split_heads": Form(
        batch=3,
        seq_q=4,
        seq_kv=6,
        layout="split_heads",
        scale=0.2,
        bias=True,
        attention_bias=(False, False),
        mask="per_key",
    ),
}

# Forms a rocMLIR attention kernel does not take: they stay on the HIP runtime.
RUNTIME_FORMS = {
    "dynamic_sequence": Form(dynamic_sequence=True),
    "dynamic_sequence_causal": Form(dynamic_sequence=True, causal=True),
    "dynamic_sequence_packed_qkv": Form(dynamic_sequence=True, layout="packed_qkv"),
    "dynamic_sequence_packed_kv": Form(
        dynamic_sequence=True, seq_kv=6, layout="packed_kv"
    ),
    # The operation leaves its last query unmasked, the kernel's causal mask
    # does not, so the two agree only for as many queries as keys.
    "causal_more_keys_than_queries": Form(seq_q=4, seq_kv=6, causal=True),
}

# Forms that the import turns into hip.gqa and not hip.multi_head_attention
# (MultiHeadAttentionConversion.cpp, the full-history branch): a rank-4
# attention_bias of the element type of the query, rank-3 key and value of
# one type, no projection bias, key_padding_mask or past, one result and not
# unidirectional. hip.gqa is no rocMLIR anchor, so its runtime kernel runs
# them on both paths.
GQA_FORMS = {
    "attention_bias_alone": Form(attention_bias=(True, True)),
    "attention_bias_alone_cross": Form(seq_kv=6, attention_bias=(False, True)),
}

_GQA_OP = "hip.gqa"


def _hip_runtime_gap(form: Form, dtype: np.dtype) -> str | None:
    """Why the HIP runtime kernel does not run `form`; None when it does.

    Mirrors the checks of lib/Runtime/real/multi_head_attention.cpp.
    """
    if dtype != F16:
        return "only f16"
    # hip-unpack-attention-inputs separates packed operands for the runtime.
    if form.layout == "split_heads":
        return "no key and value split into heads"
    if form.attention_bias:
        return "no attention_bias"
    if form.hidden_v != form.hidden:
        return "value and query of one hidden size only"
    if form.causal and form.keys != form.seq_q:
        # The runtime masks key t > query s for every query, the last one
        # included; ONNX Runtime leaves the last query unmasked.
        return "unidirectional only with as many queries as keys"
    return None


def _io_dtype(dtype: np.dtype) -> np.dtype:
    """The float type of the graph inputs and outputs of a `dtype` model."""
    return F32 if dtype == BF16 else dtype


def _tensors(form: Form, dtype: np.dtype) -> dict[str, np.ndarray]:
    """The graph inputs of `form` by ONNX input name, in input order."""
    rng = np.random.default_rng(7)
    b, s, t, n, h = form.batch, form.seq_q, form.keys, form.heads, form.head
    hv = form.hidden_v // n

    def floats(shape, bound=1.0):
        return rng.uniform(-bound, bound, shape).astype(_io_dtype(dtype))

    tensors: dict[str, np.ndarray] = {}
    if form.layout == "packed_qkv":
        tensors["query"] = floats([b, s, n, 3, h])
    else:
        tensors["query"] = floats([b, s, n * h])
        if form.layout == "packed_kv":
            tensors["key"] = floats([b, t, n, 2, h])
        elif form.layout == "split_heads":
            tensors["key"] = floats([b, n, t, h])
            tensors["value"] = floats([b, n, t, hv])
        elif not form.shared_qkv:
            tensors["key"] = floats([b, t, n * h])
            tensors["value"] = floats([b, t, n * hv])
    if form.bias:
        tensors["bias"] = floats([2 * n * h + n * hv], bound=0.5)
    if form.mask == "lengths":
        lengths = rng.integers(1, t + 1, size=b)
        lengths[0] = t
        lengths[-1] = 1
        tensors["key_padding_mask"] = lengths.astype(np.int32)
    elif form.mask is not None:
        shape = [b, t] if form.mask == "per_key" else [b, s, t]
        mask = rng.integers(0, 2, size=shape)
        # Key 0 stays valid, so every query keeps a key, also under the
        # causal mask.
        mask[..., 0] = 1
        tensors["key_padding_mask"] = mask.astype(np.int32)
    if form.attention_bias is not None:
        per_batch, per_head = form.attention_bias
        tensors["attention_bias"] = floats(
            [b if per_batch else 1, n if per_head else 1, s, t], bound=2.0
        )
    return tensors


def _symbolic(form: Form, name: str, shape: list[int]) -> list:
    """`shape` with the batch and sequence dimensions named when the form asks so."""
    if not (form.dynamic_sequence or form.dynamic_batch):
        return shape
    assert name in ("query", "key", "value", "output")
    symbolic = list(shape)
    if form.dynamic_batch:
        symbolic[0] = "B"
    if form.dynamic_sequence:
        symbolic[1] = "S" if name in ("query", "output") else "T"
    return symbolic


_NODE_INPUTS = ["query", "key", "value", "bias", "key_padding_mask", "attention_bias"]


def _attention_node(form: Form, inputs: dict[str, str], output: str):
    """The MultiHeadAttention node reading `inputs` (ONNX input -> value)."""
    names = [inputs.get(name, "") for name in _NODE_INPUTS]
    while names and not names[-1]:
        names.pop()
    attributes = {"num_heads": form.heads}
    if form.scale is not None:
        attributes["scale"] = form.scale
    if form.mask_filter_value is not None:
        attributes["mask_filter_value"] = form.mask_filter_value
    if form.causal:
        attributes["unidirectional"] = 1
    return helper.make_node(
        "MultiHeadAttention", names, [output], domain="com.microsoft", **attributes
    )


def _graph_io(form: Form, dtype: np.dtype, tensors: dict[str, np.ndarray]):
    inputs = [
        helper.make_tensor_value_info(
            name, np_to_onnx_type(array.dtype), _symbolic(form, name, list(array.shape))
        )
        for name, array in tensors.items()
    ]
    output = helper.make_tensor_value_info(
        "output",
        np_to_onnx_type(_io_dtype(dtype)),
        _symbolic(form, "output", [form.batch, form.seq_q, form.hidden_v]),
    )
    return inputs, output


def _wiring(form: Form, tensors: dict[str, np.ndarray]) -> dict[str, str]:
    wiring = {name: name for name in tensors}
    if form.shared_qkv:
        wiring["key"] = wiring["value"] = "query"
    return wiring


_MS_OPSET = [helper.make_opsetid("com.microsoft", 1)]


def _cast(source: str, result: str, dtype: np.dtype):
    return helper.make_node("Cast", [source], [result], to=np_to_onnx_type(dtype))


def _model(form: Form, dtype: np.dtype, tensors: dict[str, np.ndarray]):
    """The model under test: one `dtype` MultiHeadAttention."""
    inputs, output = _graph_io(form, dtype, tensors)
    wiring = _wiring(form, tensors)
    if _io_dtype(dtype) == dtype:
        nodes = [_attention_node(form, wiring, "output")]
        return make_model_from_nodes(nodes, inputs, [output], extra_opsets=_MS_OPSET)

    nodes = []
    for name, array in tensors.items():
        if array.dtype.kind == "f":
            nodes.append(_cast(name, name + "_typed", dtype))
            wiring = {k: name + "_typed" if v == name else v for k, v in wiring.items()}
    nodes.append(_attention_node(form, wiring, "output_typed"))
    nodes.append(_cast("output_typed", "output", _io_dtype(dtype)))
    return make_model_from_nodes(nodes, inputs, [output], extra_opsets=_MS_OPSET)


def _reference_model(form: Form, dtype: np.dtype, tensors: dict[str, np.ndarray]):
    """The same computation as ONNX Runtime CPU runs it: f32, separate Q/K/V.

    Each float input is first rounded to `dtype`, as the operation under test
    reads it, and the f32 result is rounded to `dtype`.
    """
    inputs, output = _graph_io(form, dtype, tensors)
    nodes = []
    initializers = []
    wiring = _wiring(form, tensors)
    for name, array in tensors.items():
        if array.dtype.kind != "f" or dtype == F32:
            continue
        source = name
        if array.dtype != dtype:
            nodes.append(_cast(name, name + "_typed", dtype))
            source = name + "_typed"
        nodes.append(_cast(source, name + "_f32", F32))
        wiring = {k: name + "_f32" if v == name else v for k, v in wiring.items()}

    def constant(name: str, values) -> str:
        initializers.append(numpy_helper.from_array(np.array(values, np.int64), name))
        return name

    def unpack(packed: str, parts: list[str]):
        """[B, L, N, len(parts), H] -> one [B, L, N * H] per part."""
        # 0 copies the batch and the sequence length of the input.
        shape = constant(packed + "_shape", [0, 0, form.hidden])
        for index, part in enumerate(parts):
            nodes.append(
                helper.make_node(
                    "Gather",
                    [packed, constant(f"{part}_index", index)],
                    [f"{part}_heads"],
                    axis=3,
                )
            )
            nodes.append(
                helper.make_node("Reshape", [f"{part}_heads", shape], [f"{part}_part"])
            )
            wiring[part] = f"{part}_part"

    def join_heads(part: str, hidden: int):
        """[B, N, T, h] -> [B, T, N * h]."""
        nodes.append(
            helper.make_node(
                "Transpose", [wiring[part]], [f"{part}_bsnh"], perm=[0, 2, 1, 3]
            )
        )
        shape = constant(f"{part}_shape", [form.batch, form.keys, hidden])
        nodes.append(
            helper.make_node("Reshape", [f"{part}_bsnh", shape], [f"{part}_joined"])
        )
        wiring[part] = f"{part}_joined"

    if form.layout == "packed_qkv":
        unpack(wiring["query"], ["query", "key", "value"])
    elif form.layout == "packed_kv":
        unpack(wiring["key"], ["key", "value"])
    elif form.layout == "split_heads" and form.hidden_v != form.hidden:
        # Joined K and V would take the projection bias, split ones do not.
        assert not form.bias
        join_heads("key", form.hidden)
        join_heads("value", form.hidden_v)

    if dtype == F32:
        nodes.append(_attention_node(form, wiring, "output"))
    else:
        nodes.append(_attention_node(form, wiring, "output_f32"))
        result = "output_f32"
        if _io_dtype(dtype) != dtype:
            nodes.append(_cast(result, "output_typed", dtype))
            result = "output_typed"
        nodes.append(_cast(result, "output", _io_dtype(dtype)))
    return make_model_from_nodes(
        nodes, inputs, [output], initializers=initializers, extra_opsets=_MS_OPSET
    )


class _Attention:
    """Runs one form and asserts where the operation ran."""

    def __init__(self, model_runner, rocmlir_fusion):
        self._runner = model_runner
        self._fusion = rocmlir_fusion

    def _run(self, form: Form, dtype: np.dtype, tensors=None):
        if tensors is None:
            tensors = _tensors(form, dtype)
        self._fusion.start()
        actual, expected = self._runner.run_sample(
            _model(form, dtype, tensors),
            list(tensors.values()),
            reference="cpu",
            reference_model=_reference_model(form, dtype, tensors),
        )
        return actual, expected

    def _assert_placement(self, in_kernel: bool):
        """Each compile holds the operation in one attention kernel, or on
        the host (the HIP runtime kernel) with no attention kernel."""
        for compiled in self._fusion.compiles():
            kernels = compiled.kernels_anchored_on(_ATTENTION_OP)
            on_host = compiled.host_ops.get(_ATTENTION_OP, 0)
            assert not compiled.fallbacks, (
                f"rocMLIR failed to compile a kernel: {compiled.fallbacks}"
            )
            if in_kernel:
                assert len(kernels) == 1 and on_host == 0, (
                    f"expected one rocMLIR attention kernel and no "
                    f"{_ATTENTION_OP} on the host; the fusion report shows "
                    f"{len(kernels)} kernel(s) and {on_host} host op(s)"
                )
                assert kernels[0]["ops"].get(_ATTENTION_OP) == 1
            else:
                assert not kernels and on_host == 1, (
                    f"expected {_ATTENTION_OP} on the host and no rocMLIR "
                    f"attention kernel; the fusion report shows {on_host} "
                    f"host op(s) and {len(kernels)} kernel(s)"
                )

    def check(self, form: Form, dtype: np.dtype, in_kernel: bool):
        """Runs `form`. `in_kernel` says where the rocMLIR path puts it."""
        if self._fusion.active and in_kernel:
            actual, expected = self._run(form, dtype)
            self._assert_placement(in_kernel=True)
            compare_outputs(actual, expected, **_TOLERANCE[dtype])
            return

        # The HIP runtime kernel runs the operation.
        gap = _hip_runtime_gap(form, dtype)
        try:
            actual, expected = self._run(form, dtype)
            compare_outputs(actual, expected, **_TOLERANCE[dtype])
        except Exception as error:
            if gap is None:
                raise
            pytest.xfail(
                f"the HIP runtime kernel does not run this form ({gap}): "
                f"{type(error).__name__}"
            )
        if self._fusion.active:
            self._assert_placement(in_kernel=False)
        assert gap is None, (
            f"the HIP runtime kernel ran a form recorded as unsupported "
            f"({gap}); update _hip_runtime_gap"
        )


@pytest.fixture
def attention(model_runner, rocmlir_fusion, monkeypatch):
    # The switch that keeps the operation on the runtime must be off. The
    # fusion takes every operation the kernel supports, on any shape, so the
    # tests need no force (TestChoice checks that).
    rocmlir_fusion.default_attention_choice()
    return _Attention(model_runner, rocmlir_fusion)


@pytest.mark.parametrize("dtype", DTYPES.values(), ids=DTYPES.keys())
class TestRocMlirAttentionKernel:
    @pytest.mark.parametrize("form", FORMS.values(), ids=FORMS.keys())
    def test_supported_form(self, attention, form, dtype):
        """A supported form runs as one rocMLIR attention kernel."""
        attention.check(form, dtype, in_kernel=True)


_LOWEST = float(np.finfo(np.float32).min)
# The float next to the lowest one.
_NEXT_TO_LOWEST = float(np.nextafter(np.float32(_LOWEST), np.float32(0.0)))


@pytest.mark.parametrize("dtype", [F16, F32], ids=["f16", "f32"])
class TestRowsWithoutAValidKey:
    """Rows whose keys are all padded by flags, in the rocMLIR attention
    kernel.

    The operation adds the filter value to a padded key, which is not a
    dropped key: a row without a valid key is the softmax of its scores. The
    kernel computes that arithmetic for flags, a term of the scores
    (kMaskLimit in AttentionToTosa.cpp). The HIP runtime kernel runs no key
    padding mask, so the tests run on the rocMLIR path only.
    """

    def _check(self, attention, form, dtype, tensors, expected_value=None):
        if not attention._fusion.active:
            pytest.skip("the HIP runtime kernel does not run a key padding mask")
        actual, expected = attention._run(form, dtype, tensors)
        attention._assert_placement(in_kernel=True)
        assert np.isfinite(actual[0]).all()
        # A filter value of -10000 added to a score rounds at a step of about
        # 2^-10 in f32.
        compare_outputs(actual, expected, atol=1e-2, rtol=1e-2, cos_threshold=0.999)
        if expected_value is not None:
            np.testing.assert_allclose(
                actual[0].astype(np.float64), expected_value, atol=1e-3
            )

    def test_all_keys_padded_lowest_filter(self, attention, dtype):
        """Q = K = 0, V = [1, 3], every flag 0, mask_filter_value = -FLT_MAX.

        Every score is the lowest float, so the softmax is uniform and the
        result is 2. The kernel multiplies the scores by log2(e) before it
        normalizes them; the lowest float would become -inf there and the row
        a fully masked one (zeros), so the kernel gets -2^127.
        """
        form = Form(
            batch=1,
            seq_q=2,
            heads=1,
            head=16,
            mask="per_key",
            mask_filter_value=_LOWEST,
        )
        tensors = _equal_scores(form, dtype, [1.0, 3.0])
        tensors["key_padding_mask"] = np.zeros((1, 2), np.int32)
        self._check(attention, form, dtype, tensors, expected_value=2.0)

    @pytest.mark.parametrize(
        "filter_value, causal",
        [
            (_LOWEST, False),
            (-10000.0, False),
            (-(2.0**127), False),
            (-2.0e38, False),
            # Under the causal mask a padded key stays above the lowest
            # float that the operation writes for a key behind the query,
            # for every finite filter value but the lowest float itself
            # (TestRowsWithoutAVisibleKey).
            (-10000.0, True),
            (-(2.0**127), True),
            (-2.0e38, True),
        ],
        ids=[
            "lowest",
            "default",
            "limit",
            "beyond_limit",
            "causal_default",
            "causal_limit",
            "causal_beyond_limit",
        ],
    )
    def test_padded_rows(self, attention, dtype, filter_value, causal):
        """Random scores. Batch entry 0 has no valid key; entry 1 has valid
        keys, but its first two keys are padded, so under the causal mask
        its first two queries see no valid key either."""
        form = Form(
            seq_q=8,
            heads=2,
            head=16,
            mask="per_key",
            mask_filter_value=filter_value,
            causal=causal,
        )
        tensors = _tensors(form, dtype)
        flags = np.ones((form.batch, form.keys), np.int32)
        flags[0, :] = 0
        flags[1, [0, 1, 5]] = 0
        tensors["key_padding_mask"] = flags
        self._check(attention, form, dtype, tensors)


def _equal_scores(form, dtype, values):
    """Q = K = 0, so every score is 0, and value t is `values[t]`."""
    tensors = _tensors(form, dtype)
    tensors["query"] = np.zeros_like(tensors["query"])
    tensors["key"] = np.zeros_like(tensors["key"])
    for key, value in enumerate(values):
        tensors["value"][:, key, :] = value
    return tensors


@dataclass(frozen=True)
class Difference:
    """Inputs with rows in which the kernel differs from the operation.

    `tensors(form, dtype)` gives the inputs, `kept(form)` the rows [B, S]
    that keep a key and so are the rows of the operation, and `other` what
    the kernel gives in the remaining rows: "zeros", "first_key" (the value
    of key 0) or "finite".
    """

    form: Form
    tensors: object
    kept: object
    other: str


def _bias_masks_first_query(form, dtype):
    # V = [1, 3]; the first query sees key 0 only, and the bias masks it.
    tensors = _equal_scores(form, dtype, [1.0, 3.0])
    bias = np.zeros((1, 1, 2, 2), _io_dtype(dtype))
    bias[0, 0, 0, 0] = -np.inf
    tensors["attention_bias"] = bias
    return tensors


def _first_keys_padded(form, dtype):
    tensors = _tensors(form, dtype)
    flags = np.ones((form.batch, form.keys), np.int32)
    flags[0, :3] = 0
    flags[1, [0, 5]] = 0
    tensors["key_padding_mask"] = flags
    return tensors


def _first_keys_padded_kept(form):
    # Entry 0: queries 0..2 see only padded keys; entry 1: query 0.
    kept = np.ones((form.batch, form.seq_q), bool)
    kept[0, :3] = False
    kept[1, 0] = False
    return kept


def _entry_without_keys(form, dtype, length=0):
    tensors = _tensors(form, dtype)
    tensors["key_padding_mask"] = np.array([length, 3], np.int32)
    return tensors


def _entry_without_keys_kept(form):
    kept = np.ones((form.batch, form.seq_q), bool)
    kept[0, :] = False
    return kept


_SMALL = dict(batch=1, seq_q=2, heads=1, head=16)
_ROWS = dict(seq_q=8, heads=2, head=16)
DIFFERENCES = {
    # ORT gives [3, 2]: the first query sees only key 0, which the bias
    # masks, and the lowest float of key 1 behind it takes the weight.
    "causal_bias_masks_visible_keys": Difference(
        Form(causal=True, attention_bias=(True, True), **_SMALL),
        _bias_masks_first_query,
        lambda form: np.array([[False, True]]),
        "zeros",
    ),
    "causal_flags_neg_inf_filter": Difference(
        Form(causal=True, mask="per_key", mask_filter_value=float("-inf"), **_ROWS),
        _first_keys_padded,
        _first_keys_padded_kept,
        "zeros",
    ),
    # A padded key and a key behind the query both hold the lowest float in
    # the operation and share the weight; the kernel spreads it over the
    # padded keys that the query sees.
    "causal_flags_lowest_filter": Difference(
        Form(causal=True, mask="per_key", mask_filter_value=_LOWEST, **_ROWS),
        _first_keys_padded,
        _first_keys_padded_kept,
        "finite",
    ),
    "lengths_entry_without_keys": Difference(
        Form(mask="lengths", **_ROWS),
        _entry_without_keys,
        _entry_without_keys_kept,
        "first_key",
    ),
    "lengths_entry_without_keys_neg_inf_filter": Difference(
        Form(mask="lengths", mask_filter_value=float("-inf"), **_ROWS),
        _entry_without_keys,
        _entry_without_keys_kept,
        "first_key",
    ),
    # The lowest i32 as a length: length - 1 must not wrap to the highest
    # index, which would make every key valid.
    "lengths_entry_with_lowest_length": Difference(
        Form(mask="lengths", **_ROWS),
        lambda form, dtype: _entry_without_keys(form, dtype, length=-(2**31)),
        _entry_without_keys_kept,
        "first_key",
    ),
    "causal_lengths_entry_without_keys": Difference(
        Form(causal=True, mask="lengths", **_ROWS),
        _entry_without_keys,
        _entry_without_keys_kept,
        "first_key",
    ),
}


@pytest.mark.parametrize("dtype", [F16, F32], ids=["f16", "f32"])
@pytest.mark.parametrize("case", DIFFERENCES.values(), ids=DIFFERENCES.keys())
class TestRowsWithoutAVisibleKey:
    """Rows in which the masks leave a query no key: the documented
    differences of the rocMLIR attention kernel
    (docs/design/rocmlir-fusion.md, "Rows without a visible key").

    The operation masks by arithmetic: the lowest float for a key behind the
    query, the filter value added to a padded key. When every key that a
    query sees is masked, that arithmetic gives the weight of the row to
    keys the masks exclude. The kernel drops the keys behind the query
    (causal) and behind the length (lastValidKVIndex); such a row is zeros,
    or the first key for a batch entry of length 0. Every other row is the
    one of the operation.
    """

    def _run(self, attention, case, dtype):
        if not attention._fusion.active:
            pytest.skip("the HIP runtime kernel does not run these masks")
        tensors = case.tensors(case.form, dtype)
        actual, expected = attention._run(case.form, dtype, tensors)
        attention._assert_placement(in_kernel=True)
        return tensors, actual[0], expected[0]

    def test_rows_with_a_key(self, attention, case, dtype):
        """The rows that keep a key are those of the operation, and the
        other rows hold what the kernel defines for them."""
        tensors, actual, expected = self._run(attention, case, dtype)
        kept = case.kept(case.form)
        assert np.isfinite(actual).all()
        compare_outputs(
            [actual[kept]],
            [expected[kept]],
            atol=1e-2,
            rtol=1e-2,
            cos_threshold=0.999,
        )
        other = actual[~kept].astype(np.float64)
        if case.other == "zeros":
            np.testing.assert_allclose(other, 0.0, atol=1e-6)
        elif case.other == "first_key":
            # Separate layout without a projection bias: the result of a
            # query that attends to key 0 alone is the value of key 0.
            batches = np.nonzero(~kept)[0]
            first = tensors["value"][batches, 0, :].astype(np.float64)
            np.testing.assert_allclose(other, first, atol=1e-3)

    def test_every_row_is_the_operation(self, attention, case, dtype):
        """The rows without a visible key differ from the operation, and only
        they: the run, the placement and the rows that keep a key are checked
        as in any test, and the comparison of the other rows alone is the
        expected failure. A case whose other rows agree fails: it is no
        documented difference."""
        _, actual, expected = self._run(attention, case, dtype)
        limits = dict(atol=1e-2, rtol=1e-2, cos_threshold=0.999)
        kept = case.kept(case.form)
        assert np.isfinite(actual).all()
        compare_outputs([actual[kept]], [expected[kept]], **limits)
        try:
            compare_outputs([actual[~kept]], [expected[~kept]], **limits)
        except AssertionError:
            pytest.xfail(
                "documented difference: a row without a visible key "
                "(docs/design/rocmlir-fusion.md, Rows without a visible key)"
            )
        pytest.fail(
            "the rows without a visible key agree with the operation: this "
            "case is not a documented difference"
        )


class TestEpOptionParsing:
    """`rocmlir_path_active` reads the rocmlir option as the EP does: the key
    trimmed (_parse_ep_options), the value as given (hip_value_is_on)."""

    @pytest.mark.parametrize(
        "options, env, active",
        [
            (["rocmlir=1"], "", True),
            (["rocmlir =1"], "", True),
            (["rocmlir= off"], "", True),
            (["rocmlir=off"], "1", False),
            (["rocmlir=OFF"], "1", False),
            (["rocmlir="], "1", False),
            (["rocmlir_autotune=1"], "", False),
            ([], "1", True),
            ([], " 0", True),
            ([], "No", False),
        ],
    )
    def test_rocmlir_option(self, tmp_path, monkeypatch, options, env, active):
        from framework.rocmlir import _ROCMLIR_BUILD_MARKER, rocmlir_path_active

        library = tmp_path / "ep.so"
        library.write_bytes(b"\0" + _ROCMLIR_BUILD_MARKER + b"\0")
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR", env)
        assert rocmlir_path_active(str(library), options) is active


class TestRuntimeAttention:
    @pytest.mark.parametrize("form", RUNTIME_FORMS.values(), ids=RUNTIME_FORMS.keys())
    def test_refused_form_stays_on_runtime(self, attention, form):
        """A form the kernel does not take stays on the HIP runtime kernel."""
        attention.check(form, F16, in_kernel=False)

    @pytest.mark.parametrize("layout", ["packed_qkv", "packed_kv"])
    def test_packed_dynamic_shapes_in_one_session(
        self, attention, model_runner, tmp_path, layout
    ):
        """A packed operand with a symbolic batch and sequence length, run at
        growing and shrinking shapes in one session without CPU fallback."""
        form = Form(layout=layout, dynamic_batch=True, dynamic_sequence=True)
        # (batch, queries, keys); a packed query has as many keys as queries.
        shapes = [(2, 8, 6), (1, 8, 6), (5, 16, 12), (3, 4, 9)]
        model = _model(form, F16, _tensors(form, F16))
        path = tmp_path / "packed_dynamic.onnx"
        path.write_bytes(model.SerializeToString())

        attention._fusion.start()
        session = model_runner.backend.create_session(str(path))
        for batch, seq_q, seq_kv in shapes:
            sample = replace(
                form,
                batch=batch,
                seq_q=seq_q,
                seq_kv=seq_kv if layout == "packed_kv" else None,
            )
            tensors = _tensors(sample, F16)
            reference = ort.InferenceSession(
                _reference_model(sample, F16, tensors).SerializeToString(),
                providers=["CPUExecutionProvider"],
            )
            actual = session.run(None, tensors)
            expected = reference.run(None, tensors)
            compare_outputs(actual, expected, **_TOLERANCE[F16])
        if attention._fusion.active:
            attention._assert_placement(in_kernel=False)

    @pytest.mark.parametrize("form", GQA_FORMS.values(), ids=GQA_FORMS.keys())
    def test_gqa_form_stays_on_runtime(self, attention, form):
        """A form that is imported as hip.gqa runs on its runtime kernel, on
        both paths: no hip.multi_head_attention exists for a kernel to take.
        """
        actual, expected = attention._run(form, F16)
        compare_outputs(actual, expected, **_TOLERANCE[F16])
        for compiled in attention._fusion.compiles():
            assert not compiled.fallbacks
            assert not compiled.kernels_anchored_on(_ATTENTION_OP)
            assert compiled.host_ops.get(_ATTENTION_OP, 0) == 0
            assert compiled.host_ops.get(_GQA_OP, 0) == 1, (
                f"expected one {_GQA_OP} on the host; the fusion report shows "
                f"{compiled.host_ops}"
            )

    def test_switch_keeps_supported_form_on_runtime(self, attention, monkeypatch):
        """HIPDNN_EP_ROCMLIR_NO_ATTENTION=1 keeps a supported form on the
        runtime kernel."""
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_NO_ATTENTION", "1")
        attention.check(FORMS["cross"], F16, in_kernel=False)


# The forms of TestChoice: 8 workgroups (2 batch entries of 4 heads, 8
# queries), the same with a projection bias, and 96 workgroups. The choice
# reads none of it.
CHOICE_FORMS = {
    "few_workgroups": Form(),
    "few_workgroups_bias": Form(bias=True),
    "many_workgroups": Form(heads=12, seq_q=128),
}


class TestChoice:
    """The fusion takes every MultiHeadAttention the kernel supports, on any
    device and at any size: the profitability rule applies only to an
    attention in pieces. HIPDNN_EP_ROCMLIR_FORCE_ATTENTION does not change
    the choice for the operation."""

    def _check_taken(self, model_runner, rocmlir_fusion, form: Form):
        attention = _Attention(model_runner, rocmlir_fusion)
        actual, expected = attention._run(form, F16)
        for compiled in rocmlir_fusion.compiles():
            assert len(compiled.attentions) == 1, compiled.attentions
            record = compiled.attentions[0]
            assert record["op"] == _ATTENTION_OP
            groups = form.batch * form.heads
            assert record["groups"] == groups
            assert record["workgroups"] == groups * -(-form.seq_q // 32)
            assert record["decision"] == "taken", record
            assert record["reason"] == "supported", record
        attention._assert_placement(in_kernel=True)
        compare_outputs(actual, expected, **_TOLERANCE[F16])

    @pytest.mark.parametrize("name", CHOICE_FORMS.keys())
    def test_supported_form_is_taken(self, model_runner, rocmlir_fusion, name):
        if not rocmlir_fusion.active:
            pytest.skip("the choice is made on the rocMLIR path")
        rocmlir_fusion.default_attention_choice()
        self._check_taken(model_runner, rocmlir_fusion, CHOICE_FORMS[name])

    def test_force_does_not_change_the_choice(self, model_runner, rocmlir_fusion):
        if not rocmlir_fusion.active:
            pytest.skip("the choice is made on the rocMLIR path")
        rocmlir_fusion.default_attention_choice()
        rocmlir_fusion.force_attention()
        self._check_taken(model_runner, rocmlir_fusion, CHOICE_FORMS["few_workgroups"])


# Ported from #1998 (test_multi_head_attention.py there).
class TestScoresAndMasks:
    """Scores past the range of f16, rows whose keys are all masked, and a
    score tensor past 32-bit offsets."""

    @pytest.mark.parametrize("no_attention", [False, True])
    def test_f16_large_scores_stay_finite(
        self, model_runner, rocmlir_fusion, monkeypatch, no_attention
    ):
        """A score that overflows f16 does not turn the output into NaN.

        Head 16, every query element 128, keys of 128 and of 0: the first
        product is 262144 (65536 after the scale 0.25), which f16 cannot hold.
        rock.attention accumulates the product in f32; its narrowing to the
        f16 type of the pre-softmax body and the body's widening back to f32
        are a round trip that rocMLIR's fast-math pass folds, so f32 scores
        reach the scale and the softmax. The HIP runtime kernel keeps its
        scores in f32 too. The softmax picks the first key, so the output is
        its value.
        """
        rocmlir_fusion.default_attention_choice()
        if no_attention:
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_NO_ATTENTION", "1")
        form = Form(batch=1, seq_q=1, seq_kv=2, heads=1, head=16)
        tensors = _tensors(form, F16)
        tensors["query"] = np.full_like(tensors["query"], 128)
        tensors["key"][0, 0, :] = 128
        tensors["key"][0, 1, :] = 0
        attention = _Attention(model_runner, rocmlir_fusion)
        actual, expected = attention._run(form, F16, tensors)
        assert np.isfinite(actual[0]).all()
        if rocmlir_fusion.active:
            attention._assert_placement(in_kernel=not no_attention)
        compare_outputs(actual, expected, **_TOLERANCE[F16])
        compare_outputs(actual, [tensors["value"][:, :1, :]], **_TOLERANCE[F16])

    @pytest.mark.parametrize("dtype", [F16, F32], ids=["f16", "f32"])
    @pytest.mark.parametrize("mask", ["lengths", "per_key"])
    @pytest.mark.parametrize(
        "seq_q,seq_kv", [(1, 12), (8, 12)], ids=["decode", "prefill"]
    )
    def test_fully_masked_rows(
        self, model_runner, rocmlir_fusion, dtype, mask, seq_q, seq_kv
    ):
        """A projection bias and a key padding mask that masks every key of
        batch entry 0 and some keys of entry 1.

        Each score of a fully masked row takes the same filter value, so
        ONNX Runtime returns the softmax of the unmasked scores. A mask of
        flags is an f32 term of the scores in the kernel and agrees. Lengths
        with a masking filter value are the kernel's last valid key, and an
        entry of length 0 attends to key 0 (the known difference of
        lengthsAreNative in AttentionToTosa.cpp): expected to fail there.

        The filter (-10000) added to every score rounds at a step of about
        2^-10 in f32, so the limits are those of #1998 for both types.
        """
        rocmlir_fusion.default_attention_choice()
        form = Form(seq_q=seq_q, seq_kv=seq_kv, heads=2, head=16, bias=True, mask=mask)
        tensors = _tensors(form, dtype)
        if mask == "lengths":
            tensors["key_padding_mask"] = np.array([0, seq_kv - 5], np.int32)
        else:
            flags = np.ones((form.batch, seq_kv), np.int32)
            flags[0, :] = 0
            flags[1, [2, 5, seq_kv - 1]] = 0
            tensors["key_padding_mask"] = flags
        attention = _Attention(model_runner, rocmlir_fusion)
        limits = dict(atol=1e-2, rtol=1e-2, cos_threshold=0.999)
        if not rocmlir_fusion.active:
            # The HIP runtime kernel.
            gap = _hip_runtime_gap(form, dtype)
            try:
                actual, expected = attention._run(form, dtype, tensors)
                assert np.isfinite(actual[0]).all()
                compare_outputs(actual, expected, **limits)
            except Exception as error:
                if gap is None:
                    raise
                pytest.xfail(
                    f"the HIP runtime kernel does not run this form ({gap}): "
                    f"{type(error).__name__}"
                )
            return

        # The kernel: the run, the placement and every row that keeps a key
        # are checked as in any test.
        actual, expected = attention._run(form, dtype, tensors)
        attention._assert_placement(in_kernel=True)
        assert np.isfinite(actual[0]).all()
        if mask != "lengths":
            compare_outputs(actual, expected, **limits)
            return
        compare_outputs([actual[0][1:]], [expected[0][1:]], **limits)
        # Only the entry of length 0 is the known difference.
        try:
            compare_outputs([actual[0][:1]], [expected[0][:1]], **limits)
        except AssertionError:
            pytest.xfail(
                "documented difference: an entry of length 0 attends to key 0 "
                "in the kernel, ONNX Runtime returns the unmasked softmax"
            )

    def test_oversized_score_tensor_merges(
        self, model_runner, rocmlir_fusion, tmp_path
    ):
        """A score tensor past 32-bit offsets runs in the attention kernel.

        B=2, N=2, S=T=46341 is 8.6e9 scores, and S * T alone exceeds
        INT32_MAX. The kernel never writes the scores to memory, so the
        result must be right in every batch entry and head, at the first and
        the last rows. Entry 0 pads the keys from 30000 on; entry 1 pads none.
        The inputs are a few MB. ONNX Runtime on the CPU would need the 8.6e9
        scores, so 32 query rows per batch entry and head are checked against
        a float64 reference. A small twin runs first against ONNX Runtime.
        """
        if not rocmlir_fusion.active:
            pytest.skip("the HIP runtime kernel does not run a key padding mask")
        rocmlir_fusion.default_attention_choice()
        filter_value = -10000.0
        rng = np.random.default_rng(42)

        def build(seq, lengths):
            form = Form(
                seq_q=seq,
                heads=2,
                head=16,
                mask="lengths",
                mask_filter_value=filter_value,
            )
            # A range of 3 gives scores a spread of about 3 after the scale,
            # so each row weighs a few keys and a misread key shows.
            shape = [form.batch, seq, form.hidden]
            tensors = {
                name: rng.uniform(-3.0, 3.0, shape).astype(F16)
                for name in ("query", "key", "value")
            }
            tensors["key_padding_mask"] = np.array(lengths, np.int32)
            return form, tensors

        attention = _Attention(model_runner, rocmlir_fusion)
        form, tensors = build(16, [10, 16])
        actual, expected = attention._run(form, F16, tensors)
        attention._assert_placement(in_kernel=True)
        compare_outputs(actual, expected, **_TOLERANCE[F16])

        seq = 46341
        form, tensors = build(seq, [30000, seq])
        assert form.batch * form.heads * seq * seq > np.iinfo(np.uint32).max
        assert seq * seq > np.iinfo(np.int32).max
        path = tmp_path / "oversized.onnx"
        path.write_bytes(_model(form, F16, tensors).SerializeToString())
        rocmlir_fusion.start()
        actual = model_runner.backend.run(str(path), list(tensors.values()))[0]
        attention._assert_placement(in_kernel=True)
        assert actual.shape == (form.batch, seq, form.hidden)

        q, k, v = (tensors[name] for name in ("query", "key", "value"))
        lengths = tensors["key_padding_mask"]
        rows = np.unique(np.linspace(0, seq - 1, 32).astype(np.int64))
        scale = 1.0 / np.sqrt(form.head)
        for b in range(form.batch):
            for h in range(form.heads):
                head = slice(h * form.head, (h + 1) * form.head)
                scores = (
                    q[b, rows, head].astype(np.float64)
                    @ k[b, :, head].astype(np.float64).T
                ) * scale
                scores[:, lengths[b] :] += filter_value
                probs = np.exp(scores - scores.max(axis=1, keepdims=True))
                probs /= probs.sum(axis=1, keepdims=True)
                reference = probs @ v[b, :, head].astype(np.float64)
                np.testing.assert_allclose(
                    actual[b, rows, head].astype(np.float64),
                    reference,
                    atol=1e-2,
                    rtol=1e-2,
                    err_msg=f"batch {b}, head {h}",
                )
