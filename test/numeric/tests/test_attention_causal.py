#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Causal com.microsoft.Attention (unidirectional=1, no past) against ORT CPU.

A sequence of one token runs the decode kernels, a longer one the prefill. The
reference is the same model in f32: ONNX Runtime has no f16 Attention on the CPU.
"""

import numpy as np
import onnxruntime as ort
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

HEADS = 2
TOLERANCE = {np.float16: 5e-3, np.float32: 1e-4}


def _make_model(dtype, head_dim, shapes):
    """One Attention per (batch, sequence) in *shapes*, each with its own input.
    A string is a dynamic dimension."""
    hidden = HEADS * head_dim
    elem = np_to_onnx_type(dtype)
    rng = np.random.default_rng(3)
    weight = (rng.standard_normal((hidden, 3 * hidden)) * 0.1).astype(dtype)
    bias = (rng.standard_normal(3 * hidden) * 0.1).astype(dtype)
    nodes, inputs, outputs = [], [], []
    for i, shape in enumerate(shapes):
        dims = [*shape, hidden]
        inputs.append(helper.make_tensor_value_info(f"x{i}", elem, dims))
        outputs.append(helper.make_tensor_value_info(f"y{i}", elem, dims))
        nodes.append(
            helper.make_node(
                "Attention",
                [f"x{i}", "weight", "bias"],
                [f"y{i}"],
                domain="com.microsoft",
                num_heads=HEADS,
                unidirectional=1,
            )
        )
    return make_model_from_nodes(
        nodes,
        inputs,
        outputs,
        initializers=[
            numpy_helper.from_array(weight, "weight"),
            numpy_helper.from_array(bias, "bias"),
        ],
        extra_opsets=[helper.make_opsetid("com.microsoft", 1)],
    )


def _check(model_runner, dtype, head_dim, model_shapes, run_shapes):
    hidden = HEADS * head_dim
    rng = np.random.default_rng(7)
    data = [rng.uniform(-1, 1, (*s, hidden)).astype(dtype) for s in run_shapes]
    path = model_runner._next_subdir() / "model.onnx"
    path.write_bytes(_make_model(dtype, head_dim, model_shapes).SerializeToString())
    actual = model_runner.backend.run(str(path), data)
    reference = ort.InferenceSession(
        _make_model(np.float32, head_dim, model_shapes).SerializeToString(),
        providers=["CPUExecutionProvider"],
    )
    feeds = {f"x{i}": x.astype(np.float32) for i, x in enumerate(data)}
    expected = [y.astype(dtype) for y in reference.run(None, feeds)]
    tol = TOLERANCE[dtype]
    compare_outputs(actual, expected, atol=tol, rtol=tol)


class TestCausalAttention:
    @pytest.mark.parametrize("dtype", [np.float16, np.float32])
    @pytest.mark.parametrize("head_dim", [32, 64, 128])
    @pytest.mark.parametrize("batch", [1, 4])
    @pytest.mark.parametrize("seq", [1, 2, 16])
    def test_static(self, model_runner, seq, batch, head_dim, dtype):
        shape = (batch, seq)
        _check(model_runner, dtype, head_dim, [shape], [shape])

    @pytest.mark.parametrize("dtype", [np.float16, np.float32])
    @pytest.mark.parametrize("dims", [("B", 1), (4, "S"), (1, "S"), ("B", "S")])
    @pytest.mark.parametrize("seq", [1, 6])
    def test_dynamic(self, model_runner, seq, dims, dtype):
        if dims[1] == 1 and seq != 1:
            pytest.skip("the sequence is static")
        batch = 4 if dims[0] == "B" else dims[0]
        _check(model_runner, dtype, 64, [dims], [(batch, seq)])

    @pytest.mark.parametrize("batch", [1, 4])
    @pytest.mark.parametrize("dynamic_batch", [False, True])
    def test_different_lengths(self, model_runner, dynamic_batch, batch):
        """Each Attention of a model has its own dynamic length. Their length
        buffers can share an address, so no length may be taken for another."""
        rows = "B" if dynamic_batch else batch
        dims = [(rows, "S0"), (rows, "S1"), (rows, "S2")]
        runs = [(batch, 1), (batch, 7), (batch, 3)]
        _check(model_runner, np.float16, 64, dims, runs)
