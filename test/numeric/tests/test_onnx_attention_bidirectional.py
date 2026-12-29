#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""ONNX Attention (opset 23) with is_causal=0, no mask and no past, against CPU.

At fp16 with static shapes, as many KV heads as query heads and a head size
that is a multiple of 8 up to 160, the op lowers to hip.multi_head_attention
and runs on its flash kernel. The other forms stay on hip.gqa's decomposed
path, which the last test covers.
"""

import numpy as np
import pytest
from onnx import TensorProto, helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

F16 = TensorProto.FLOAT16


def _run(model_runner, batch, sq, skv, heads, head_dim, kv_heads=None, **options):
    """Attention over [B, S, N*H] operands, or [B, N, S, H] with rank4=True."""
    rank4 = options.pop("rank4", False)
    kv_heads = kv_heads or heads

    def shape(seq, n):
        return [batch, n, seq, head_dim] if rank4 else [batch, seq, n * head_dim]

    shapes = {
        "q": shape(sq, heads),
        "k": shape(skv, kv_heads),
        "v": shape(skv, kv_heads),
    }
    if not rank4:
        options.update(q_num_heads=heads, kv_num_heads=kv_heads)
    node = helper.make_node("Attention", ["q", "k", "v"], ["y"], **options)
    model = make_model_from_nodes(
        [node],
        [helper.make_tensor_value_info(n, F16, s) for n, s in shapes.items()],
        [helper.make_tensor_value_info("y", F16, shape(sq, heads))],
        opset=23,
    )
    rng = np.random.default_rng(17)
    inputs = [rng.standard_normal(s).astype(np.float16) for s in shapes.values()]
    actual, expected = model_runner.run_sample(model, inputs)
    # The reference rounds the scores and the probabilities to fp16; the flash
    # kernel accumulates both in fp32.
    compare_outputs(actual, expected, atol=1e-2, rtol=1e-2)


class TestOnnxAttentionBidirectional:
    @pytest.mark.parametrize(
        "sq,skv,heads,head_dim",
        [
            pytest.param(256, 256, 8, 40, id="d40_self"),
            pytest.param(256, 77, 8, 64, id="d64_cross"),
            pytest.param(100, 300, 6, 96, id="d96_partial_blocks"),
            pytest.param(336, 336, 24, 128, id="d128_self"),
            pytest.param(64, 77, 8, 160, id="d160_cross"),
        ],
    )
    @pytest.mark.parametrize("batch", [1, 2])
    def test_flash(self, model_runner, batch, sq, skv, heads, head_dim):
        _run(model_runner, batch, sq, skv, heads, head_dim)

    def test_long_key_range(self, model_runner):
        """From 8 MiB of K per batch item the kernel reads transposed K/V."""
        _run(model_runner, 1, 4176, 4176, 8, 128)

    def test_explicit_scale(self, model_runner):
        _run(model_runner, 1, 128, 128, 8, 64, scale=0.0625)

    def test_rank4(self, model_runner):
        _run(model_runner, 2, 128, 96, 8, 64, rank4=True)

    @pytest.mark.parametrize(
        "sq,heads,kv_heads,head_dim",
        [
            pytest.param(64, 8, 4, 64, id="grouped_kv"),
            pytest.param(64, 4, 4, 256, id="d256"),
            pytest.param(1, 8, 8, 64, id="one_query"),
        ],
    )
    def test_decomposed(self, model_runner, sq, heads, kv_heads, head_dim):
        _run(model_runner, 1, sq, 64, heads, head_dim, kv_heads)
