#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""A residual Add folded into its RMS norm keeps the bits of the two ops.

hip-fold-layer-norm turns Add + SimplifiedLayerNormalization into
hip.skip_rms_norm {round_sum}. The reference is the same pair on the same GPU,
cut into two models so that it cannot fuse.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes

_TYPES = {
    "f16": (TensorProto.FLOAT16, np.float16),
    "f32": (TensorProto.FLOAT, np.float32),
}


def _bits(a):
    return a.view(np.uint16 if a.dtype == np.float16 else np.uint32)


@pytest.mark.parametrize("with_sum", [False, True], ids=["norm", "norm_and_sum"])
@pytest.mark.parametrize("dtype", ["f16", "f32"])
@pytest.mark.parametrize(
    "rows,width",
    [(200, 33), (200, 128), (200, 258), (1, 2880), (200, 2048), (16, 5120), (4, 9000)],
)
def test_fused_residual_matches_separate_ops(
    model_runner, rows, width, dtype, with_sum
):
    onnx_type, np_type = _TYPES[dtype]
    rng = np.random.default_rng(width)
    shape = [1, rows, width]
    a, b = (rng.normal(0, 1.5, shape).astype(np_type) for _ in range(2))
    gain = numpy_helper.from_array(rng.normal(1, 0.2, width).astype(np_type), "g")
    add = helper.make_node("Add", ["a", "b"], ["s"])
    norm = helper.make_node(
        "SimplifiedLayerNormalization",
        ["s", "g"],
        ["y"],
        axis=-1,
        epsilon=1e-6,
        stash_type=1,
    )

    def run(nodes, inputs, outputs):
        model = make_model_from_nodes(
            nodes,
            [helper.make_tensor_value_info(n, onnx_type, shape) for n in inputs],
            [helper.make_tensor_value_info(n, onnx_type, shape) for n in outputs],
            initializers=[gain] if norm in nodes else [],
            opset=18,
            # ORT registers SimplifiedLayerNormalization; the ONNX checker lacks it.
            extra_opsets=[helper.make_opsetid("com.microsoft", 1)],
        )
        return model_runner.run_sample(model, list(inputs.values()), reference="cpu")[0]

    fused = run([add, norm], {"a": a, "b": b}, ["y", "s"] if with_sum else ["y"])
    s = run([add], {"a": a, "b": b}, ["s"])[0]
    y = run([norm], {"s": s}, ["y"])[0]
    np.testing.assert_array_equal(_bits(fused[0]), _bits(y))
    if with_sum:
        np.testing.assert_array_equal(_bits(fused[1]), _bits(s))
