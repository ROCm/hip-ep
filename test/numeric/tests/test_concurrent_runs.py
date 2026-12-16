#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Two threads calling run() on one session.

A compiled subgraph has one runtime state: its output-allocator slot, memory
pools and stream are shared by every caller. Two Run calls on one session used
to install and clear each other's output allocator, so one thread failed with
"was never allocated by the model.dll" and the other got another call's data.
Each thread here must get exactly what a serial run of the same input gives.

The EP leaves OrtEp::IsConcurrentRunSupported unset (the AMD GPU EP that wraps
it does not forward it anyway), so ORT lets both threads in and the mutex in
MlirCustomOp::Compute is the only guard. Without that mutex this test fails
with "inference_compute (allocator) failed" on the first runs.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes

_X_SHAPE = [1, 16, 64, 64]


def _make_conv_chain():
    rng = np.random.default_rng(7)
    inits = []
    nodes = []
    src = "x"
    for i in range(3):
        w = rng.standard_normal([16, 16, 3, 3]).astype(np.float32) * 0.1
        inits.append(numpy_helper.from_array(w, f"w{i}"))
        nodes.append(
            helper.make_node("Conv", [src, f"w{i}"], [f"c{i}"], pads=[1, 1, 1, 1])
        )
        nodes.append(helper.make_node("Relu", [f"c{i}"], [f"r{i}"]))
        src = f"r{i}"
    nodes.append(helper.make_node("Identity", [src], ["y"]))
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, _X_SHAPE)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, _X_SHAPE)],
        inits,
    )


def test_two_threads_one_session(model_runner):
    backend = model_runner.backend
    if not hasattr(backend, "create_session"):
        pytest.skip("backend does not expose an ORT session")
    path = model_runner._next_subdir() / "model.onnx"
    path.write_bytes(_make_conv_chain().SerializeToString())
    sess = backend.create_session(str(path))

    inputs = [
        np.random.default_rng(100 + i).standard_normal(_X_SHAPE).astype(np.float32)
        for i in range(4)
    ]
    expected = [sess.run(None, {"x": x})[0] for x in inputs]
    # Distinct inputs give distinct outputs, so a swapped result is caught.
    assert not np.array_equal(expected[0], expected[1])

    errors: list[str] = []

    def worker(tid: int) -> None:
        for it in range(50):
            k = (tid + it) % len(inputs)
            try:
                got = sess.run(None, {"x": inputs[k]})[0]
            except Exception as exc:  # noqa: BLE001 - reported below
                errors.append(f"thread {tid} run {it}: {exc}")
                return
            if not np.array_equal(got, expected[k]):
                diff = float(np.abs(got - expected[k]).max())
                errors.append(f"thread {tid} run {it}: max diff {diff}")
                return

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, "\n".join(errors)
