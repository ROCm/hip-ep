#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""GPU-free checks of the torch.compile backend contract."""

from importlib.metadata import PackageNotFoundError, distribution, entry_points

import pytest
import torch

from pytorch_ep_hip import HipepUnsupportedError
from pytorch_ep_hip._backend import compile_region


def test_wheel_registers_backend():
    try:
        distribution("pytorch-ep-hip")
    except PackageNotFoundError:
        pytest.skip("pytorch-ep-hip is not installed; the entry point is absent")
    registered = entry_points(group="torch_dynamo_backends")
    assert registered["hipep"].load() is compile_region
    assert "hipep" in torch.compiler.list_backends()


def test_cpu_graph_falls_back_to_pytorch():
    def model(x, y):
        total = x + y
        return {"sum": total, "pair": (x, total * y)}

    x = torch.arange(8, dtype=torch.float32)
    y = torch.full_like(x, 2)
    compiled = torch.compile(model, backend=compile_region, fullgraph=True)

    with torch.inference_mode():
        for inputs in ((x, y), (y, x + 3)):
            torch.testing.assert_close(compiled(*inputs), model(*inputs))


def test_strict_mode_rejects_cpu_graph():
    def add(x, y):
        return x + y

    def strict_backend(graph_module, example_inputs):
        return compile_region(
            graph_module, example_inputs, options={"require_full_compilation": True}
        )

    with pytest.raises(HipepUnsupportedError, match="Full compilation is unavailable"):
        compile_region(None, (), options={"require_full_compilation": True})
    compiled = torch.compile(add, backend=strict_backend)
    with pytest.raises(
        torch._dynamo.exc.BackendCompilerFailed, match="Full compilation is unavailable"
    ):
        compiled(torch.ones(8), torch.ones(8))


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"options": {"unknown": True}}, "supports only"),
        ({"options": {"require_full_compilation": 1}}, "must be a bool"),
        ({"mode": "max-autotune"}, "default torch.compile mode"),
    ],
)
def test_invalid_backend_options(kwargs, message):
    with pytest.raises(ValueError, match=message):
        compile_region(None, (), **kwargs)
