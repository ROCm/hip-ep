#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""GPU checks that one compilation serves every size of a dynamic dimension."""

import importlib.util

import pytest
import torch

import pytorch_ep_hip
from pytorch_ep_hip import HipepUnsupportedError
from pytorch_ep_hip._backend import compile_region
from pytorch_ep_hip._native import library_path

try:
    library_path()
    _HAVE_LIBRARY = True
except HipepUnsupportedError:
    _HAVE_LIBRARY = False

pytestmark = pytest.mark.skipif(
    torch.version.hip is None
    or not torch.cuda.is_available()
    or not _HAVE_LIBRARY
    or importlib.util.find_spec("torch_mlir") is None,
    reason="requires ROCm PyTorch, a GPU, torch-mlir and the hip-ep native library",
)


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up = torch.nn.Linear(16, 32)
        self.down = torch.nn.Linear(32, 16)

    def forward(self, x):
        h = self.down(torch.nn.functional.gelu(self.up(x.reshape(-1, 16))))
        return torch.softmax(x + h.reshape(x.shape), dim=-1)


def test_exported_program_compiles_once(monkeypatch):
    monkeypatch.setenv("HIPDNN_EP_STRICT", "1")
    torch.manual_seed(0)
    model = _Block().eval()
    batch = torch.export.Dim("batch", min=2, max=8)
    program = torch.export.export(
        model, (torch.randn(3, 5, 16),), dynamic_shapes={"x": {0: batch}}
    )
    compiled = pytorch_ep_hip.compile_exported(program)
    for size in (3, 5, 8, 2):
        x = torch.randn(size, 5, 16)
        torch.testing.assert_close(
            compiled(x.cuda()).cpu(), model(x), atol=1e-4, rtol=1e-4
        )
    assert len(compiled._compiled) == 1


def test_torch_compile_compiles_once(monkeypatch):
    monkeypatch.setenv("HIPDNN_EP_STRICT", "1")
    compilations = []

    def backend(graph_module, example_inputs):
        compilations.append(1)
        return compile_region(
            graph_module, example_inputs, options={"require_full_compilation": True}
        )

    torch.manual_seed(0)
    model = _Block().cuda().eval()
    compiled = torch.compile(model, backend=backend, dynamic=True)
    with torch.no_grad():
        for size in (3, 5, 8, 2):
            x = torch.randn(size, 5, 16, device="cuda")
            torch.testing.assert_close(compiled(x), model(x), atol=1e-4, rtol=1e-4)
    assert len(compilations) == 1
