#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""GPU checks that one compilation serves every size of a dynamic dimension."""

import importlib.util

import pytest
import torch

import pytorch_hip
from pytorch_hip import HipepError
from pytorch_hip._backend import compile_region
from pytorch_hip._native import library_path

try:
    library_path()
    _HAVE_LIBRARY = True
except HipepError:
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
    compiled = pytorch_hip.compile_exported(program)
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


class _RowSelect(torch.nn.Module):
    """A static table indexed by a dynamic-length position vector."""

    def __init__(self, dtype):
        super().__init__()
        self.register_buffer("table", torch.randn(64, 8).to(dtype))

    def forward(self, positions):
        return self.table.index_select(0, positions) * 2 + 1


@pytest.mark.parametrize(
    "dtype,index_dtype",
    [
        (torch.float16, torch.int32),
        (torch.float32, torch.int64),
    ],
)
def test_index_select_dynamic_length_compiles_once(monkeypatch, dtype, index_dtype):
    # Strict mode turns an unsupported lowering into a compile error instead of
    # an eager fallback, so passing proves index_select ran as a HIP gather.
    monkeypatch.setenv("HIPDNN_EP_STRICT", "1")
    torch.manual_seed(0)
    model = _RowSelect(dtype).eval()
    length = torch.export.Dim("length", min=1, max=64)
    example = torch.arange(4, dtype=index_dtype)
    program = torch.export.export(
        model, (example,), dynamic_shapes={"positions": {0: length}}
    )
    compiled = pytorch_hip.compile_exported(program)
    for size in (4, 1, 9, 2, 33, 1):
        positions = torch.randint(0, 64, (size,), dtype=index_dtype)
        torch.testing.assert_close(
            compiled(positions.cuda()).cpu(), model(positions), atol=0, rtol=0
        )
    assert len(compiled._compiled) == 1
