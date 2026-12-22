#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Checks of the torch.export entry point and hip-torch-runner."""

import importlib.util
import subprocess
import sys
import textwrap

import pytest
import torch

import pytorch_hip
from pytorch_hip import HipepError, HipepUnsupportedError, _export, runner
from pytorch_hip._native import ImportedGraph, library_path


class _Scaled(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 3)

    def forward(self, x, scale: float, *, bias):
        return {"y": self.linear(x) * scale + bias, "sum": (x.sum(-1),)}


def _inputs(batch=2):
    return (torch.randn(batch, 4), 2.0), {"bias": torch.randn(3)}


def _program():
    args, kwargs = _inputs()
    batch = torch.export.Dim("batch")
    return torch.export.export(
        _Scaled().eval(),
        args,
        kwargs,
        dynamic_shapes={"x": {0: batch}, "scale": None, "bias": None},
    )


@pytest.fixture
def fake_native(monkeypatch):
    """Replace torch-mlir and the native library; record each compilation."""
    compiled = []

    class FakeExecutable:
        def __init__(self, library, device, assembly, output_count):
            self.output_count = output_count

        def output_shapes(self, shapes):
            return shapes

    def fake_import(module, inputs, dynamic_shapes=None):
        compiled.append(tuple(tensor.shape for tensor in inputs))
        program = torch.export.export(module, inputs, strict=False)
        return ImportedGraph(b""), program.call_spec.out_spec

    def fake_run(executable, device, inputs, output_tree):
        return [tensor.clone() for tensor in inputs]

    monkeypatch.setattr(_export, "configured_library", object)
    monkeypatch.setattr(_export, "import_mlir", fake_import)
    monkeypatch.setattr(_export, "Executable", FakeExecutable)
    monkeypatch.setattr(_export, "run_executable", fake_run)
    return compiled


def test_wrapper_fixes_non_tensor_inputs():
    program = _program()
    (x, scale), kwargs = _inputs()
    leaves, spec = torch.utils._pytree.tree_flatten(((x, scale), kwargs))
    wrapper = _export._TensorInputs(program.module(), [None, scale, None], (0, 2), spec)
    torch.testing.assert_close(
        wrapper(x, kwargs["bias"]), program.module()(x, scale, **kwargs)
    )


def test_compiles_once_per_signature(fake_native):
    compiled = _export.CompiledProgram(_program(), torch.device("cpu"))
    (x, scale), kwargs = _inputs()
    compiled.prepare(x, scale, **kwargs)
    compiled(x + 1, scale, **kwargs)
    assert fake_native == [((2, 4), (3,))]

    # The batch dimension is dynamic in the program, so a new size reuses the
    # compilation instead of specializing again.
    (wide, _), _ = _inputs(batch=5)
    compiled(wide, scale, **kwargs)
    assert fake_native == [((2, 4), (3,))]


def test_cpu_placements_become_the_compile_device():
    cpu = b'%cpu = torch.constant.device "cpu"\n'
    cuda = b'%d = torch.constant.device "cuda:0"\n'
    assert (
        _export._retarget_cpu_devices(cpu + cuda, torch.device("cuda", 1))
        == b'%cpu = torch.constant.device "cuda:1"\n' + cuda
    )
    assert _export._retarget_cpu_devices(cuda, torch.device("cuda", 1)) == cuda


def test_a_cpu_trace_is_retargeted_to_the_compile_device(fake_native, monkeypatch):
    assemblies = []

    class Recording:
        def __init__(self, library, device, assembly, output_count):
            assemblies.append(assembly.text)
            self.output_count = output_count

        def output_shapes(self, shapes):
            return shapes

    cpu_graph = b'%cpu = torch.constant.device "cpu"\n'
    fake_import = _export.import_mlir
    monkeypatch.setattr(_export, "Executable", Recording)
    monkeypatch.setattr(
        _export,
        "import_mlir",
        lambda module, inputs, shapes=None: (
            ImportedGraph(cpu_graph),
            fake_import(module, inputs)[1],
        ),
    )
    compiled = _export.CompiledProgram(_program(), torch.device("cuda", 0))
    leaves, spec = torch.utils._pytree.tree_flatten(_inputs())
    compiled._compile(leaves, spec, (0, 2))
    assert assemblies == [b'%cpu = torch.constant.device "cuda:0"\n']


def test_falls_back_to_a_static_compile(fake_native, monkeypatch):
    # A graph that cannot be compiled with symbolic sizes compiles per shape.
    def refuse(module, inputs, dynamic_shapes=None):
        if dynamic_shapes is not None:
            raise HipepUnsupportedError("no symbolic sizes")
        return fake_import(module, inputs)

    fake_import = _export.import_mlir
    monkeypatch.setattr(_export, "import_mlir", refuse)
    compiled = _export.CompiledProgram(_program(), torch.device("cpu"))
    (x, scale), kwargs = _inputs()
    compiled(x, scale, **kwargs)
    (wide, _), _ = _inputs(batch=5)
    compiled(wide, scale, **kwargs)
    compiled(wide, scale, **kwargs)
    assert fake_native == [((2, 4), (3,)), ((5, 4), (3,))]


def test_derived_size_compiles_for_the_concrete_shape(fake_native):
    # 2 * batch is not one plain shape symbol, so the dynamic plan is refused
    # and the call compiles statically instead of raising.
    batch = torch.export.Dim("batch", min=1, max=16)
    args, kwargs = _inputs(batch=4)
    program = torch.export.export(
        _Scaled().eval(),
        args,
        kwargs,
        dynamic_shapes={"x": {0: 2 * batch}, "scale": None, "bias": None},
    )
    compiled = _export.CompiledProgram(program, torch.device("cpu"))
    (x, scale), kwargs = _inputs(batch=4)
    compiled(x, scale, **kwargs)
    (wide, _), _ = _inputs(batch=8)
    compiled(wide, scale, **kwargs)
    assert fake_native == [((4, 4), (3,)), ((8, 4), (3,))]


def test_rejects_unsupported_inputs(fake_native):
    compiled = _export.CompiledProgram(_program(), torch.device("cpu"))
    (x, _), kwargs = _inputs()
    with pytest.raises(HipepUnsupportedError, match="hashable"):
        compiled(x, {2.0}, **kwargs)
    with pytest.raises(HipepUnsupportedError, match="inputs on cpu"):
        compiled(x.to("meta"), 2.0, **kwargs)
    with pytest.raises(HipepUnsupportedError, match="at least one tensor"):
        compiled(2.0)
    assert not fake_native


def test_compile_exported_requires_a_program():
    with pytest.raises(TypeError, match="ExportedProgram"):
        pytorch_hip.compile_exported(_Scaled())


def test_load_model_sources(tmp_path):
    program = _program()
    pt2 = tmp_path / "model.pt2"
    torch.export.save(program, pt2)
    loaded, args, kwargs = runner.load_model(pt2)
    assert isinstance(loaded, torch.export.ExportedProgram)
    assert args[1] == 2.0 and set(kwargs) == {"bias"}

    source = tmp_path / "model.py"
    source.write_text(
        textwrap.dedent(
            """
            import torch
            model = torch.nn.Linear(4, 2)
            example_inputs = (torch.randn(3, 4),)
            """
        )
    )
    loaded, args, kwargs = runner.load_model(source)
    assert isinstance(loaded, torch.export.ExportedProgram)
    assert args[0].shape == (3, 4) and kwargs == {}

    (tmp_path / "bad.py").write_text("model = 1\n")
    for path in (tmp_path / "bad.py", tmp_path / "missing.pt2", tmp_path / "m.onnx"):
        with pytest.raises(runner.ModelSourceError):
            runner.load_model(path)
    assert runner.run(["-m", str(tmp_path / "missing.pt2")]) == runner.EXIT_ERROR


@pytest.mark.parametrize(
    "actual, expected, passed",
    [
        (torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0001]), True),
        (torch.tensor([1.0, 2.0]), torch.tensor([2.0, 1.0]), False),
        (torch.tensor([2.0, 4.0]), torch.tensor([1.0, 2.0]), False),
        (torch.tensor([1.0, float("inf")]), torch.tensor([1.0, float("inf")]), True),
        (torch.tensor([1.0, float("nan")]), torch.tensor([1.0, 2.0]), False),
        (torch.tensor([1, 2]), torch.tensor([1, 2]), True),
        (torch.tensor([1, 2]), torch.tensor([1, 3]), False),
        (torch.zeros(2), torch.zeros(2), True),
        (torch.zeros(2), torch.zeros(3), False),
    ],
)
def test_compare(actual, expected, passed):
    assert runner.compare(actual, expected, cosine=0.999, rel_l2=0.1)[0] is passed


def _gpu_skip_reason():
    if torch.version.hip is None or not torch.cuda.is_available():
        return "requires ROCm PyTorch and an AMD GPU"
    if importlib.util.find_spec("torch_mlir") is None:
        return "requires torch-mlir"
    try:
        library_path()
    except HipepError as error:
        return str(error)
    return None


@pytest.mark.skipif(_gpu_skip_reason() is not None, reason=str(_gpu_skip_reason()))
def test_runner_verifies_pt2_on_gpu(tmp_path):
    pt2 = tmp_path / "model.pt2"
    torch.export.save(_program(), pt2)
    result = subprocess.run(
        [sys.executable, "-m", "pytorch_hip.runner", "-m", str(pt2), "--verify"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == runner.EXIT_OK, result.stdout + result.stderr
    assert "verify output 1: PASS" in result.stdout


@pytest.mark.skipif(_gpu_skip_reason() is not None, reason=str(_gpu_skip_reason()))
def test_compile_exported_on_gpu():
    program = _program()
    compiled = pytorch_hip.compile_exported(program)
    for batch in (2, 5):
        (x, scale), kwargs = _inputs(batch)
        expected = program.module()(x, scale, **kwargs)
        result = compiled(x.cuda(), scale, bias=kwargs["bias"].cuda())
        torch.testing.assert_close(
            torch.utils._pytree.tree_map(torch.Tensor.cpu, result), expected
        )
