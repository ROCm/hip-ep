#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Checks of the torch.export entry point and hip-torch-runner."""

import importlib.util
import subprocess
import sys
import textwrap
import threading
import time
import types

import pytest
import torch

import pytorch_hip
from pytorch_hip import HipepError, HipepUnsupportedError, _export, runner
from pytorch_hip._native import library_path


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

    def fake_import(module, inputs, dynamic_shapes=None, *, keep_whole):
        compiled.append(tuple(tensor.shape for tensor in inputs))
        program = torch.export.export(module, inputs, strict=False)
        return b"", program.call_spec.out_spec

    def fake_run(executable, device, inputs, output_tree):
        return [tensor.clone() for tensor in inputs]

    monkeypatch.setattr(_export, "configured_library", object)
    monkeypatch.setattr(_export, "keep_whole_ops", lambda library: ())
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
            assemblies.append(assembly)
            self.output_count = output_count

        def output_shapes(self, shapes):
            return shapes

    cpu_graph = b'%cpu = torch.constant.device "cpu"\n'
    fake_import = _export.import_mlir
    monkeypatch.setattr(_export, "Executable", Recording)
    monkeypatch.setattr(
        _export,
        "import_mlir",
        lambda module, inputs, shapes=None, **_: (
            cpu_graph,
            fake_import(module, inputs, keep_whole=())[1],
        ),
    )
    compiled = _export.CompiledProgram(_program(), torch.device("cuda", 0))
    leaves, spec = torch.utils._pytree.tree_flatten(_inputs())
    compiled._compile(leaves, spec, (0, 2))
    assert assemblies == [b'%cpu = torch.constant.device "cuda:0"\n']


def test_falls_back_to_a_static_compile(fake_native, monkeypatch):
    # A graph that cannot be compiled with symbolic sizes compiles per shape.
    def refuse(module, inputs, dynamic_shapes=None, **kwargs):
        if dynamic_shapes is not None:
            raise HipepUnsupportedError("no symbolic sizes")
        return fake_import(module, inputs, **kwargs)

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


def test_scalar_values_are_keyed_by_type_and_exact_value(fake_native, monkeypatch):
    compiled = _export.CompiledProgram(_program(), torch.device("cpu"))
    calls = []
    # A scalar the program was not exported with fails its guard, so count the
    # compilations without running them.
    monkeypatch.setattr(
        compiled,
        "_compile",
        lambda *args: calls.append(args)
        or (types.SimpleNamespace(output_shapes=tuple), None),
    )
    (x, _), kwargs = _inputs()

    # Equal as Python values, different as graph inputs.
    for scale in (1.0, 1.0, 1, True, 0.0, -0.0, 0, False):
        compiled.prepare(x, scale, **kwargs)
    assert len(calls) == 7
    # A NaN misses a plain ``==`` lookup every time; it must hit the cache.
    for _ in range(3):
        compiled.prepare(x, float("nan"), **kwargs)
    assert len(calls) == 8


def test_rejects_state_updated_after_compilation(fake_native):
    program = _program()
    compiled = _export.CompiledProgram(program, torch.device("cpu"))
    (x, scale), kwargs = _inputs()
    compiled.prepare(x, scale, **kwargs)

    with torch.no_grad():
        program.state_dict["linear.weight"].add_(1)
    with pytest.raises(HipepUnsupportedError, match="state changed"):
        compiled.prepare(x, scale, **kwargs)
    (wide, _), _ = _inputs(batch=5)
    with pytest.raises(HipepUnsupportedError, match="state changed"):
        compiled(wide, scale, **kwargs)
    assert len(fake_native) == 1

    # A program compiled after the update sees the new weights.
    _export.CompiledProgram(program, torch.device("cpu")).prepare(x, scale, **kwargs)
    assert len(fake_native) == 2


def test_concurrent_calls_compile_a_signature_once(fake_native, monkeypatch):
    compiled = _export.CompiledProgram(_program(), torch.device("cpu"))
    (x, scale), kwargs = _inputs()
    started = threading.Event()
    release = threading.Event()
    real_compile = compiled._compile

    def slow_compile(*args):
        started.set()
        assert release.wait(timeout=30)
        return real_compile(*args)

    monkeypatch.setattr(compiled, "_compile", slow_compile)
    errors = []

    def call():
        try:
            compiled.prepare(x, scale, **kwargs)
        except BaseException as error:  # reported on the main thread
            errors.append(error)

    threads = [threading.Thread(target=call) for _ in range(4)]
    threads[0].start()
    assert started.wait(timeout=30)
    for thread in threads[1:]:
        thread.start()
    release.set()
    for thread in threads:
        thread.join(timeout=30)
    assert not errors
    assert len(fake_native) == 1


def test_failed_compilation_is_not_cached(fake_native, monkeypatch):
    compiled = _export.CompiledProgram(_program(), torch.device("cpu"))
    (x, scale), kwargs = _inputs()
    real_compile = compiled._compile
    monkeypatch.setattr(
        compiled,
        "_compile",
        lambda *args: (_ for _ in ()).throw(HipepUnsupportedError("no")),
    )
    for _ in range(2):
        with pytest.raises(HipepUnsupportedError, match="no"):
            compiled.prepare(x, scale, **kwargs)
    monkeypatch.setattr(compiled, "_compile", real_compile)
    compiled.prepare(x, scale, **kwargs)
    assert len(fake_native) == 1


def test_waiter_of_a_failed_build_does_not_race_a_newer_builder(
    fake_native, monkeypatch
):
    compiled = _export.CompiledProgram(_program(), torch.device("cpu"))
    (x, scale), kwargs = _inputs()
    real_compile = compiled._compile
    first_started = threading.Event()
    fail_first = threading.Event()
    second_started = threading.Event()
    release_rest = threading.Event()
    guard = threading.Lock()
    state = {"calls": 0, "active": 0, "max_active": 0}

    def compile_(*args):
        with guard:
            state["calls"] += 1
            call = state["calls"]
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
        try:
            if call == 1:
                first_started.set()
                assert fail_first.wait(timeout=30)
                raise HipepUnsupportedError("first build fails")
            second_started.set()
            assert release_rest.wait(timeout=30)
            return real_compile(*args)
        finally:
            with guard:
                state["active"] -= 1

    monkeypatch.setattr(compiled, "_compile", compile_)

    def call():
        try:
            compiled.prepare(x, scale, **kwargs)
        except HipepUnsupportedError:
            pass

    first = threading.Thread(target=call)
    waiter = threading.Thread(target=call)
    first.start()
    assert first_started.wait(timeout=30)
    waiter.start()
    time.sleep(0.3)  # let the waiter block on the first build's lock
    fail_first.set()
    first.join(timeout=30)
    assert second_started.wait(timeout=30)
    newcomer = threading.Thread(target=call)
    newcomer.start()
    time.sleep(0.3)  # a racing newcomer would start a concurrent build now
    release_rest.set()
    for thread in (waiter, newcomer):
        thread.join(timeout=30)
    assert state["max_active"] == 1
    assert not compiled._building


def test_cache_drops_the_least_recently_used_signature(fake_native):
    compiled = _export.CompiledProgram(
        _program(), torch.device("cpu"), max_cache_size=2
    )
    built = []

    def get(key):
        return compiled._cached(key, lambda: built.append(key) or key)

    for key in ("a", "b", "a", "c"):  # "b" is the least recently used at "c"
        get(key)
    assert built == ["a", "b", "c"]
    get("a")
    assert built == ["a", "b", "c"]
    get("b")
    assert built == ["a", "b", "c", "b"]
    assert len(compiled._compiled) == 2


@pytest.mark.parametrize("size", [0, -1, 1.5, True])
def test_cache_size_must_be_a_positive_int(size):
    with pytest.raises(ValueError, match="max_cache_size"):
        _export.CompiledProgram(_program(), torch.device("cpu"), max_cache_size=size)


def test_rejects_autocast(fake_native):
    compiled = _export.CompiledProgram(_program(), torch.device("cpu"))
    (x, scale), kwargs = _inputs()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(HipepUnsupportedError, match="autocast"):
            compiled(x, scale, **kwargs)
    assert not fake_native
    compiled.prepare(x, scale, **kwargs)
    assert len(fake_native) == 1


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


def test_load_model_supports_postponed_dataclass_annotations(tmp_path):
    source = tmp_path / "model.py"
    source.write_text(
        textwrap.dedent(
            """
            from __future__ import annotations

            import dataclasses

            import torch

            @dataclasses.dataclass
            class Config:
                width: int = 2

            model = torch.nn.Linear(4, Config().width)
            example_inputs = (torch.randn(3, 4),)
            """
        )
    )
    program, _, _ = runner.load_model(source)
    assert isinstance(program, torch.export.ExportedProgram)

    (tmp_path / "broken.py").write_text("raise RuntimeError('boom')\n")
    with pytest.raises(RuntimeError, match="boom"):
        runner.load_model(tmp_path / "broken.py")
    assert "hip_torch_runner_model" not in sys.modules


@pytest.mark.parametrize(
    "actual, expected, passed",
    [
        (torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0001]), True),
        (torch.tensor([1.0, 2.0]), torch.tensor([2.0, 1.0]), False),
        (torch.tensor([2.0, 4.0]), torch.tensor([1.0, 2.0]), False),
        (torch.tensor([1.0, float("inf")]), torch.tensor([1.0, float("inf")]), True),
        (torch.tensor([1.0, float("nan")]), torch.tensor([1.0, 2.0]), False),
        (torch.tensor([1.0, float("nan")]), torch.tensor([1.0, float("nan")]), True),
        (torch.tensor([float("nan"), 1.0]), torch.tensor([1.0, float("nan")]), False),
        (torch.tensor([float("inf")]), torch.tensor([float("-inf")]), False),
        (torch.tensor([float("nan")]), torch.tensor([float("inf")]), False),
        (torch.tensor([1, 2]), torch.tensor([1, 2]), True),
        (torch.tensor([1, 2]), torch.tensor([1, 3]), False),
        (torch.zeros(2), torch.zeros(2), True),
        (torch.zeros(2), torch.zeros(3), False),
    ],
)
def test_compare(actual, expected, passed):
    assert runner.compare(actual, expected, cosine=0.999, rel_l2=0.1)[0] is passed


def test_runner_no_run_only_compiles(tmp_path, monkeypatch):
    calls = []

    class Compiled:
        device = torch.device("cpu")

        def prepare(self, *args, **kwargs):
            calls.append("prepare")

        def __call__(self, *args, **kwargs):
            calls.append("run")

    monkeypatch.setattr(runner, "compile_exported", lambda *_, **__: Compiled())
    pt2 = tmp_path / "model.pt2"
    torch.export.save(_program(), pt2)
    assert runner.run(["-m", str(pt2), "--no-run"]) == runner.EXIT_OK
    assert calls == ["prepare"]
    with pytest.raises(SystemExit):
        runner.run(["-m", str(pt2), "--no-run", "--verify"])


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
