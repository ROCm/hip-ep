#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""GPU-free checks of the vLLM plugin.

The compilation and attention-mapping logic lives in modules that do not import
vLLM, so it is tested without it. The vLLM bindings (platform, compiler
interface, attention backend) are tested when vLLM is importable.
"""

import importlib
import importlib.util
import logging
import subprocess
import sys
import types
from pathlib import Path
from unittest import mock

import pytest
import torch

import pytorch_hip.vllm as plugin
from pytorch_hip import HipepError, HipepUnsupportedError, _backend
from pytorch_hip.vllm import _paged, _regions

requires_vllm = pytest.mark.skipif(
    importlib.util.find_spec("vllm") is None, reason="vLLM is not importable"
)
PYPROJECT = Path(__file__).parents[3] / "python" / "pytorch_hip.pyproject.toml.in"


# Plugin gating and packaging


@pytest.mark.parametrize(
    ("value", "enabled"),
    [
        (None, False),
        ("", False),
        ("other", False),
        ("hipep2", False),
        ("hipep", True),
        ("a, hipep ,b", True),
    ],
)
def test_platform_plugin_is_inert_unless_named(monkeypatch, value, enabled):
    environ = {} if value is None else {"VLLM_PLUGINS": value}
    monkeypatch.setattr("os.environ", environ)
    assert plugin.explicitly_enabled() is enabled
    assert plugin.register_platform() == (plugin.PLATFORM_QUALNAME if enabled else None)
    # An inactive plugin must not change vLLM's environment either.
    forced = {key: environ.get(key) for key in plugin.FORCED_ENVIRONMENT}
    assert (forced == plugin.FORCED_ENVIRONMENT) is enabled


def test_plugin_package_imports_neither_vllm_nor_torch():
    root = str(PYPROJECT.parent)
    code = (
        f"import sys; sys.path.insert(0, {root!r}); import pytorch_hip.vllm;"
        "assert not {'vllm', 'torch'} & set(sys.modules), sorted(sys.modules)"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True)


def test_wheel_declares_the_plugin():
    tomllib = pytest.importorskip("tomllib")
    project = tomllib.loads(PYPROJECT.read_text())
    entry = project["project"]["entry-points"]["vllm.platform_plugins"]
    assert entry == {plugin.PLUGIN_NAME: "pytorch_hip.vllm:register_platform"}
    assert "pytorch_hip.vllm" in project["tool"]["setuptools"]["packages"]
    # The entry point resolves to the function the tests above exercise.
    module, function = entry[plugin.PLUGIN_NAME].split(":")
    assert (
        getattr(importlib.import_module(module), function) is plugin.register_platform
    )


def test_only_the_vllm_subpackage_imports_vllm():
    root = PYPROJECT.parent / "pytorch_hip"
    for path in root.rglob("*.py"):
        if "vllm" in path.relative_to(root).parts[:1]:
            continue
        for line in path.read_text().splitlines():
            assert not line.strip().startswith(("import vllm", "from vllm")), path


# Attention metadata mapping, against a stubbed kernel


class _Kernel:
    """Stands in for pytorch_hip._attention."""

    def __init__(self):
        self.calls = []
        self.checks = []
        self.failure = None

    def paged_attention(self, *args, **kwargs):
        self.calls.append((args, kwargs))

    def check_status(self, status, ignore_write_conflict=None):
        self.checks.append(status)
        if self.failure:
            raise HipepError(self.failure)


@pytest.fixture
def kernel(monkeypatch):
    stub = _Kernel()
    module = types.ModuleType("pytorch_hip._attention")
    module.paged_attention = stub.paged_attention
    module.check_status = stub.check_status
    monkeypatch.setitem(sys.modules, "pytorch_hip._attention", module)
    return stub


def _lhbnc_layer(blocks=6, block_size=16, heads=2, dim=8):
    """One layer's cache as vLLM binds it: logical [blocks, 2, block, heads*dim]
    with the K and V groups outermost in memory."""
    raw = torch.zeros(2, blocks, block_size, heads * dim, dtype=torch.float16)
    return raw.permute(1, 0, 2, 3)


def _step(layer_count=3, tokens=7, lengths=((5, 3), (4, 4)), slots=None):
    """Metadata for requests of (sequence length, query length), padded."""
    seq_lens = torch.tensor([seq for seq, _ in lengths] + [0, 0], dtype=torch.int32)
    starts = [0]
    for _, query in lengths:
        starts.append(starts[-1] + query)
    # vLLM sizes these for the largest batch.
    query_start_loc = torch.tensor(starts + [starts[-1]] * 2, dtype=torch.int32)
    block_table = torch.arange(4 * 5, dtype=torch.int32).reshape(4, 5)
    return _paged.step_metadata(
        tokens,
        query_start_loc,
        seq_lens,
        block_table,
        torch.arange(tokens) if slots is None else slots,
        len(lengths),
        layer_count,
    )


def test_step_metadata_maps_vllm_tensors_to_the_kernel_arguments():
    step = _step()
    assert step.query_start.tolist() == [0, 3, 7]
    # vLLM's seq_lens include this step's query; the kernel takes what came before.
    assert step.past_lengths.tolist() == [2, 0]
    assert tuple(step.block_table.shape) == (2, 5)
    assert step.status.tolist() == [0]
    for tensor in (step.query_start, step.past_lengths, step.block_table, step.status):
        assert tensor.dtype == torch.int32


def test_step_metadata_converts_int64_inputs():
    step = _paged.step_metadata(
        1,
        torch.tensor([0, 1, 1]),
        torch.tensor([3, 0]),
        torch.zeros(2, 3, dtype=torch.int64),
        torch.zeros(1, dtype=torch.int64),
        1,
        1,
    )
    assert step.query_start.dtype == step.block_table.dtype == torch.int32
    assert step.past_lengths.tolist() == [2]


def test_a_write_conflict_of_a_dummy_batch_is_ignored():
    # vLLM's warm-up: no blocks, and every slot says "do not store".
    step = _step(layer_count=1, slots=torch.full((7,), -1))
    step.status.fill_(8)
    step.layer_done()
    assert step.checked


@pytest.mark.parametrize(
    ("status", "slots"),
    [
        (8, [0, 1, 2, 3, 4, 5, 6]),
        (8, [-1, -1, -1, -1, -1, -1, 6]),  # one real token
        (6, [-1] * 7),
    ],
)
def test_other_failures_are_not_mistaken_for_a_dummy_batch(status, slots):
    step = _step(layer_count=1, slots=torch.tensor(slots))
    step.status.fill_(status)
    with pytest.raises(HipepError, match=f"status {status}"):
        step.layer_done()


def test_status_is_read_back_once_after_the_last_layer(kernel):
    step = _step(layer_count=3)
    step.layer_done()
    step.layer_done()
    assert kernel.checks == []
    step.layer_done()
    assert kernel.checks == [step.status]
    step.check()
    assert len(kernel.checks) == 1


def test_a_kernel_failure_is_raised_not_lost(kernel):
    kernel.failure = "block table index out of range"
    step = _step(layer_count=1)
    with pytest.raises(HipepError, match="block table index"):
        step.layer_done()


def test_kv_cache_views_alias_the_layer_cache():
    cache = _lhbnc_layer()
    keys, values = _paged.split_kv_cache(cache, 2, 8)
    assert tuple(keys.shape) == tuple(values.shape) == (6, 16, 2, 8)
    assert keys.is_contiguous() and values.is_contiguous()
    keys[3, 5, 1, 2] = 1
    values[0, 0, 0, 0] = 2
    assert cache[3, 0, 5, 1 * 8 + 2] == 1
    assert cache[0, 1, 0, 0] == 2


def test_other_kv_cache_layouts_are_rejected():
    interleaved = torch.zeros(6, 2, 16, 16, dtype=torch.float16)
    with pytest.raises(ValueError, match="LHBNC"):
        _paged.split_kv_cache(interleaved, 2, 8)
    with pytest.raises(ValueError, match="blocks, 2, block"):
        _paged.split_kv_cache(torch.zeros(6, 16, 2, 8), 2, 8)


# Compiling vLLM subgraphs


class _Range:
    def __init__(self, start, end):
        self.start, self.end = start, end

    def is_single_size(self):
        return self.start == self.end

    def __str__(self):
        return f"({self.start}, {self.end})"


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up = torch.nn.Linear(16, 32)

    def forward(self, x):
        return torch.nn.functional.gelu(self.up(x)).view(x.shape[0], 2, 16)


def _capture(model):
    """The Dynamo graph of ``model`` as vLLM's piecewise backend receives it:
    weights, the dynamic size and the tensor as inputs, with FakeTensor example
    values."""
    captured = []

    def backend(graph_module, example_inputs):
        captured.append(graph_module)
        return graph_module.forward

    torch._dynamo.reset()
    with torch.no_grad():
        torch.compile(model.eval(), backend=backend, dynamic=True)(torch.randn(5, 16))
    graph = captured[0]
    fakes = [
        node.meta["example_value"]
        for node in graph.graph.nodes
        if node.op == "placeholder"
    ]
    return graph, fakes


@pytest.fixture(scope="module")
def subgraph():
    return _capture(_Layer())


class _Compiler:
    """Stands in for compile_region: records calls, runs the graph eagerly."""

    def __init__(self):
        self.calls = []

    def __call__(
        self, graph_module, example_inputs, *, options=None, mode=None, executables=None
    ):
        assert options == {"require_full_compilation": True}
        self.calls.append((graph_module, list(example_inputs)))
        # Every call imports a module of its own, so each needs a native compile.
        module = f"module {len(self.calls)}".encode()
        executable = executables(
            (module, 0, 1), lambda: (lambda *args: graph_module(*args))
        )
        return executable


@pytest.fixture
def compiler(monkeypatch):
    stub = _Compiler()
    monkeypatch.setattr(_backend, "compile_region", stub)
    _regions.STATS.reset()
    yield stub
    _regions.STATS.reset()


def _arguments(fakes, tokens):
    weights = [torch.randn(*fake.shape) for fake in fakes[:2]]
    return [*weights, tokens, torch.randn(tokens, 16)]


def test_a_range_compiles_dynamically_from_real_stand_ins(subgraph, compiler):
    graph, fakes = subgraph
    # vLLM compiles inside Dynamo, where a fake mode can be ambient.
    with torch._subclasses.fake_tensor.FakeTensorMode():
        _regions.compile_subgraph(graph, fakes, _Range(2, 64))
    assert len(compiler.calls) == 1
    compiled_graph, args = compiler.calls[0]
    assert compiled_graph is graph
    stand_ins = [a for a in args if isinstance(a, torch.Tensor)]
    assert len(stand_ins) == 3
    assert not any(isinstance(t, torch._subclasses.FakeTensor) for t in stand_ins)
    # Sized inside the symbol's range; the weights keep their shapes.
    assert [tuple(t.shape) for t in stand_ins[:2]] == [(32, 16), (32,)]
    assert stand_ins[2].shape[0] >= 2
    # The size arrives as the same symbol the graph's shapes use.
    assert args[2] is fakes[2]
    assert _regions.STATS.snapshot() == {
        "native_compiles": 1,
        "reused": 0,
        "fallbacks": 0,
    }


def test_one_token_runs_a_separately_compiled_graph(subgraph, compiler):
    graph, fakes = subgraph
    run = _regions.compile_subgraph(graph, fakes, _Range(1, 64))
    # Dynamo bounds the size below by 2, so size 1 needs its own executable.
    assert len(compiler.calls) == 2
    wrapper, stand_ins = compiler.calls[1]
    assert [tuple(t.shape) for t in stand_ins] == [(32, 16), (32,), (1, 16)]
    assert isinstance(wrapper, torch.fx.GraphModule) and wrapper is not graph
    assert _regions.STATS.snapshot() == {
        "native_compiles": 2,
        "reused": 0,
        "fallbacks": 0,
    }

    for tokens in (1, 5, 64):
        args = _arguments(fakes, tokens)
        torch.testing.assert_close(run(*args), graph(*args))
    # Sizes between the lower bound and the end of the range take the dynamic one.
    dynamic = compiler.calls[0][0]
    assert dynamic is graph


def test_one_token_is_unavailable_outside_the_compiled_range(subgraph, compiler):
    graph, fakes = subgraph
    run = _regions.compile_subgraph(graph, fakes, _Range(2, 64))
    assert len(compiler.calls) == 1
    # A range that excludes 1 compiles no variant; vLLM never runs it there.
    run(*_arguments(fakes, 2))


def test_a_single_size_compiles_statically_with_the_size_as_a_constant(
    subgraph, compiler
):
    graph, fakes = subgraph
    run = _regions.compile_subgraph(graph, [*fakes[:2], 3, fakes[3]], _Range(3, 3))
    assert len(compiler.calls) == 1
    wrapper, stand_ins = compiler.calls[0]
    assert [tuple(t.shape) for t in stand_ins] == [(32, 16), (32,), (3, 16)]
    args = _arguments(fakes, 3)
    torch.testing.assert_close(run(*args), graph(*args))


def _capture_inputs(model, *inputs):
    """``_capture`` for a model with other inputs."""
    captured = []

    def backend(graph_module, example_inputs):
        captured.append(graph_module)
        return graph_module.forward

    torch._dynamo.reset()
    with torch.no_grad():
        torch.compile(model.eval(), backend=backend, dynamic=True)(*inputs)
    graph = captured[0]
    placeholders = [n for n in graph.graph.nodes if n.op == "placeholder"]
    return graph, [n.meta["example_value"] for n in placeholders]


class _DataScale(torch.nn.Module):
    """Reads its weight through ``.data``, as vLLM's RMSNorm does."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(16))

    def forward(self, x):
        return x * self.weight.data


def test_a_weight_read_through_data_stays_an_input(compiler):
    graph, fakes = _capture_inputs(_DataScale(), torch.randn(5, 16))
    getter = torch._C._autograd._get_data_attr
    assert any(node.target is getter for node in graph.graph.nodes)
    run = _regions.compile_subgraph(graph, fakes, _Range(2, 64))
    compiled_graph = compiler.calls[0][0]
    assert not any(node.target is getter for node in compiled_graph.graph.nodes)
    weight, x = torch.randn(16), torch.randn(4, 16)
    args = [
        4 if isinstance(f, torch.SymInt) else weight if f.dim() == 1 else x
        for f in fakes
    ]
    torch.testing.assert_close(run(*args)[0], x * weight)


def test_compilation_is_isolated_from_vllms_tracing(subgraph, monkeypatch):
    graph, fakes = subgraph
    seen = []

    def compile_region(graph, args, **kwargs):
        seen.append((type(torch.ones(1)), torch._guards.TracingContext.try_get()))
        return graph

    monkeypatch.setattr(_backend, "compile_region", compile_region)
    fake_mode = fakes[0].fake_mode
    context = torch._guards.TracingContext(fake_mode)
    # The range covers the dynamic and the one-token graph.
    with torch._guards.tracing(context), fake_mode:
        _regions.compile_subgraph(graph, fakes, _Range(1, 64))
    assert seen == [(torch.Tensor, None)] * 2


class _Embed(torch.nn.Module):
    """Takes ids and positions, whose lengths are one token count."""

    def __init__(self):
        super().__init__()
        self.table = torch.nn.Parameter(torch.randn(32, 16))

    def forward(self, ids, positions):
        embedding = torch.nn.functional.embedding
        return embedding(ids, self.table) + embedding(
            positions[: ids.shape[0]], self.table
        )


def test_ids_and_positions_share_one_token_count(compiler):
    # Other lengths in the capture keep Dynamo from giving both one symbol.
    graph, fakes = _capture_inputs(_Embed(), torch.arange(5), torch.arange(7))
    symbols = {str(f.shape[0]) for f in fakes if isinstance(f, torch.Tensor)} - {"32"}
    assert len(symbols) == 2
    run = _regions.compile_subgraph(graph, fakes, _Range(2, 16))

    lengths = [
        a.shape[0]
        for a in compiler.calls[0][1]
        if isinstance(a, torch.Tensor) and a.dim() == 1
    ]
    assert len(lengths) == 2 and lengths[0] == lengths[1]
    # positions[:tokens] is all of positions, and hip-ep cannot lower that slice.
    assert not any(
        isinstance(argument, slice)
        for node in compiler.calls[0][0].graph.nodes
        for argument in node.args
    )

    table = torch.randn(32, 16)

    def arguments(ids, positions):
        vectors = iter((ids, positions))
        return [
            ids.shape[0]
            if isinstance(f, torch.SymInt)
            else table
            if f.dim() == 2
            else next(vectors)
            for f in fakes
        ]

    ids, positions = torch.tensor([3, 1, 4]), torch.tensor([0, 1, 2])
    result = run(*arguments(ids, positions))[0]
    torch.testing.assert_close(result, table[ids] + table[positions])
    with pytest.raises(HipepError, match=r"one token count, but got \[3, 4\]"):
        run(*arguments(ids, torch.arange(4)))


class _VllmParameter(torch.nn.Parameter):
    pass


def test_parameter_subclasses_reach_the_executable_as_tensors(subgraph, monkeypatch):
    graph, fakes = subgraph
    received = []

    def compile_region(graph, args, **kwargs):
        return lambda *args: received.append(args) or graph(*args)

    monkeypatch.setattr(_backend, "compile_region", compile_region)
    run = _regions.compile_subgraph(graph, fakes, _Range(2, 64))
    weight, bias, tokens, x = _arguments(fakes, 3)
    weight = _VllmParameter(weight)
    run(weight, bias, tokens, x)
    # compile_region's executables take only plain tensors and parameters.
    assert type(received[0][0]) is torch.Tensor
    assert received[0][0].data_ptr() == weight.data_ptr()


def test_identical_subgraphs_skip_the_export(compiler):
    cache, runs = _regions.ExecutableCache(), []

    def compiles(model):
        before = len(compiler.calls)
        graph, fakes = _capture(model)
        runs.append(_regions.compile_subgraph(graph, fakes, _Range(1, 64), cache))
        return len(compiler.calls) - before

    assert compiles(_Layer()) == 2  # the range and the single token
    assert compiles(_Layer()) == 0
    assert runs[1] is runs[0]
    # A constant in the graph is part of the key.
    assert compiles(_Twice()) == 2
    assert compiles(_Thrice()) == 2


def test_a_graph_with_its_own_tensors_has_no_key():
    graph = torch.fx.symbolic_trace(_Lifted(1.0))
    assert _regions._graph_key(graph, [torch.zeros(4)], _Range(4, 4)) is None


def test_the_static_wrapper_exports_to_static_torch_mlir(subgraph):
    pytest.importorskip("torch_mlir")
    graph, fakes = subgraph
    inputs = _regions._inspect(fakes)
    wrapper = _regions._tensors_only(graph, (None, None, 1, None))
    stand_ins = [
        _regions._stand_in(
            fakes[position], lambda size: 1 if _backend.is_symbolic(size) else int(size)
        )
        for position in inputs.tensors
    ]
    assembly, _ = _backend.import_mlir(wrapper, stand_ins)
    assert "!torch.vtensor<[1,16],f32>" in assembly.decode()
    assert "?" not in assembly.decode().split("func.func @main")[1].split("{")[0]


def test_an_unsupported_subgraph_raises_unless_fallback_is_requested(
    subgraph, monkeypatch, caplog
):
    graph, fakes = subgraph
    _regions.STATS.reset()

    def refuse(*args, **kwargs):
        raise HipepUnsupportedError("no lowering for aten.foo")

    monkeypatch.setattr(_backend, "compile_region", refuse)
    monkeypatch.delenv(_regions.FALLBACK_ENV, raising=False)
    with pytest.raises(
        HipepUnsupportedError, match="aten.foo.*PYTORCH_HIP_VLLM_FALLBACK"
    ):
        _regions.compile_subgraph(graph, fakes, _Range(2, 64))
    assert _regions.STATS.snapshot() == {
        "native_compiles": 0,
        "reused": 0,
        "fallbacks": 0,
    }

    monkeypatch.setenv(_regions.FALLBACK_ENV, "1")
    with caplog.at_level(logging.WARNING, logger=_regions.logger.name):
        run = _regions.compile_subgraph(graph, fakes, _Range(2, 64))
    assert run is graph
    assert "aten.foo" in caplog.text
    assert _regions.STATS.snapshot() == {
        "native_compiles": 0,
        "reused": 0,
        "fallbacks": 1,
    }
    _regions.STATS.reset()


def test_a_fallback_value_other_than_one_does_not_enable_it(subgraph, monkeypatch):
    graph, fakes = subgraph
    monkeypatch.setattr(
        _backend, "compile_region", mock.Mock(side_effect=HipepUnsupportedError("x"))
    )
    monkeypatch.setenv(_regions.FALLBACK_ENV, "true")
    with pytest.raises(HipepUnsupportedError):
        _regions.compile_subgraph(graph, fakes, _Range(2, 64))


def test_other_compilation_failures_are_not_treated_as_unsupported(
    subgraph, monkeypatch
):
    graph, fakes = subgraph
    monkeypatch.setenv(_regions.FALLBACK_ENV, "1")
    monkeypatch.setattr(
        _backend, "compile_region", mock.Mock(side_effect=HipepError("native failure"))
    )
    with pytest.raises(HipepError, match="native failure"):
        _regions.compile_subgraph(graph, fakes, _Range(2, 64))


def test_inputs_that_are_neither_tensors_nor_sizes_are_unsupported(subgraph, compiler):
    graph, fakes = subgraph
    with pytest.raises(HipepUnsupportedError, match="float graph input"):
        _regions.compile_subgraph(graph, [*fakes, 1.5], _Range(2, 64))


# Sharing native executables between identical layers


class _Native:
    """Replaces hip-ep's native compile: records what is compiled and runs the
    graph the executable was built from, which takes the weights as inputs."""

    def __init__(self, monkeypatch):
        self.compiled = []
        self.graph = None

        def executable(library, device, assembly, output_leaves):
            graph = self.graph
            self.compiled.append(assembly)
            return lambda *tensors: graph(*tensors)

        def compile_region(graph, args, *, options=None, mode=None, executables=None):
            tensors = [a for a in args if isinstance(a, torch.Tensor)]
            assembly, spec = _backend.import_mlir(graph, tensors)
            self.graph = graph
            return _backend._compile_executable(
                None, tensors[0].device, assembly, spec.num_leaves, executables
            )

        monkeypatch.setattr(_backend, "Executable", executable)
        monkeypatch.setattr(_backend, "compile_region", compile_region)


@pytest.fixture
def native(monkeypatch):
    _regions.STATS.reset()
    yield _Native(monkeypatch)
    _regions.STATS.reset()


class _Twice(_Layer):
    def forward(self, x):
        return super().forward(x * 2)


class _Thrice(_Layer):
    def forward(self, x):
        return super().forward(x * 3)


def _concrete(shape):
    return tuple(-1 if isinstance(size, torch.SymInt) else size for size in shape)


def _static_run(model, cache, tokens=3):
    """Compile ``model``'s graph for ``tokens`` tokens; return its runner."""
    graph, fakes = _capture(model)
    examples = [tokens if isinstance(f, torch.SymInt) else f for f in fakes]
    run = _regions.compile_subgraph(graph, examples, _Range(tokens, tokens), cache)

    def call(x):
        by_shape = {(32, 16): model.up.weight, (32,): model.up.bias}
        args = [
            tokens
            if isinstance(f, torch.SymInt)
            else by_shape.get(_concrete(f.shape), x)
            for f in fakes
        ]
        return run(*(a.detach() if isinstance(a, torch.Tensor) else a for a in args))[0]

    return call


def test_identical_layers_with_other_weights_compile_natively_once(native):
    pytest.importorskip("torch_mlir")
    cache = _regions.ExecutableCache()
    torch.manual_seed(0)
    first, second = _Layer(), _Layer()
    run_first, run_second = _static_run(first, cache), _static_run(second, cache)

    assert len(native.compiled) == 1
    assert _regions.STATS.snapshot() == {
        "native_compiles": 1,
        "reused": 1,
        "fallbacks": 0,
    }
    x = torch.randn(3, 16)
    expected = [first.eval()(x), second.eval()(x)]
    assert not torch.allclose(expected[0], expected[1])
    torch.testing.assert_close(run_first(x), expected[0])
    torch.testing.assert_close(run_second(x), expected[1])


def test_graphs_that_differ_in_a_constant_compile_twice(native):
    pytest.importorskip("torch_mlir")
    cache = _regions.ExecutableCache()
    torch.manual_seed(0)
    twice, thrice = _Twice(), _Thrice()
    run_twice, run_thrice = _static_run(twice, cache), _static_run(thrice, cache)

    assert len(native.compiled) == 2
    assert _regions.STATS.snapshot() == {
        "native_compiles": 2,
        "reused": 0,
        "fallbacks": 0,
    }
    x = torch.randn(3, 16)
    torch.testing.assert_close(run_twice(x), twice.eval()(x))
    torch.testing.assert_close(run_thrice(x), thrice.eval()(x))


class _Lifted(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.register_buffer("table", torch.full((4096,), value), persistent=False)

    def forward(self, x):
        return x + self.table[:4]


def test_a_lifted_tensor_with_other_contents_is_not_shared(native):
    pytest.importorskip("torch_mlir")
    cache = _regions.ExecutableCache()
    modules = [_backend.import_mlir(_Lifted(v), [torch.zeros(4)])[0] for v in (1, 2)]
    assert modules[0] != modules[1]
    for module in modules + modules[:1]:
        cache((module, 0, 1), lambda: object())
    assert _regions.STATS.snapshot() == {
        "native_compiles": 2,
        "reused": 1,
        "fallbacks": 0,
    }


def test_the_cache_key_covers_the_device_and_the_outputs():
    cache = _regions.ExecutableCache()
    built = []
    for key in [(b"m", 0, 1), (b"m", 1, 1), (b"m", 0, 2), (b"m", 0, 1)]:
        cache(key, lambda: built.append(key) or key)
    assert built == [(b"m", 0, 1), (b"m", 1, 1), (b"m", 0, 2)]


def test_shape_symbol_names_do_not_split_the_cache():
    module = (
        b'%0 = torch.symbolic_int "s26" {min_val = 2} : !torch.int\n'
        b'%1 = torch.symbolic_int "s27" {min_val = 2} : !torch.int\n'
    )
    renamed = module.replace(b"s26", b"s40").replace(b"s27", b"s41")
    other_range = module.replace(b"min_val = 2", b"min_val = 3")
    assert _regions._canonical(module) == _regions._canonical(renamed)
    assert _regions._canonical(module) != _regions._canonical(other_range)
    assert b"s26" not in _regions._canonical(module)


def test_compile_region_asks_the_cache_before_compiling(monkeypatch):
    built = []
    monkeypatch.setattr(
        _backend, "Executable", lambda *args: built.append(args) or args
    )
    device = types.SimpleNamespace(index=0)
    # Without a cache every call compiles.
    _backend._compile_executable("lib", device, b"m", 1, None)
    _backend._compile_executable("lib", device, b"m", 1, None)
    assert len(built) == 2
    seen = []

    def cache(key, build):
        seen.append(key)
        return "shared"

    assert _backend._compile_executable("lib", device, b"m", 1, cache) == "shared"
    assert seen == [(b"m", 0, 1)] and len(built) == 2


# The vLLM bindings


@pytest.fixture(scope="module")
def vllm_platform():
    """Import the plugin's platform, which imports vLLM's ROCm platform and so
    asks the GPU for its architecture at import."""
    pytest.importorskip("vllm")
    properties = types.SimpleNamespace(gcnArchName="gfx1152")
    with mock.patch.object(
        torch.cuda, "get_device_properties", return_value=properties
    ):
        module = importlib.import_module("pytorch_hip.vllm.platform")
    return module


@pytest.fixture
def current_platform(vllm_platform, monkeypatch):
    import vllm.platforms

    platform = vllm_platform.HipepPlatform()
    monkeypatch.setattr(vllm.platforms, "_current_platform", platform)
    return platform


def _vllm_config(dtype=torch.float16, world_size=1, mode=None, **extra):
    from vllm.config.compilation import CompilationConfig, CompilationMode

    return types.SimpleNamespace(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE if mode is None else mode,
            custom_ops=["all"],
        ),
        parallel_config=types.SimpleNamespace(world_size=world_size),
        model_config=types.SimpleNamespace(dtype=dtype),
        lora_config=None,
        **extra,
    )


@pytest.fixture
def rocm_defaults(monkeypatch):
    """Skip RocmPlatform's own configuration, which needs a full VllmConfig."""
    from vllm.platforms.rocm import RocmPlatform

    monkeypatch.setattr(
        RocmPlatform, "check_and_update_config", classmethod(lambda cls, config: None)
    )


@requires_vllm
def test_platform_forces_the_compilation_settings(vllm_platform, rocm_defaults):
    from vllm.config.compilation import CUDAGraphMode

    config = _vllm_config()
    for _ in range(2):  # vLLM repeats the hook on every VllmConfig.replace()
        vllm_platform.HipepPlatform.check_and_update_config(config)
        compilation = config.compilation_config
        assert compilation.backend == vllm_platform.COMPILER_QUALNAME
        assert compilation.custom_ops == ["none"]
        assert compilation.cudagraph_mode == CUDAGraphMode.NONE
        assert compilation.inductor_compile_config["force_disable_caches"] is True
        assert compilation.use_inductor_graph_partition is False


@requires_vllm
def test_platform_keeps_attention_without_compilation(vllm_platform, rocm_defaults):
    from vllm.config.compilation import CompilationMode, CUDAGraphMode

    config = _vllm_config(mode=CompilationMode.NONE)
    backend = config.compilation_config.backend
    vllm_platform.HipepPlatform.check_and_update_config(config)
    assert config.compilation_config.backend == backend
    assert backend != vllm_platform.COMPILER_QUALNAME
    assert config.compilation_config.cudagraph_mode == CUDAGraphMode.NONE


@requires_vllm
@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"dtype": torch.bfloat16}, "--dtype float16"),
        ({"world_size": 2}, "single GPU"),
        ({"mode": "stock"}, "STOCK_TORCH_COMPILE"),
    ],
)
def test_platform_rejects_what_hipep_cannot_run(
    vllm_platform, rocm_defaults, overrides, message
):
    from vllm.config.compilation import CompilationMode

    if overrides.get("mode") == "stock":
        overrides = {"mode": CompilationMode.STOCK_TORCH_COMPILE}
    with pytest.raises(ValueError, match=message):
        vllm_platform.HipepPlatform.check_and_update_config(_vllm_config(**overrides))


@requires_vllm
def test_platform_rejects_lora(vllm_platform, rocm_defaults):
    config = _vllm_config()
    config.lora_config = object()
    with pytest.raises(ValueError, match="LoRA"):
        vllm_platform.HipepPlatform.check_and_update_config(config)


@requires_vllm
def test_vllm_instantiates_the_compiler_the_platform_names(
    current_platform, rocm_defaults
):
    from vllm.compilation.compiler_interface import CompilerInterface
    from vllm.utils.import_utils import resolve_obj_by_qualname

    config = _vllm_config()
    current_platform.check_and_update_config(config)
    # make_compiler's branch for a backend other than eager and inductor.
    qualname = current_platform.get_compile_backend()
    assert qualname == config.compilation_config.backend
    compiler = resolve_obj_by_qualname(qualname)()
    assert isinstance(compiler, CompilerInterface)
    assert type(compiler).__qualname__ == "HipepCompiler"


@requires_vllm
def test_compiler_interface_returns_no_cache_handle(vllm_platform, subgraph, compiler):
    from pytorch_hip.vllm import compiler as vllm_compiler

    graph, fakes = subgraph
    hipep = vllm_compiler.HipepCompiler()
    # Defining either would hand vLLM a cache key or directory it cannot use.
    assert "compute_hash" not in vars(vllm_compiler.HipepCompiler)
    assert "initialize_cache" not in vars(vllm_compiler.HipepCompiler)
    vllm_compiler.reset_compile_stats()
    compiled, handle = hipep.compile(graph, fakes, {}, _Range(2, 64), key=None)
    assert handle is None
    assert callable(compiled)
    assert vllm_compiler.compile_stats() == {
        "native_compiles": 1,
        "reused": 0,
        "fallbacks": 0,
    }
    vllm_compiler.reset_compile_stats()


@requires_vllm
def test_platform_selects_only_the_hipep_attention_backend(current_platform):
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig

    def selector(**overrides):
        fields = {
            "head_size": 128,
            "dtype": torch.float16,
            "kv_cache_dtype": "auto",
            "block_size": None,
        }
        return AttentionSelectorConfig(**{**fields, **overrides})

    chosen = current_platform.get_attn_backend_cls(None, selector())
    assert chosen == "pytorch_hip.vllm.attention.HipepAttentionBackend"
    # Every layer resolves its backend through the enum.
    assert AttentionBackendEnum["CUSTOM"].get_path() == chosen
    for overrides, reason in [
        ({"dtype": torch.bfloat16}, "dtype not supported"),
        ({"kv_cache_dtype": "fp8"}, "kv_cache_dtype not supported"),
        ({"has_sliding_window": True}, "sliding window not supported"),
        ({"has_sink": True}, "attention sinks not supported"),
        ({"use_mla": True}, "MLA not supported"),
        ({"attn_type": "encoder_decoder"}, "attention type"),
        ({"use_kv_connector": True}, "KV connector not supported"),
    ]:
        with pytest.raises(ValueError, match=reason):
            current_platform.get_attn_backend_cls(None, selector(**overrides))
    with pytest.raises(ValueError, match="own backend"):
        current_platform.get_attn_backend_cls(
            AttentionBackendEnum.FLASH_ATTN, selector()
        )


@requires_vllm
def test_native_ops_are_the_ir_priority(current_platform):
    from dataclasses import asdict

    priority = current_platform.get_default_ir_op_priority(None)
    assert all(order == ["native"] for order in asdict(priority).values())


@requires_vllm
def test_backend_publishes_k_and_v_as_contiguous_head_groups(vllm_platform):
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayout

    from pytorch_hip.vllm.attention import HipepAttentionBackend

    assert HipepAttentionBackend.supported_kv_cache_layouts() == (KVCacheLayout.LHBNC,)
    assert HipepAttentionBackend.forward_includes_kv_cache_update
    assert HipepAttentionBackend.get_supported_kernel_block_sizes() == [MultipleOf(16)]
    spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16
    )
    custom = HipepAttentionBackend.customize_spec(spec)
    assert custom.num_head_slots == 2
    assert custom.state_content_bytes == 2 * 8 * 2
    # The page is the same size: only its shape changes.
    assert custom.page_size_bytes == spec.page_size_bytes
    assert HipepAttentionBackend.customize_spec(custom) == custom


def _impl(vllm_platform, monkeypatch, config=None, **overrides):
    import vllm.config

    from pytorch_hip.vllm.attention import HipepAttentionImpl

    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    arguments = {
        "num_heads": 4,
        "head_size": 8,
        "scale": 0.5,
        "num_kv_heads": 2,
        "alibi_slopes": None,
        "sliding_window": None,
        "kv_cache_dtype": "auto",
    }
    return HipepAttentionImpl(**{**arguments, **overrides})


@requires_vllm
@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"kv_cache_dtype": "fp8"}, "non-FP16 KV cache"),
        ({"alibi_slopes": [0.5]}, "ALiBi"),
        ({"sliding_window": 128}, "sliding-window"),
        ({"logits_soft_cap": 30.0}, "soft capping"),
        ({"sinks": torch.zeros(4)}, "sinks"),
        ({"attn_type": "encoder_decoder"}, "non-decoder"),
        ({"kv_sharing_target_layer_name": "layers.0"}, "sharing a KV cache"),
        ({"chunk_lookback": 2}, "chunk_lookback"),
    ],
)
def test_attention_rejects_what_the_kernel_cannot_serve(
    vllm_platform, monkeypatch, overrides, message
):
    with pytest.raises(NotImplementedError, match=message):
        _impl(vllm_platform, monkeypatch, **overrides)


@requires_vllm
@pytest.mark.parametrize(
    ("config", "message"),
    [
        (
            types.SimpleNamespace(
                model_config=types.SimpleNamespace(dtype=torch.bfloat16),
                parallel_config=types.SimpleNamespace(
                    world_size=1, decode_context_parallel_size=1
                ),
                lora_config=None,
            ),
            "non-FP16",
        ),
        (
            types.SimpleNamespace(
                model_config=types.SimpleNamespace(dtype=torch.float16),
                parallel_config=types.SimpleNamespace(
                    world_size=2, decode_context_parallel_size=1
                ),
                lora_config=None,
            ),
            "multiple GPUs",
        ),
        (
            types.SimpleNamespace(
                model_config=types.SimpleNamespace(dtype=torch.float16),
                parallel_config=types.SimpleNamespace(
                    world_size=1, decode_context_parallel_size=1
                ),
                lora_config=object(),
            ),
            "LoRA",
        ),
    ],
)
def test_attention_rejects_what_the_model_configuration_rules_out(
    vllm_platform, monkeypatch, config, message
):
    with pytest.raises(NotImplementedError, match=message):
        _impl(vllm_platform, monkeypatch, config=config)


def _vllm_step(vllm_platform, layers=2, **kwargs):
    from pytorch_hip.vllm.attention import HipepAttentionMetadataBuilder

    builder = HipepAttentionMetadataBuilder(
        None, [f"layer.{index}" for index in range(layers)], None, torch.device("cpu")
    )
    metadata = builder.build(
        0,
        types.SimpleNamespace(
            num_actual_tokens=7,
            num_reqs=2,
            query_start_loc=torch.tensor([0, 3, 7, 7, 7], dtype=torch.int32),
            seq_lens=torch.tensor([5, 4, 0, 0], dtype=torch.int32),
            block_table_tensor=torch.arange(20, dtype=torch.int32).reshape(4, 5),
            slot_mapping=torch.arange(7),
        ),
    )
    return builder, metadata


@requires_vllm
def test_forward_calls_the_kernel_with_sliced_inputs_and_cache_views(
    vllm_platform, monkeypatch, kernel
):
    impl = _impl(vllm_platform, monkeypatch)
    _, metadata = _vllm_step(vllm_platform, layers=2)
    cache = _lhbnc_layer()
    # Padded to ten tokens; only seven are real.
    query = torch.randn(10, 4, 8, dtype=torch.float16)
    key = torch.randn(10, 2, 8, dtype=torch.float16)
    value = torch.randn(10, 2, 8, dtype=torch.float16)
    output = torch.zeros(10, 4, 8, dtype=torch.float16)

    result = impl.forward(None, query, key, value, cache, metadata, output)

    assert result is output
    ((args, kwargs),) = kernel.calls
    q, k, v, key_cache, value_cache, query_start, past, table, out = args
    assert [t.shape[0] for t in (q, k, v, out)] == [7] * 4
    assert q.data_ptr() == query.data_ptr() and out.data_ptr() == output.data_ptr()
    assert key_cache.data_ptr() == cache[:, 0].data_ptr()
    assert value_cache.data_ptr() == cache[:, 1].data_ptr()
    assert tuple(key_cache.shape) == (6, 16, 2, 8)
    assert query_start.tolist() == [0, 3, 7]
    assert past.tolist() == [2, 0]
    assert tuple(table.shape) == (2, 5)
    assert kwargs == {"scale": 0.5, "status": metadata.status}
    # A single readback per step: not after the first layer.
    assert kernel.checks == []


def test_kernel_inputs_are_contiguous_and_aligned():
    aligned = torch.zeros(8, 4, dtype=torch.float16)
    assert _paged.kernel_input(aligned) is aligned
    # A value sliced out of a fused projection: strided, and offset 8 bytes.
    fused = torch.arange(8 * 12, dtype=torch.float16).reshape(8, 12)
    value = fused[:, 4:8]
    copy = _paged.kernel_input(value)
    assert copy.is_contiguous() and copy.data_ptr() % 16 == 0
    torch.testing.assert_close(copy, value)
    misaligned = torch.zeros(65, dtype=torch.float16)[1:33]
    assert misaligned.is_contiguous() and misaligned.data_ptr() % 16
    assert _paged.kernel_input(misaligned).data_ptr() % 16 == 0


@requires_vllm
def test_forward_checks_the_status_once_after_the_last_layer(
    vllm_platform, monkeypatch, kernel
):
    impl = _impl(vllm_platform, monkeypatch)
    _, metadata = _vllm_step(vllm_platform, layers=3)
    tensors = (
        torch.zeros(7, 4, 8, dtype=torch.float16),
        torch.zeros(7, 2, 8, dtype=torch.float16),
        torch.zeros(7, 2, 8, dtype=torch.float16),
    )
    output = torch.zeros(7, 4, 8, dtype=torch.float16)
    for layer in range(3):
        impl.forward(None, *tensors, _lhbnc_layer(), metadata, output)
        assert len(kernel.checks) == (1 if layer == 2 else 0)
    assert kernel.checks == [metadata.status]

    kernel.failure = "bad block"
    _, failing = _vllm_step(vllm_platform, layers=1)
    with pytest.raises(HipepError, match="bad block"):
        impl.forward(None, *tensors, _lhbnc_layer(), failing, output)


@requires_vllm
def test_an_unchecked_step_is_checked_when_the_next_is_built(
    vllm_platform, monkeypatch, kernel
):
    impl = _impl(vllm_platform, monkeypatch)
    builder, metadata = _vllm_step(vllm_platform, layers=2)
    tensors = (
        torch.zeros(7, 4, 8, dtype=torch.float16),
        torch.zeros(7, 2, 8, dtype=torch.float16),
        torch.zeros(7, 2, 8, dtype=torch.float16),
    )
    impl.forward(
        None,
        *tensors,
        _lhbnc_layer(),
        metadata,
        torch.zeros(7, 4, 8, dtype=torch.float16),
    )
    assert kernel.checks == []  # the step stopped after one of two layers
    kernel.failure = "late failure"
    with pytest.raises(HipepError, match="late failure"):
        builder.build(
            0,
            types.SimpleNamespace(
                num_actual_tokens=1,
                num_reqs=1,
                query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
                seq_lens=torch.tensor([1], dtype=torch.int32),
                block_table_tensor=torch.zeros(1, 5, dtype=torch.int32),
                slot_mapping=torch.zeros(1, dtype=torch.int64),
            ),
        )


@requires_vllm
def test_a_late_check_does_not_trust_the_overwritten_slot_mapping(vllm_platform):
    builder, metadata = _vllm_step(vllm_platform, layers=2)
    metadata.layer_done()  # the step stopped after one of two layers
    metadata.status.fill_(8)
    # vLLM prepares a dummy batch next, in the same tensor.
    metadata.slot_mapping.fill_(-1)
    with pytest.raises(HipepError, match="status 8"):
        builder.build(0, None)


@requires_vllm
def test_the_memory_profiling_run_has_no_metadata(vllm_platform, monkeypatch, kernel):
    impl = _impl(vllm_platform, monkeypatch)
    output = torch.ones(3, 4, 8, dtype=torch.float16)
    result = impl.forward(None, output, output, output, torch.empty(0), None, output)
    assert result is output
    assert not output.any()
    assert kernel.calls == [] and kernel.checks == []


@requires_vllm
def test_forward_rejects_a_missing_key_and_a_foreign_layout(
    vllm_platform, monkeypatch, kernel
):
    impl = _impl(vllm_platform, monkeypatch)
    _, metadata = _vllm_step(vllm_platform)
    output = torch.zeros(7, 4, 8, dtype=torch.float16)
    query = torch.zeros(7, 4, 8, dtype=torch.float16)
    with pytest.raises(NotImplementedError, match="keys and values"):
        impl.forward(None, query, None, None, _lhbnc_layer(), metadata, output)
    kv = torch.zeros(7, 2, 16, 16, dtype=torch.float16)
    with pytest.raises(ValueError, match="LHBNC"):
        impl.forward(None, query, query[:, :2], query[:, :2], kv, metadata, output)
    assert kernel.calls == []
