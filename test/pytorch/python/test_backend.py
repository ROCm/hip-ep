#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""GPU-free checks of the torch.compile backend contract."""

import importlib.util
import os
import sys
import threading
from importlib.metadata import PackageNotFoundError, distribution, entry_points

import pytest
import torch

from pytorch_hip import HipepError, HipepUnsupportedError
from pytorch_hip import _backend, _native
from pytorch_hip._backend import (
    _blob_hooks,
    _private_symbols,
    compile_region,
    import_mlir,
    input_signature,
    reject_aliased_outputs,
    symbolic_dimensions,
)


# What hipep_pytorch_capabilities_json() lists as keep_whole.
KEEP_WHOLE = (
    "aten.scaled_dot_product_attention",
    "aten.native_layer_norm",
    "aten.native_group_norm",
)


def test_wheel_registers_backend():
    try:
        distribution("pytorch-hip")
    except PackageNotFoundError:
        pytest.skip("pytorch-hip is not installed; the entry point is absent")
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


def test_missing_library_raises_instead_of_falling_back(monkeypatch, tmp_path):
    # Reach the library lookup on a host without ROCm: the graph is accepted as
    # a ROCm graph up to that point.
    device = torch.device("cuda", 0)
    monkeypatch.setattr(torch.version, "hip", "7.0")
    monkeypatch.setattr(
        _backend, "input_signature", lambda *_: ((device, torch.float32, (2,)),)
    )
    monkeypatch.setenv(_native.LIBRARY_ENV, str(tmp_path / "missing.dll"))
    with torch.inference_mode():
        with pytest.raises(HipepError, match="library is missing") as raised:
            compile_region(
                torch.fx.symbolic_trace(torch.nn.Identity()), (torch.ones(2),)
            )
    assert not isinstance(raised.value, HipepUnsupportedError)


def test_import_rejects_as_strided_over_an_input():
    pytest.importorskip("torch_mlir")

    class OverInput(torch.nn.Module):
        def forward(self, x):
            return torch.as_strided(x, (2, 2), (1, 2)) * 2

    class OverView(torch.nn.Module):
        def forward(self, x):
            return torch.as_strided(x.t(), (2, 2), (1, 2)) * 2

    class OverIntermediate(torch.nn.Module):
        def forward(self, x):
            return torch.as_strided(x * 2, (2, 2), (1, 2))

    for module in (OverInput, OverView):
        with pytest.raises(HipepUnsupportedError, match="as_strided"):
            import_mlir(module(), (torch.randn(4, 4),), keep_whole=KEEP_WHOLE)
    # A value the graph computes has a known layout.
    import_mlir(OverIntermediate(), (torch.randn(4, 4),), keep_whole=KEEP_WHOLE)


def test_import_reports_a_dtype_torch_mlir_cannot_import():
    pytest.importorskip("torch_mlir")

    class Unsigned(torch.nn.Module):
        def forward(self, x):
            return (x.to(torch.uint16) + 1).to(torch.float32)

    with pytest.raises(HipepUnsupportedError, match="could not import"):
        import_mlir(Unsigned(), (torch.randn(4),), keep_whole=KEEP_WHOLE)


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


@pytest.mark.skipif(
    importlib.util.find_spec("torch_mlir") is None, reason="requires torch-mlir"
)
def test_import_rejects_state_mutation():
    class Counter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("count", torch.zeros(3))

        def forward(self, x):
            self.count.add_(1)
            return x + self.count

    # Export records the in-place update only once it is decomposed.
    with pytest.raises(HipepUnsupportedError, match="without mutations"):
        import_mlir(Counter(), (torch.ones(3),), keep_whole=KEEP_WHOLE)


@pytest.mark.skipif(
    importlib.util.find_spec("torch_mlir") is None, reason="requires torch-mlir"
)
def test_import_rejects_input_mutation():
    class Mutate(torch.nn.Module):
        def forward(self, x):
            x.add_(1)
            return x * 2

    # Functionalization turns the in-place update into an extra graph result.
    with pytest.raises(HipepUnsupportedError, match="without mutations"):
        import_mlir(Mutate(), (torch.ones(3),), keep_whole=KEEP_WHOLE)


@pytest.mark.skipif(
    importlib.util.find_spec("torch_mlir") is None, reason="requires torch-mlir"
)
@pytest.mark.parametrize(
    "module, example, op",
    [
        (torch.nn.LayerNorm(8), torch.ones(2, 4, 8), "torch.aten.native_layer_norm"),
        (torch.nn.GroupNorm(4, 8), torch.ones(2, 8, 5), "torch.aten.native_group_norm"),
    ],
)
def test_import_keeps_norms_whole(module, example, op):
    # A decomposed norm needs FP64 sums that hip-ep cannot run, so the importer
    # leaves the op for hip-ep to lower.
    graph, _ = import_mlir(module.eval(), (example,), keep_whole=KEEP_WHOLE)
    text = graph.text.decode()
    assert op in text
    assert "var_mean" not in text and "f64" not in text


@pytest.mark.skipif(
    importlib.util.find_spec("torch_mlir") is None, reason="requires torch-mlir"
)
def test_import_accepts_a_list_of_weights():
    class FusedBias(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q = torch.nn.Parameter(torch.ones(3))
            self.k = torch.nn.Parameter(torch.zeros(3))

        def forward(self, x):
            # Concatenated weights, as in a fused attention projection bias.
            return x + torch.cat((self.q, self.k))

    # torch-mlir asserts on a list that holds only imported weights.
    graph, _ = import_mlir(FusedBias().eval(), (torch.ones(6),), keep_whole=KEEP_WHOLE)
    assert "torch.aten.cat" in graph.text.decode()


@pytest.mark.skipif(
    importlib.util.find_spec("torch_mlir") is None, reason="requires torch-mlir"
)
def test_import_passes_weights_beside_the_text():
    linear = torch.nn.Linear(4, 3).eval()
    graph, _ = import_mlir(linear, (torch.ones(2, 4),), keep_whole=KEEP_WHOLE)
    text = graph.text.decode()
    # The text names each weight and carries none of its bytes.
    assert "dense_resource<hipep_blob_0>" in text
    assert "dense_resource<hipep_blob_1>" in text
    assert "torch_tensor" not in text and "dialect_resources" not in text
    assert len(graph.blobs) == 2
    by_size = {blob.numel(): blob for blob in graph.blobs}
    assert torch.equal(by_size[12], linear.weight.detach())
    assert torch.equal(by_size[3], linear.bias.detach())


@pytest.mark.skipif(
    importlib.util.find_spec("torch_mlir") is None, reason="requires torch-mlir"
)
def test_a_weight_resolved_twice_keeps_one_resource_key():
    from torch_mlir.ir import Context, InsertionPoint, Location, Module, Type
    from torch_mlir.dialects import torch as torch_dialect

    class FakeContext:
        def tensor_to_vtensor_type(self, tensor):
            return Type.parse(f"!torch.vtensor<{list(tensor.shape)},f32>")

    class FakeImporter:
        _cc = FakeContext()

    weight = torch.arange(6.0).reshape(2, 3)
    with Context() as context, Location.unknown():
        torch_dialect.register_dialect(context)
        module = Module.create()
        hooks = _blob_hooks()
        with InsertionPoint(module.body):
            # A tied embedding and output head reach the hooks as two requests
            # for one tensor. Parsing the key twice would give the second
            # handle a uniquified key (hipep_blob_0_1), which then names no blob.
            hooks.resolve_literal(FakeImporter(), weight, None)
            hooks.resolve_literal(FakeImporter(), weight, None)
        text = str(module)
    assert len(hooks.blobs) == 1
    assert text.count("dense_resource<hipep_blob_0>") == 2
    assert "hipep_blob_0_" not in text


@pytest.mark.skipif(
    importlib.util.find_spec("torch_mlir") is None, reason="requires torch-mlir"
)
def test_views_of_one_storage_keep_their_own_blobs():
    from torch_mlir.ir import Context, InsertionPoint, Location, Module, Type
    from torch_mlir.dialects import torch as torch_dialect

    class FakeContext:
        def tensor_to_vtensor_type(self, tensor):
            return Type.parse(f"!torch.vtensor<{list(tensor.shape)},f32>")

    class FakeImporter:
        _cc = FakeContext()

    weight = torch.arange(9.0).reshape(3, 3)
    # A transpose shares the pointer, dtype and shape; a lazy negation shares
    # the storage and holds the unnegated values until it is resolved.
    views = [weight, weight.t(), torch._neg_view(weight)]
    with Context() as context, Location.unknown():
        torch_dialect.register_dialect(context)
        module = Module.create()
        hooks = _blob_hooks()
        with InsertionPoint(module.body):
            for view in views:
                hooks.resolve_literal(FakeImporter(), view, None)
    assert len(hooks.blobs) == 3
    for blob, view in zip(hooks.blobs, views):
        assert torch.equal(blob, torch.resolve_neg(view))
        assert blob.is_contiguous() and not blob.is_neg()


@pytest.mark.skipif(
    importlib.util.find_spec("torch_mlir") is None, reason="requires torch-mlir"
)
def test_import_accepts_a_non_persistent_buffer():
    class Positions(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("table", torch.arange(4.0), persistent=False)

        def forward(self, x):
            return x + self.table

    # torch-mlir looks buffers up in the state dict, which omits this one.
    graph, _ = import_mlir(Positions().eval(), (torch.ones(4),), keep_whole=KEEP_WHOLE)
    assert "torch.aten.add.Tensor" in graph.text.decode()


def _exported(module):
    return torch.export.export(
        module, (torch.ones(2, 3),), strict=False
    ).run_decompositions({})


class _ReturnView(torch.nn.Module):
    def forward(self, x):
        return x.view(-1)


class _ReturnValueAndView(torch.nn.Module):
    def forward(self, x):
        y = x + 1
        return y, y.view(-1)


class _ReturnInput(torch.nn.Module):
    def forward(self, x):
        return x


class _ReturnTwice(torch.nn.Module):
    def forward(self, x):
        y = x + 1
        return y, y


class _ReturnSplitViews(torch.nn.Module):
    def forward(self, x):
        first, second = (x + 1).split(1, dim=0)
        return first, second


@pytest.mark.parametrize(
    "module",
    [_ReturnView, _ReturnValueAndView, _ReturnInput, _ReturnTwice, _ReturnSplitViews],
)
def test_outputs_that_alias_are_rejected(module):
    # Native outputs are fresh buffers, which would drop the sharing.
    with pytest.raises(HipepUnsupportedError, match="alias"):
        reject_aliased_outputs(_exported(module()))


def test_independent_outputs_are_accepted():
    class Independent(torch.nn.Module):
        def forward(self, x):
            y = x + 1
            # A view of a fresh intermediate is unobservable when only the
            # view is returned.
            return y.view(-1), x * 2, torch.max(x, dim=1)

    reject_aliased_outputs(_exported(Independent()))


def _symbolic_inputs():
    """Capture the symbolic placeholders Dynamo hands a backend."""
    captured = {}

    def backend(gm, example_inputs):
        captured["graph"] = gm
        captured["inputs"] = example_inputs
        return gm.forward

    compiled = torch.compile(lambda x, y: x + y, backend=backend, dynamic=True)
    compiled(torch.randn(3, 4), torch.randn(3, 4))
    graph, inputs = captured["graph"], captured["inputs"]
    values = {
        node.name: node.meta["example_value"]
        for node in graph.graph.nodes
        if node.op == "placeholder"
    }
    tensors = [v for v in values.values() if isinstance(v, torch.Tensor)]
    return tensors, [tuple(t.shape) for t in tensors], inputs


def test_symbolic_dimensions_share_one_dim_per_symbol():
    tensors, shapes, _ = _symbolic_inputs()
    env = next(
        size.node.shape_env
        for shape in shapes
        for size in shape
        if isinstance(size, torch.SymInt)
    )
    specs, axes = symbolic_dimensions(
        shapes, [(3, 4), (3, 4)], lambda expr: env.var_to_range[expr]
    )
    assert axes == (frozenset({0, 1}), frozenset({0, 1}))
    # Tensors that carry the same symbol get the same Dim, which is what makes
    # the exported program require equal sizes.
    assert specs[0][0] is specs[1][0] and specs[0][1] is specs[1][1]
    assert specs[0][0] is not specs[0][1]


def test_symbolic_dimensions_ignore_calls_outside_the_range():
    _, shapes, _ = _symbolic_inputs()
    env = next(
        size.node.shape_env
        for shape in shapes
        for size in shape
        if isinstance(size, torch.SymInt)
    )
    # The lower bound Dynamo assigns to a dynamic size is 2.
    assert (
        symbolic_dimensions(shapes, [(1, 4), (1, 4)], lambda e: env.var_to_range[e])
        is None
    )
    assert symbolic_dimensions([(2, 3)], [(2, 3)], lambda e: None) is None


def test_input_signature_hides_dynamic_axes():
    x = torch.randn(3, 4)
    assert input_signature([x], [frozenset({0})])[0][2] == (None, 4)
    assert input_signature([x])[0][2] == (3, 4)


def test_private_symbols_loads_posix_extensions_locally(monkeypatch):
    flags = {"value": 0}
    monkeypatch.setattr(sys, "getdlopenflags", lambda: flags["value"], raising=False)
    monkeypatch.setattr(
        sys, "setdlopenflags", lambda v: flags.update(value=v), raising=False
    )
    monkeypatch.setattr(os, "RTLD_LOCAL", 4, raising=False)
    monkeypatch.setattr(os, "RTLD_GLOBAL", 8, raising=False)
    monkeypatch.setattr(os, "RTLD_NOW", 2, raising=False)
    monkeypatch.setattr(os, "RTLD_DEEPBIND", 16, raising=False)

    flags["value"] = 2 | 8
    with _private_symbols():
        assert flags["value"] == 2 | 4 | 16
    assert flags["value"] == 2 | 8

    # RTLD_DEEPBIND is glibc only; its absence must not break the guard.
    monkeypatch.delattr(os, "RTLD_DEEPBIND")
    with _private_symbols():
        assert flags["value"] == 2 | 4
    assert flags["value"] == 2 | 8

    with pytest.raises(RuntimeError):
        with _private_symbols():
            raise RuntimeError
    assert flags["value"] == 2 | 8


def test_private_symbols_is_a_noop_without_dlopen_flags(monkeypatch):
    # Windows has neither sys.setdlopenflags nor os.RTLD_LOCAL.
    monkeypatch.delattr(sys, "setdlopenflags", raising=False)
    monkeypatch.delattr(os, "RTLD_LOCAL", raising=False)
    with _private_symbols():
        pass


def test_private_symbols_serializes_overlapping_imports(monkeypatch):
    flags = {"value": 2 | 8}
    monkeypatch.setattr(sys, "getdlopenflags", lambda: flags["value"], raising=False)
    monkeypatch.setattr(
        sys, "setdlopenflags", lambda v: flags.update(value=v), raising=False
    )
    monkeypatch.setattr(os, "RTLD_LOCAL", 4, raising=False)
    monkeypatch.setattr(os, "RTLD_GLOBAL", 8, raising=False)
    monkeypatch.setattr(os, "RTLD_DEEPBIND", 16, raising=False)

    inside = threading.Event()
    release = threading.Event()
    second_entered = threading.Event()

    def first():
        with _private_symbols():
            inside.set()
            assert release.wait(timeout=30)

    def second():
        with _private_symbols():
            second_entered.set()

    threads = [threading.Thread(target=first), threading.Thread(target=second)]
    threads[0].start()
    assert inside.wait(timeout=30)
    threads[1].start()
    # The second import must not observe the first one's modified flags.
    assert not second_entered.wait(timeout=0.3)
    release.set()
    for thread in threads:
        thread.join(timeout=30)
    assert second_entered.is_set()
    assert flags["value"] == 2 | 8
