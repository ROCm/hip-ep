#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Compile the subgraphs vLLM hands its compiler, without importing vLLM.

vLLM splits the model graph at attention and compiles each piece once per
token-count range. It passes ``FakeTensor`` arguments whose sizes may be
``SymInt``, plus the ``SymInt`` itself as an extra argument, where the
``torch.compile`` backend contract of ``compile_region`` expects real tensors.
This module translates between the two and adds the single-token case: Dynamo
bounds a dynamic size below by 2, vLLM's ranges start at 1, and one token per
step is every decode.
"""

import hashlib
import logging
import operator
import os
import re
from dataclasses import dataclass

import torch
from torch._subclasses.fake_tensor import unset_fake_temporarily

from .. import HipepError, HipepUnsupportedError, _backend

logger = logging.getLogger(__name__)

FALLBACK_ENV = "PYTORCH_HIP_VLLM_FALLBACK"
_STRICT = {"require_full_compilation": True}
# Any size inside the symbol's range traces the same graph; a small one keeps
# the stand-in tensors cheap and clear of the 0/1 sizes Dynamo specializes.
_SAMPLE_SIZE = 8


@dataclass
class RegionStats:
    """What the compiler did.

    ``native_compiles`` are hip-ep compilations, ``reused`` are executables
    or whole subgraphs taken from the cache because an identical one had been
    compiled, and
    ``fallbacks`` are subgraphs run in eager PyTorch. A range normally needs one
    executable; one that starts below a dynamic size's lower bound needs one
    more per size below it.
    """

    native_compiles: int = 0
    reused: int = 0
    fallbacks: int = 0

    def reset(self):
        self.native_compiles = self.reused = self.fallbacks = 0

    def snapshot(self):
        return {
            "native_compiles": self.native_compiles,
            "reused": self.reused,
            "fallbacks": self.fallbacks,
        }


STATS = RegionStats()


_SYMBOL_NAME = re.compile(rb'(torch\.symbolic_int ")([^"]*)(")')


def _canonical(assembly):
    """``assembly`` with its shape symbols renamed in order of appearance.

    Export numbers the symbols of a graph by how many it has created so far,
    so two identical layers can differ in nothing but those names. Nothing else
    is touched: constants, shapes and ranges stay, and the names appear only
    here.
    """
    names = {}

    def rename(match):
        name = names.setdefault(match.group(2), b"s%d" % len(names))
        return match.group(1) + name + match.group(3)

    return _SYMBOL_NAME.sub(rename, assembly)


class ExecutableCache:
    """Shares native executables between identical imported modules.

    vLLM's graphs take the weights as inputs, so the layers of a model import
    to the same module and need one native compilation. The key is the whole
    module, after ``_canonical``, with the device and the output count: a module
    that differs in any constant, shape or range, such as a lifted tensor with
    other contents, is compiled again. A subgraph equal to an earlier one by
    ``_graph_key`` skips the export and import as well.
    """

    def __init__(self):
        self._executables = {}
        # Compiled callables by ``_graph_key``, which skip the export too.
        self.regions = {}

    def __call__(self, key, build):
        assembly, device, output_leaves = key
        digest = hashlib.sha256(_canonical(assembly)).digest()
        key = (digest, device, output_leaves)
        executable = self._executables.get(key)
        if executable is None:
            executable = self._executables[key] = build()
            STATS.native_compiles += 1
        else:
            STATS.reused += 1
        return executable


def fallback_enabled():
    return os.environ.get(FALLBACK_ENV) == "1"


def _executable(build, description, graph):
    """Run ``build``; on an unsupported graph raise, or fall back if allowed."""
    try:
        compiled = build()
    except HipepUnsupportedError as error:
        if not fallback_enabled():
            raise HipepUnsupportedError(
                f"hip-ep cannot compile {description}: {error}. Set "
                f"{FALLBACK_ENV}=1 to run such subgraphs in eager PyTorch."
            ) from error
        logger.warning(
            "hip-ep cannot compile %s; running it in eager PyTorch (%s=1): %s",
            description,
            FALLBACK_ENV,
            error,
        )
        STATS.fallbacks += 1
        return graph
    return compiled


@dataclass(frozen=True)
class _Inputs:
    """The positions and the one shape symbol of a subgraph's arguments."""

    tensors: tuple
    # Run-time token count: (tensor position, axis); None without a symbol.
    carrier: tuple | None
    lower: int
    upper: int | None
    symbolic_args: tuple


def _inspect(example_inputs):
    tensors, symbolic_args, symbols = [], [], {}
    carrier = None
    for position, value in enumerate(example_inputs):
        if isinstance(value, torch.Tensor):
            tensors.append(position)
            for axis, size in enumerate(value.shape):
                if _backend.is_symbolic(size):
                    symbols.setdefault(_plain_symbol(size), size)
                    carrier = carrier or (position, axis)
        elif isinstance(value, torch.SymInt):
            if _backend.is_symbolic(value):
                symbols.setdefault(_plain_symbol(value), value)
                symbolic_args.append(position)
        elif type(value) is not int:
            raise HipepUnsupportedError(
                f"hip-ep cannot take a {type(value).__name__} graph input"
            )
    if len(symbols) > 1:
        raise HipepUnsupportedError(
            f"hip-ep supports one dynamic size per subgraph, found {len(symbols)}"
        )
    if symbols and carrier is None:
        raise HipepUnsupportedError(
            "hip-ep needs the dynamic size to be the size of an input tensor"
        )
    lower, upper = 0, None
    for expr, size in symbols.items():
        bounds = size.node.shape_env.var_to_range[expr]
        lower = max(_backend._bound(bounds.lower) or 0, 0)
        upper = _backend._bound(bounds.upper)
    return _Inputs(tuple(tensors), carrier, lower, upper, tuple(symbolic_args))


def _plain_symbol(size):
    expr = size.node.expr
    if not expr.is_Symbol:
        raise HipepUnsupportedError(
            "hip-ep supports only plain shape symbols as tensor sizes"
        )
    return expr


def _stand_in(tensor, size_of):
    """A real tensor shaped like ``tensor``, whose sizes ``size_of`` resolves.

    The compilation reads shapes and dtypes only, and vLLM's tensors are fakes
    with no storage, so empty ones do.
    """
    shape = tuple(size_of(size) for size in tensor.shape)
    with unset_fake_temporarily():
        return torch.empty(shape, dtype=tensor.dtype, device=tensor.device)


def _compile_dynamic(graph, example_inputs, inputs, executables):
    sample = max(inputs.lower, _SAMPLE_SIZE)
    if inputs.upper is not None:
        sample = min(sample, inputs.upper)

    def size_of(size):
        return sample if _backend.is_symbolic(size) else int(size)

    # Real stand-ins for the tensors and the symbols themselves for the sizes:
    # the call a Dynamo backend receives, which compile_region already handles.
    args = [
        _stand_in(value, size_of) if position in inputs.tensors else value
        for position, value in enumerate(example_inputs)
    ]
    return _backend.compile_region(
        graph, args, options=_STRICT, executables=executables
    )


def _tensors_only(graph, constants):
    """Wrap ``graph`` in a graph module that takes only tensors.

    ``constants`` has one entry per graph input: None for a tensor, else the
    integer to pass. The wrapper carries no shape metadata, so compile_region
    sees static tensors; the subgraph's own placeholders hold the symbolic
    shapes that would make it compile dynamically.
    """
    root = torch.nn.Module()
    root.inner = graph
    wrapper = torch.fx.Graph()
    arguments = tuple(
        wrapper.placeholder(f"t{position}") if constant is None else constant
        for position, constant in enumerate(constants)
    )
    wrapper.output(wrapper.call_module("inner", arguments))
    return torch.fx.GraphModule(root, wrapper)


def _compile_sized(graph, example_inputs, inputs, size, executables):
    """Compile the subgraph for one token count."""

    def size_of(dim):
        return size if _backend.is_symbolic(dim) else int(dim)

    constants = tuple(
        None
        if position in inputs.tensors
        else size
        if position in inputs.symbolic_args
        else int(value)
        for position, value in enumerate(example_inputs)
    )
    wrapper = _tensors_only(graph, constants)
    stand_ins = [
        _stand_in(example_inputs[position], size_of) for position in inputs.tensors
    ]
    compiled = _backend.compile_region(
        wrapper, stand_ins, options=_STRICT, executables=executables
    )
    return lambda *args: compiled(*(args[position] for position in inputs.tensors))


def _read_weights_directly(graph):
    """Replace ``weight.data`` with ``weight``, the same tensor in inference.

    ``torch.export`` does not trace the ``.data`` getter: its result would turn
    into a constant without contents instead of the weight input.
    """
    for node in list(graph.graph.nodes):
        if node.target is torch._C._autograd._get_data_attr:
            node.replace_all_uses_with(node.args[0])
            graph.graph.erase_node(node)
    graph.recompile()


def _unify_token_counts(graph, example_inputs):
    """Give every dynamic size of a subgraph the first one's shape symbol.

    vLLM marks the token dimension of ``input_ids`` and ``positions`` dynamic
    separately, so the first subgraph has two symbols for one token count.
    Returns the example inputs with one symbol, and the ``(position, axis)`` of
    every size that was merged; the caller checks that they agree at run time.
    """
    sizes = [
        (position, axis, size)
        for position, value in enumerate(example_inputs)
        if isinstance(value, torch.Tensor)
        for axis, size in enumerate(value.shape)
        if _backend.is_symbolic(size)
    ]
    if len({_plain_symbol(size) for *_, size in sizes}) < 2:
        return example_inputs, ()
    token_count = sizes[0][2]
    placeholders = [node for node in graph.graph.nodes if node.op == "placeholder"]
    unified = []
    for node, value in zip(placeholders, example_inputs, strict=True):
        if isinstance(value, torch.SymInt) and _backend.is_symbolic(value):
            value = token_count
        elif isinstance(value, torch.Tensor) and any(
            _backend.is_symbolic(size) for size in value.shape
        ):
            shape = [
                token_count if _backend.is_symbolic(size) else size
                for size in value.shape
            ]
            with value.fake_mode:
                value = torch.empty(shape, dtype=value.dtype, device=value.device)
        else:
            unified.append(value)
            continue
        # compile_region reads the symbols from here.
        node.meta["example_value"] = value
        unified.append(value)
    # With one token count, ``positions[:tokens]`` is all of ``positions``.
    counts = {
        node
        for node, value in zip(placeholders, unified, strict=True)
        if isinstance(value, torch.SymInt)
    }
    merged = {placeholders[position] for position, axis, _ in sizes if axis == 0}
    for node in list(graph.graph.nodes):
        if (
            node.target is operator.getitem
            and node.args[0] in merged
            and isinstance(node.args[1], slice)
            and node.args[1].start in (None, 0)
            and node.args[1].stop in counts
            and node.args[1].step in (None, 1)
        ):
            node.replace_all_uses_with(node.args[0])
            graph.graph.erase_node(node)
    graph.recompile()
    return unified, tuple((position, axis) for position, axis, _ in sizes)


def _check_token_counts(compiled, merged):
    """``compiled``, refusing a call whose ``merged`` sizes are not all equal."""

    def run(*args):
        counts = {args[position].shape[axis] for position, axis in merged}
        if len(counts) != 1:
            raise HipepError(
                f"The subgraph takes one token count, but got {sorted(counts)}"
            )
        return compiled(*args)

    return run


def _plain(value):
    """A weight without vLLM's ``Parameter`` subclass; the same storage."""
    if isinstance(value, torch.nn.Parameter) and type(value) is not torch.nn.Parameter:
        return value.as_subclass(torch.Tensor)
    return value


def _graph_key(graph, example_inputs, compile_range):
    """A key equal only for subgraphs that compute the same function.

    It covers every node's operation and arguments with nodes numbered in
    order, so only names are ignored, and every input's dtype, device and
    shape with symbols numbered the same way. Returns None for a graph that
    holds tensors or modules of its own, whose contents the key cannot cover.
    """
    numbers, symbols, nodes = {}, {}, []

    def size_key(size):
        if not _backend.is_symbolic(size):
            return int(size)
        expr = _plain_symbol(size)
        bounds = size.node.shape_env.var_to_range[expr]
        number = symbols.setdefault(expr, len(symbols))
        return ("symbol", number, str(bounds.lower), str(bounds.upper))

    for node in graph.graph.nodes:
        if node.op in ("get_attr", "call_module"):
            return None
        arguments = torch.fx.map_arg(
            (node.args, node.kwargs), lambda arg: f"<node {numbers[arg]}>"
        )
        target = "" if node.op == "placeholder" else node.target
        # A function's name does not identify it; the object does.
        nodes.append((node.op, target, repr(arguments)))
        numbers[node] = len(numbers)
    inputs = tuple(
        (value.dtype, value.device, tuple(size_key(size) for size in value.shape))
        if isinstance(value, torch.Tensor)
        else size_key(value)
        for value in example_inputs
    )
    return tuple(nodes), inputs, compile_range.start, compile_range.end


def compile_subgraph(graph, example_inputs, compile_range, executables=None):
    """Compile one vLLM subgraph for ``compile_range`` token counts.

    Returns a callable taking the subgraph's arguments, sizes included. Raises
    ``HipepUnsupportedError`` for a graph hip-ep cannot compile unless
    ``PYTORCH_HIP_VLLM_FALLBACK=1``, which substitutes the eager graph.
    """
    if executables is None:
        executables = ExecutableCache()
    _read_weights_directly(graph)
    example_inputs, merged = _unify_token_counts(graph, example_inputs)
    key = _graph_key(graph, example_inputs, compile_range)
    if key is not None and key in executables.regions:
        STATS.reused += 1
        return executables.regions[key]
    fallbacks = STATS.fallbacks
    # vLLM compiles inside its own fake tensor mode and Dynamo trace. Export
    # would create constants without contents in the first, and take guards on
    # the outer graph's inputs from the second.
    with unset_fake_temporarily(), torch._guards.tracing(None):
        compiled = _compile_range(graph, example_inputs, compile_range, executables)
    if compiled is graph:
        return graph
    if merged:
        compiled = _check_token_counts(compiled, merged)

    def run(*args):
        return compiled(*map(_plain, args))

    # A fallback is not shared, so that each one is reported.
    if key is not None and STATS.fallbacks == fallbacks:
        executables.regions[key] = run
    return run


def _compile_range(graph, example_inputs, compile_range, executables):
    inputs = _inspect(example_inputs)
    # A single size, or a graph with nothing symbolic: the size is known.
    if compile_range.is_single_size() or inputs.carrier is None:
        size = compile_range.start
        return _executable(
            lambda: _compile_sized(graph, example_inputs, inputs, size, executables),
            f"the subgraph at {size} tokens",
            graph,
        )

    dynamic = _executable(
        lambda: _compile_dynamic(graph, example_inputs, inputs, executables),
        f"the subgraph for {compile_range} tokens",
        graph,
    )
    below = range(compile_range.start, min(inputs.lower, compile_range.end + 1))
    sized = {
        size: _executable(
            lambda size=size: _compile_sized(
                graph, example_inputs, inputs, size, executables
            ),
            f"the subgraph at {size} tokens",
            graph,
        )
        for size in below
    }
    position, axis = inputs.carrier

    def run(*args):
        size = args[position].shape[axis]
        if size >= inputs.lower:
            return dynamic(*args)
        if size not in sized:
            raise HipepError(
                f"The subgraph was compiled for {compile_range} tokens, not {size}"
            )
        return sized[size](*args)

    return run if sized else dynamic
