#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""TorchDynamo binding to torch-mlir and the hip-ep runtime."""

import contextlib
import operator
import os
import sys
import threading
from contextlib import nullcontext

import torch
from torch._dynamo.exc import UserError
from torch.export.graph_signature import InputKind, OutputKind, TensorArgument
from torch.fx.experimental.symbolic_shapes import ConstraintViolationError
from torch.utils._pytree import tree_unflatten

from . import HipepUnsupportedError
from ._native import ImportedGraph, Executable, configured_library, keep_whole_ops


# sys.setdlopenflags is process-global: overlapping imports would otherwise
# save each other's modified flags as "previous" and leak them.
_dlopen_flags_lock = threading.Lock()


@contextlib.contextmanager
def _private_symbols():
    """Load native extensions without publishing their symbols process-wide.

    The PyPI torch-mlir wheel statically links its own LLVM. On Linux, a
    library loaded ``RTLD_GLOBAL`` puts that LLVM in the lookup scope of every
    library loaded later, so two LLVM copies (torch-mlir's and PyTorch's) can
    share one ``llvm::cl`` registry and abort in ``ParseCommandLineOptions``.
    ``RTLD_LOCAL`` stops torch-mlir publishing its symbols, but its own
    references still resolve through the global scope first, which can reach
    PyTorch's LLVM. ``RTLD_DEEPBIND`` (glibc only) makes it search its own
    libraries first. Windows DLLs already have private symbol namespaces, and
    it has neither ``sys.setdlopenflags`` nor ``os.RTLD_LOCAL``, so there this
    does nothing.
    """
    if not (hasattr(sys, "setdlopenflags") and hasattr(os, "RTLD_LOCAL")):
        yield
        return
    with _dlopen_flags_lock:
        previous = sys.getdlopenflags()
        flags = (previous & ~os.RTLD_GLOBAL) | os.RTLD_LOCAL
        flags |= getattr(os, "RTLD_DEEPBIND", 0)
        sys.setdlopenflags(flags)
        try:
            yield
        finally:
            sys.setdlopenflags(previous)


def input_signature(inputs, dynamic_axes=None):
    """Describe tensor inputs for matching. Axes in ``dynamic_axes[i]`` of input
    ``i`` are symbolic and match any size, so they appear as ``None``."""
    signature = []
    for index, tensor in enumerate(inputs):
        if (
            type(tensor) not in (torch.Tensor, torch.nn.Parameter)
            or tensor.layout != torch.strided
            or tensor.is_neg()
            or tensor.is_conj()
            or any(type(dim) is not int for dim in tensor.shape)
        ):
            raise HipepUnsupportedError("hip-ep requires static strided tensor inputs")
        axes = dynamic_axes[index] if dynamic_axes else ()
        shape = tuple(
            None if axis in axes else size for axis, size in enumerate(tensor.shape)
        )
        signature.append((tensor.device, tensor.dtype, shape))
    return tuple(signature)


def _bound(value):
    """A finite range bound as an int; None for an infinite one.

    ``is_Integer`` is a plain class flag on every sympy object, true only for a
    finite integer, so no sympy import is needed.
    """
    return int(value) if value.is_Integer else None


def is_symbolic(size):
    """Whether a size is unknown until run time (a ``SymInt`` can wrap a constant)."""
    return isinstance(size, torch.SymInt) and not size.node.expr.is_number


def symbolic_dimensions(shapes, actual_shapes, range_of):
    """Describe the symbolic sizes of tensors for ``torch.export``.

    ``shapes`` holds each tensor's sizes with ``torch.SymInt`` for a symbolic
    size, ``actual_shapes`` the concrete sizes of this call, and ``range_of``
    maps a shape symbol to its ``ValueRanges``. Returns ``(dynamic_shapes,
    axes)``: the ``dynamic_shapes`` argument of ``torch.export.export`` and, per
    tensor, the symbolic axes. Returns ``None`` if nothing is symbolic or this
    call lies outside a symbol's range, which a static compile handles.
    Raises ``HipepUnsupportedError`` for a size that is not one plain symbol.
    """
    dims, specs, axes = {}, [], []
    for shape, actual in zip(shapes, actual_shapes):
        spec, symbolic = {}, set()
        for axis, size in enumerate(shape):
            if not is_symbolic(size):
                continue
            expr = size.node.expr
            if not expr.is_Symbol:
                raise HipepUnsupportedError(
                    "hip-ep supports only plain shape symbols as tensor sizes"
                )
            bounds = range_of(expr)
            lower = max(_bound(bounds.lower) or 0, 0)
            upper = _bound(bounds.upper)
            if actual[axis] < lower or (upper is not None and actual[axis] > upper):
                return None
            if expr in dims and dims[expr][1] != actual[axis]:
                return None
            if expr not in dims:
                dim = torch.export.Dim(f"s{len(dims)}", min=lower, max=upper)
                dims[expr] = (dim, actual[axis])
            spec[axis] = dims[expr][0]
            symbolic.add(axis)
        specs.append(spec or None)
        axes.append(frozenset(symbolic))
    return (tuple(specs), tuple(axes)) if dims else None


def _autocast_state(device_type):
    enabled = torch.is_autocast_enabled(device_type)
    return enabled, torch.get_autocast_dtype(device_type) if enabled else None


def _is_view_op(target):
    return isinstance(target, torch._ops.OpOverload) and any(
        ret.alias_info is not None for ret in target._schema.returns
    )


def _storage_root(node):
    """Follow view ops back to the node that owns the storage."""
    while node.op == "call_function":
        source = node.args[0] if node.args else None
        if node.target is operator.getitem:
            # Only a view op's results (split, unbind) share their input.
            viewed = (
                isinstance(source, torch.fx.Node)
                and source.op == "call_function"
                and _is_view_op(source.target)
            )
        else:
            viewed = _is_view_op(node.target)
        if not viewed or not isinstance(source, torch.fx.Node):
            break
        node = source
    return node


def reject_aliased_outputs(program):
    """Reject outputs that alias an input or one another.

    The native graph writes every output into fresh storage, so a returned
    view or a repeated value would silently stop sharing memory with its
    source, unlike eager PyTorch.
    """
    outputs = program.graph_module.graph.output_node().args[0]
    roots = [_storage_root(node) for node in outputs]
    if any(root.op == "placeholder" for root in roots) or len(set(roots)) != len(roots):
        raise HipepUnsupportedError(
            "hip-ep cannot preserve outputs that alias an input or each other"
        )


def reject_input_as_strided(program):
    """Reject ``as_strided`` over a user input.

    ``as_strided`` addresses the input's storage, but the graph is traced and
    run on a contiguous copy, so a non-contiguous argument would give a
    different result than in eager PyTorch. The decompositions turn the op into
    an index gather over the logical tensor, so this runs before them.
    """
    user_inputs = {
        spec.arg.name
        for spec in program.graph_signature.input_specs
        if spec.kind == InputKind.USER_INPUT and isinstance(spec.arg, TensorArgument)
    }
    for node in program.graph.nodes:
        if (
            node.op == "call_function"
            and isinstance(node.target, torch._ops.OpOverload)
            and node.target._schema.name.startswith("aten::as_strided")
            and _storage_root(node).name in user_inputs
        ):
            raise HipepUnsupportedError(
                "hip-ep cannot run as_strided over an input: the graph runs on "
                "a contiguous copy of its inputs"
            )


def _route_state_in_lists_through_nodes(program):
    """Give every weight inside a list argument a node of its own.

    torch-mlir imports weights as constants, and it cannot import a list that
    holds one, such as ``torch.cat((q_bias, k_bias, v_bias))`` over three
    biases: the importer asserts that the list is not heterogeneous. An
    ``alias`` of each weight makes the list hold values. The lowering treats
    ``alias`` as the identity, so it costs nothing at run time.
    """
    graph = program.graph
    weights = {
        spec.arg.name
        for spec in program.graph_signature.input_specs
        if spec.kind != InputKind.USER_INPUT
    }

    def is_weight(value):
        return isinstance(value, torch.fx.Node) and (
            value.op == "get_attr" or value.name in weights
        )

    def aliased(node, value):
        with graph.inserting_before(node):
            alias = graph.call_function(torch.ops.aten.alias.default, (value,))
        alias.meta.update(value.meta)
        return alias

    for node in list(graph.nodes):
        if node.op != "call_function":
            continue
        for position, argument in enumerate(node.args):
            if isinstance(argument, (list, tuple)) and any(
                is_weight(element) for element in argument
            ):
                node.update_arg(
                    position,
                    type(argument)(
                        aliased(node, element) if is_weight(element) else element
                        for element in argument
                    ),
                )
    graph.lint()


def _expose_non_persistent_buffers(program):
    """Make non-persistent buffers visible to torch-mlir's state lookup.

    A buffer registered with ``persistent=False`` is not part of the program's
    ``state_dict``; export keeps it in ``constants``. torch-mlir reads every
    buffer from ``state_dict`` and asserts "Could not find state mapping for
    buffer" for these, as for the position tables a model builds in its
    constructor.
    """
    for spec in program.graph_signature.input_specs:
        if (
            spec.kind == InputKind.BUFFER
            and spec.target not in program.state_dict
            and spec.target in program.constants
        ):
            program.state_dict[spec.target] = program.constants[spec.target]


def _blob_hooks():
    """Importer hooks that keep weights out of the printed module.

    The default import prints every weight as hex text that the compiler would
    parse again, and copies it first. These hooks leave the weight as a resource
    with no data and hand its tensor to the native compiler beside the text
    (``hipep_blob_N`` in ``pytorch_backend.h``).
    """
    from torch_mlir.extras.fx_importer import (
        FxImporterHooks,
        create_mlir_tensor_type,
    )
    from torch_mlir.ir import Attribute, Operation

    class BlobHooks(FxImporterHooks):
        def __init__(self):
            self.blobs = []
            self._index = {}
            # One attribute per blob. Parsing the same key again would give the
            # second handle a uniquified key (hipep_blob_0_1).
            self._placeholders = {}
            # A temporary literal (a Boolean widened to uint8) may be freed and
            # its address reused by another tensor, which would alias their
            # keys. Holding every literal keeps each address unique.
            self._literals = []

        def resolve_literal(self, gni, literal, info):
            # Anything this declines takes the default path, which is correct,
            # only slower.
            if (
                not isinstance(literal, torch.Tensor)
                or literal.numel() < 2
                or literal.layout != torch.strided
                or literal.is_meta
                or any(type(dim) is not int for dim in literal.shape)
            ):
                return None
            try:
                tensor_type = create_mlir_tensor_type(literal)
            except TypeError:
                return None
            # Views of one storage (a square weight and its transpose) share a
            # pointer, dtype and shape but not their values, so the layout and
            # the lazy conjugate/negate bits belong to the identity.
            key = (
                literal.data_ptr(),
                literal.dtype,
                tuple(literal.shape),
                tuple(literal.stride()),
                literal.is_conj(),
                literal.is_neg(),
            )
            index = self._index.get(key)
            if index is None:
                index = self._index[key] = len(self.blobs)
                self._literals.append(literal)
                # Contiguous host memory that outlives the call, because the
                # native side reads it through a pointer. A lazy conjugate or
                # negation leaves the storage untouched, so resolve both first.
                self.blobs.append(
                    torch.resolve_neg(
                        torch.resolve_conj(literal.detach().cpu())
                    ).contiguous()
                )
            # A resource with no data is opaque to the folders that run on the
            # module, as a real weight is. A splat placeholder would be folded
            # as if it held the weight.
            placeholder = self._placeholders.get(index)
            if placeholder is None:
                placeholder = self._placeholders[index] = Attribute.parse(
                    f"dense_resource<hipep_blob_{index}> : {tensor_type}"
                )
            return Operation.create(
                "torch.vtensor.literal",
                results=[gni._cc.tensor_to_vtensor_type(literal)],
                attributes={"value": placeholder},
            ).result

    return BlobHooks()


def import_mlir(module, example_inputs, dynamic_shapes=None, *, keep_whole):
    """Export ``module`` at ``example_inputs`` and import it as Torch MLIR.

    ``keep_whole`` names the ops the native library lowers as one op, which the
    importer must not decompose (see ``_native.keep_whole_ops``). Returns an
    ``ImportedGraph`` and the output tree.

    ``module`` takes its inputs as ``*tensors``. ``dynamic_shapes`` holds one
    entry per input, as the ``torch.export.export`` argument of that name does;
    the imported graph then carries the shape symbols and their ranges instead
    of the sizes of ``example_inputs``.
    """
    try:
        with _private_symbols():
            from torch_mlir import fx
            from torch_mlir.compiler_utils import TorchMlirCompilerError
            from torch_mlir.extras.fx_decomp_util import get_decomposition_table
    except ImportError as error:
        raise HipepUnsupportedError(
            "Install torch-mlir in the PyTorch environment"
        ) from error

    # Export supplies the calling convention. torch-mlir owns graph conversion.
    # Decomposing here, not inside torch-mlir, exposes the in-place state
    # updates that functionalization turns into extra graph results.
    # Ops hip-ep lowers whole. Left undecomposed they reach its lowerings as one
    # op; decomposed, a norm turns into FP64 sums and divisions that hip-ep has
    # no kernel for.
    legal_ops = list(keep_whole)
    try:
        program = torch.export.export(
            module,
            tuple(example_inputs),
            # The wrapper's one parameter is the tuple of all inputs.
            dynamic_shapes=None if dynamic_shapes is None else (dynamic_shapes,),
            strict=False,
        )
    except (UserError, ConstraintViolationError) as error:
        if dynamic_shapes is None:
            raise
        raise HipepUnsupportedError(
            f"The graph does not hold for symbolic sizes: {error}"
        ) from error
    reject_input_as_strided(program)
    program = program.run_decompositions(get_decomposition_table(legal_ops))
    _route_state_in_lists_through_nodes(program)
    _expose_non_persistent_buffers(program)
    if any(
        spec.kind != OutputKind.USER_OUTPUT or not isinstance(spec.arg, TensorArgument)
        for spec in program.graph_signature.output_specs
    ):
        raise HipepUnsupportedError("hip-ep requires tensor outputs without mutations")
    reject_aliased_outputs(program)
    hooks = _blob_hooks()
    try:
        mlir = fx.export_and_import(
            program,
            output_type="torch",
            func_name="main",
            backend_legal_ops=legal_ops,
            decomposition_table={},
            import_symbolic_shape_expressions=dynamic_shapes is not None,
            hooks=hooks,
        )
    except (NotImplementedError, TorchMlirCompilerError, KeyError) as error:
        # A KeyError is the importer's lookup of a dtype it has no MLIR type for
        # (torch.uint16), so it is as unsupported as a NotImplementedError.
        raise HipepUnsupportedError(
            f"torch-mlir could not import the graph: {error!r}"
        ) from error
    graph = ImportedGraph(str(mlir).encode("utf-8"), tuple(hooks.blobs))
    return graph, program.call_spec.out_spec


def run_executable(executable, device, inputs, output_tree):
    """Run a compiled graph on the current stream of ``device``."""
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise HipepUnsupportedError(
                "The hip-ep backend does not support stream capture"
            )
        contiguous_inputs = tuple(tensor.contiguous() for tensor in inputs)
        stream = torch.cuda.current_stream(device).cuda_stream
        if executable.dynamic:
            # Output sizes follow from the input sizes; the call also rejects
            # sizes outside what the graph was compiled for.
            results = [
                torch.empty(shape, dtype=dtype, device=device)
                for (dtype, _, _), shape in zip(
                    executable.outputs,
                    executable.output_shapes(
                        [tuple(tensor.shape) for tensor in contiguous_inputs]
                    ),
                )
            ]
            executable.run_shaped(contiguous_inputs, results, stream)
        else:
            results = [
                torch.empty_strided(shape, strides, dtype=dtype, device=device)
                for dtype, shape, strides in executable.outputs
            ]
            executable.run(contiguous_inputs, results, stream)
    return tree_unflatten(results, output_tree)


class _GraphInputs(torch.nn.Module):
    """Call a Dynamo graph from its tensors alone.

    Dynamo passes each shape symbol of a dynamic graph as an extra integer
    input. The C ABI binds only tensors, so the wrapper reads every such size
    off the tensor dimension that carries the symbol.
    """

    def __init__(self, graph_module, layout):
        super().__init__()
        self.graph = graph_module
        # Per graph input: its tensor index, or (tensor index, axis) for a size.
        self._layout = layout

    def forward(self, *tensors):
        args = []
        for entry in self._layout:
            if isinstance(entry, int):
                args.append(tensors[entry])
            else:
                tensor, axis = entry
                args.append(tensors[tensor].shape[axis])
        return self.graph(*args)


def _bind_symbolic_inputs(graph_module, example_inputs, tensor_positions):
    """Return ``(module, dynamic_shapes, axes)`` for the graph's tensor inputs.

    A static graph is returned unchanged with no ``dynamic_shapes``.
    """
    placeholders = [n for n in graph_module.graph.nodes if n.op == "placeholder"]
    symbol_positions = tuple(
        index
        for index, value in enumerate(example_inputs)
        if isinstance(value, torch.SymInt)
    )
    if len(tensor_positions) + len(symbol_positions) != len(example_inputs):
        raise HipepUnsupportedError("hip-ep requires tensor inputs")
    shapes = []
    for index in tensor_positions:
        value = (
            placeholders[index].meta.get("example_value")
            if len(placeholders) == len(example_inputs)
            else None
        )
        shape = (
            value if isinstance(value, torch.Tensor) else example_inputs[index]
        ).shape
        shapes.append(tuple(shape))
    symbolic = [size for shape in shapes for size in shape if is_symbolic(size)]
    if not symbolic and not symbol_positions:
        return graph_module, None, None
    if not symbolic:
        raise HipepUnsupportedError("hip-ep found no tensor size for a shape symbol")

    shape_env = symbolic[0].node.shape_env
    plan = symbolic_dimensions(
        shapes,
        [tuple(example_inputs[index].shape) for index in tensor_positions],
        lambda expr: shape_env.var_to_range[expr],
    )
    if plan is None:
        raise HipepUnsupportedError("The symbolic sizes do not cover this call")
    dynamic_shapes, axes = plan

    carriers = {}
    for tensor, shape in enumerate(shapes):
        for axis, size in enumerate(shape):
            if is_symbolic(size):
                carriers.setdefault(size.node.expr, (tensor, axis))
    layout, tensor_index = [], iter(range(len(tensor_positions)))
    for index, value in enumerate(example_inputs):
        if index in symbol_positions:
            carrier = carriers.get(value.node.expr)
            if carrier is None:
                raise HipepUnsupportedError(
                    "hip-ep needs every shape symbol to be the size of an input"
                )
            layout.append(carrier)
        else:
            layout.append(next(tensor_index))
    return _GraphInputs(graph_module, layout), dynamic_shapes, axes


def compile_region(graph_module, example_inputs, *, options=None, mode=None):
    """Compile a captured inference graph with torch-mlir and hip-ep."""
    if mode not in (None, "default"):
        raise ValueError("hipep supports only the default torch.compile mode")
    if options is None:
        options = {}
    if not isinstance(options, dict) or set(options) - {"require_full_compilation"}:
        raise ValueError("hipep supports only the require_full_compilation option")
    strict = options.get("require_full_compilation", False)
    if type(strict) is not bool:
        raise ValueError("require_full_compilation must be a bool")

    try:
        if torch.version.hip is None or torch.is_grad_enabled() or not example_inputs:
            raise HipepUnsupportedError("The graph requires ROCm inference tensors")
        tensor_positions = tuple(
            index
            for index, value in enumerate(example_inputs)
            if isinstance(value, torch.Tensor)
        )
        tensors = tuple(example_inputs[index] for index in tensor_positions)
        module, dynamic_shapes, axes = _bind_symbolic_inputs(
            graph_module, example_inputs, tensor_positions
        )
        signature = input_signature(tensors, axes)
        device = signature[0][0]
        if device.type != "cuda" or any(entry[0] != device for entry in signature):
            raise HipepUnsupportedError("The graph requires one ROCm device")

        autocast_state = _autocast_state(device.type)
        library = configured_library()
        # Keep ambient autocast active during export and torch-mlir import.
        with torch.cuda.device(device):
            contiguous_inputs = tuple(tensor.contiguous() for tensor in tensors)
            # Exporting with symbolic sizes inside Dynamo's compile fails in
            # the shape guards Dynamo's own tracing context owns, so the
            # export runs outside it.
            with torch._guards.tracing(None) if dynamic_shapes else nullcontext():
                graph, output_tree = import_mlir(
                    module,
                    contiguous_inputs,
                    dynamic_shapes,
                    keep_whole=keep_whole_ops(library),
                )
            executable = Executable(
                library, device.index, graph, output_tree.num_leaves
            )
    except HipepUnsupportedError as error:
        if strict:
            raise HipepUnsupportedError(
                f"Full compilation is unavailable. {error}"
            ) from error
        return graph_module.forward

    def run(*inputs):
        # Symbolic sizes arrive as extra integer inputs; the tensors carry them.
        tensors = tuple(inputs[index] for index in tensor_positions)
        if (
            torch.is_grad_enabled()
            or _autocast_state(device.type) != autocast_state
            or input_signature(tensors, axes) != signature
        ):
            raise HipepUnsupportedError(
                "Runtime inputs do not match the compiled graph"
            )
        return run_executable(executable, device, tensors, output_tree)

    return run
