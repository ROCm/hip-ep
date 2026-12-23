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

import torch
from torch.export.graph_signature import InputKind, OutputKind, TensorArgument
from torch.utils._pytree import tree_unflatten

from . import HipepUnsupportedError
from ._native import Executable, configured_library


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


def input_signature(inputs):
    signature = []
    for tensor in inputs:
        if (
            type(tensor) not in (torch.Tensor, torch.nn.Parameter)
            or tensor.layout != torch.strided
            or tensor.is_neg()
            or tensor.is_conj()
            or any(type(dim) is not int for dim in tensor.shape)
        ):
            raise HipepUnsupportedError("hip-ep requires static strided tensor inputs")
        signature.append((tensor.device, tensor.dtype, tuple(tensor.shape)))
    return tuple(signature)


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


def import_mlir(module, example_inputs):
    """Export ``module`` at ``example_inputs`` and import it as Torch MLIR."""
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
    legal_ops = [
        "aten.scaled_dot_product_attention",
        "aten.native_layer_norm",
        "aten.native_group_norm",
    ]
    program = torch.export.export(
        module, tuple(example_inputs), strict=False
    ).run_decompositions(get_decomposition_table(legal_ops))
    _route_state_in_lists_through_nodes(program)
    _expose_non_persistent_buffers(program)
    if any(
        spec.kind != OutputKind.USER_OUTPUT or not isinstance(spec.arg, TensorArgument)
        for spec in program.graph_signature.output_specs
    ):
        raise HipepUnsupportedError("hip-ep requires tensor outputs without mutations")
    reject_aliased_outputs(program)
    try:
        mlir = fx.export_and_import(
            program,
            output_type="torch",
            func_name="main",
            backend_legal_ops=legal_ops,
            decomposition_table={},
        )
    except (NotImplementedError, TorchMlirCompilerError) as error:
        raise HipepUnsupportedError(
            f"torch-mlir could not import the graph: {error}"
        ) from error
    return str(mlir).encode("utf-8"), program.call_spec.out_spec


def run_executable(executable, device, inputs, output_tree):
    """Run a compiled graph on the current stream of ``device``."""
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise HipepUnsupportedError(
                "The hip-ep backend does not support stream capture"
            )
        results = [
            torch.empty_strided(shape, strides, dtype=dtype, device=device)
            for dtype, shape, strides in executable.outputs
        ]
        contiguous_inputs = tuple(tensor.contiguous() for tensor in inputs)
        executable.run(
            contiguous_inputs,
            results,
            torch.cuda.current_stream(device).cuda_stream,
        )
    return tree_unflatten(results, output_tree)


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
        signature = input_signature(example_inputs)
        device = signature[0][0]
        if device.type != "cuda" or any(entry[0] != device for entry in signature):
            raise HipepUnsupportedError("The graph requires one ROCm device")

        autocast_state = _autocast_state(device.type)
        library = configured_library()
        # Keep ambient autocast active during export and torch-mlir import.
        with torch.cuda.device(device):
            contiguous_inputs = tuple(tensor.contiguous() for tensor in example_inputs)
            assembly, output_tree = import_mlir(graph_module, contiguous_inputs)
            executable = Executable(
                library, device.index, assembly, output_tree.num_leaves
            )
    except HipepUnsupportedError as error:
        if strict:
            raise HipepUnsupportedError(
                f"Full compilation is unavailable. {error}"
            ) from error
        return graph_module.forward

    def run(*inputs):
        if (
            torch.is_grad_enabled()
            or _autocast_state(device.type) != autocast_state
            or input_signature(inputs) != signature
        ):
            raise HipepUnsupportedError(
                "Runtime inputs do not match the compiled graph"
            )
        return run_executable(executable, device, inputs, output_tree)

    return run
