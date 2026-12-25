#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Compile a ``torch.export`` program with torch-mlir and hip-ep."""

import threading
from collections import OrderedDict

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten

from . import HipepUnsupportedError
from ._backend import import_mlir, input_signature, run_executable
from ._native import Executable, configured_library


class _TensorInputs(torch.nn.Module):
    """Call a program with its non-tensor inputs fixed.

    The C ABI binds only tensors, while an exported program may take Python
    scalars that torch-mlir would keep as graph arguments. Re-exporting this
    wrapper at concrete inputs also specializes any dynamic dimension.
    """

    def __init__(self, module, leaves, tensor_slots, in_spec):
        super().__init__()
        self.program = module
        self._leaves = leaves
        self._tensor_slots = tensor_slots
        self._in_spec = in_spec

    def forward(self, *tensors):
        leaves = list(self._leaves)
        for slot, tensor in zip(self._tensor_slots, tensors):
            leaves[slot] = tensor
        args, kwargs = tree_unflatten(leaves, self._in_spec)
        return self.program(*args, **kwargs)


def _trace_device(program):
    devices = {
        value.device
        for value in (*program.state_dict.values(), *program.constants.values())
        if isinstance(value, torch.Tensor)
    }
    if len(devices) > 1:
        raise HipepUnsupportedError(
            "The exported program holds state on more than one device"
        )
    return devices.pop() if devices else torch.device("cpu")


def _constant_key(leaf):
    """A cache key element that tells apart non-tensor values the graph does.

    ``1``, ``1.0`` and ``True`` compare equal yet trace to different graphs, so
    the type is part of the key. A float is keyed by its hex form: ``nan`` then
    matches itself instead of missing the cache on every call, and ``0.0``
    stays distinct from ``-0.0``.
    """
    if type(leaf) is float:
        return float, leaf.hex()
    return type(leaf), leaf


def _state_tensors(program):
    return tuple(
        value
        for value in (*program.state_dict.values(), *program.constants.values())
        if isinstance(value, torch.Tensor)
    )


def _versions(tensors):
    # An inference tensor has no version counter; it cannot be updated in place.
    return tuple(
        None if tensor.is_inference() else tensor._version for tensor in tensors
    )


class CompiledProgram:
    """An exported program that runs in hip-ep.

    Calls take the program's own arguments as tensors on ``device``. Each new
    combination of input shapes, dtypes, tree structure and non-tensor values
    compiles once.

    Each compilation freezes the program's weights into its graph, so the
    program's state must not change after construction. An in-place update of
    a weight is detected by its version counter and refused, instead of
    leaving different signatures with different weights.

    Compilations are kept for the life of the object unless ``max_cache_size``
    bounds them: the least recently used one is then dropped, which releases its
    native executable once no call is still running it. A program called with
    many distinct shapes (variable-length sequences) should set it.

    A compiled program may be called from several threads. Calls with a
    signature that is not compiled yet wait for one shared compilation.
    """

    def __init__(self, program, device, max_cache_size=None):
        if max_cache_size is not None and (
            type(max_cache_size) is not int or max_cache_size < 1
        ):
            raise ValueError("max_cache_size must be a positive int or None")
        self.program = program
        self.device = device
        self._trace_device = _trace_device(program)
        self._state = _state_tensors(program)
        self._state_versions = _versions(self._state)
        self._library = configured_library()
        self._max_cache_size = max_cache_size
        self._compiled = OrderedDict()
        # Guards _compiled and _building. A compilation runs outside it, under
        # the lock of its own key, so other signatures stay usable meanwhile.
        self._lock = threading.Lock()
        self._building = {}

    def _compile(self, leaves, spec, tensor_slots):
        tensors = [leaves[slot] for slot in tensor_slots]
        fixed = [
            None if slot in tensor_slots else leaf for slot, leaf in enumerate(leaves)
        ]
        wrapper = _TensorInputs(self.program.module(), fixed, tensor_slots, spec)
        # torch-mlir imports the weights as constants, so tracing on the
        # program's own device keeps them off the GPU until hip-ep loads them.
        trace_inputs = tuple(
            tensor.to(self._trace_device).contiguous() for tensor in tensors
        )
        with torch.no_grad():
            assembly, output_tree = import_mlir(wrapper, trace_inputs)
        executable = Executable(
            self._library, self.device.index, assembly, output_tree.num_leaves
        )
        return executable, output_tree

    def prepare(self, *args, **kwargs):
        """Compile for these arguments without running the graph."""
        self._entry(args, kwargs)

    def __call__(self, *args, **kwargs):
        (executable, output_tree), tensors = self._entry(args, kwargs)
        return run_executable(executable, self.device, tensors, output_tree)

    def _entry(self, args, kwargs):
        leaves, spec = tree_flatten((args, kwargs))
        tensor_slots = tuple(
            slot for slot, leaf in enumerate(leaves) if isinstance(leaf, torch.Tensor)
        )
        tensors = [leaves[slot] for slot in tensor_slots]
        if not tensors:
            raise HipepUnsupportedError("hip-ep requires at least one tensor input")
        signature = input_signature(tensors)
        if any(device != self.device for device, _, _ in signature):
            raise HipepUnsupportedError(f"hip-ep requires inputs on {self.device}")
        if _versions(self._state) != self._state_versions:
            raise HipepUnsupportedError(
                "The exported program's state changed after compile_exported; "
                "compile it again"
            )
        # The exported graph already fixes its dtypes. Retracing it under
        # autocast would change them with the ambient state, which the cache
        # key does not hold.
        if torch.is_autocast_enabled(self.device.type):
            raise HipepUnsupportedError(
                "compile_exported does not support autocast; "
                "export the program with the dtypes it should run in"
            )
        constants = tuple(
            _constant_key(leaf)
            for slot, leaf in enumerate(leaves)
            if slot not in tensor_slots
        )
        key = (spec, tensor_slots, constants, signature)
        try:
            hash(key)
        except TypeError as error:
            raise HipepUnsupportedError(
                "hip-ep requires hashable non-tensor inputs"
            ) from error
        entry = self._cached(key, lambda: self._compile(leaves, spec, tensor_slots))
        return entry, tensors

    def _cached(self, key, build):
        """The entry for ``key``; concurrent callers build it only once."""
        while True:
            with self._lock:
                entry = self._compiled.get(key)
                if entry is not None:
                    self._compiled.move_to_end(key)
                    return entry
                building = self._building.setdefault(key, threading.Lock())
            with building:
                with self._lock:
                    entry = self._compiled.get(key)
                    if entry is not None:
                        return entry
                    if self._building.get(key) is not building:
                        # The builder we waited on finished without caching
                        # (it failed or was evicted) and dropped this lock;
                        # building under it would race a newer lock.
                        continue
                try:
                    entry = build()
                    with self._lock:
                        self._compiled[key] = entry
                        while (
                            self._max_cache_size is not None
                            and len(self._compiled) > self._max_cache_size
                        ):
                            self._compiled.popitem(last=False)
                finally:
                    with self._lock:
                        if self._building.get(key) is building:
                            del self._building[key]
                return entry


def compile_exported(program, *, device=None, max_cache_size=None):
    """Compile a ``torch.export.ExportedProgram`` for a ROCm device.

    The program may come from ``torch.export.export`` or ``torch.export.load``
    and may live on any device; its example inputs need not be on ``device``.
    The returned callable takes the program's arguments with every tensor on
    ``device`` (by default the current ROCm device) and returns its outputs in
    the program's output structure. The graph must lower completely: hip-ep
    raises ``HipepUnsupportedError`` instead of falling back to PyTorch.
    Compilation happens on the first call for each input signature.
    ``max_cache_size`` bounds how many signatures stay compiled (least recently
    used first); by default none is dropped.
    """
    if not isinstance(program, torch.export.ExportedProgram):
        raise TypeError("compile_exported expects a torch.export.ExportedProgram")
    if torch.version.hip is None or not torch.cuda.is_available():
        raise HipepUnsupportedError("hip-ep requires ROCm PyTorch and an AMD GPU")
    device = torch.device("cuda" if device is None else device)
    if device.type != "cuda":
        raise HipepUnsupportedError("hip-ep runs only on a ROCm device")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return CompiledProgram(program, device, max_cache_size)
