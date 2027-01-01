#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""ctypes binding for hip-ep's native MLIR compiler and runtime."""

import ctypes
import json
import os
import weakref
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import torch

from . import HipepError, HipepUnsupportedError

_ABI_VERSION = 3
_UNSUPPORTED = 1
_INVALID_ARGUMENT = 2
_ABI_DTYPES = {
    1: torch.float32,
    2: torch.float16,
    3: torch.int64,
    4: torch.int32,
    5: torch.bool,
    6: torch.bfloat16,
}
_U32 = ctypes.c_uint32
_I64 = ctypes.c_int64
_POINTER = ctypes.c_void_p
_PTR = ctypes.POINTER

# A developer override for an uninstalled build tree; the wheel bundles the
# library and its per-arch custom kernels in _libs/.
LIBRARY_ENV = "PYTORCH_HIP_LIBRARY"
_LIBRARY_NAME = "hipep_pytorch.dll" if os.name == "nt" else "libhipep_pytorch.so"
_BUNDLED_LIBRARY = Path(__file__).resolve().parent / "_libs" / _LIBRARY_NAME


class ImportedGraph(NamedTuple):
    """Torch MLIR text and the weight tensors it refers to by blob index."""

    text: bytes
    blobs: tuple = ()


class _Blob(ctypes.Structure):
    _fields_ = [("data", _POINTER), ("size", ctypes.c_size_t)]


class _TensorDesc(ctypes.Structure):
    _fields_ = [
        ("dtype", _U32),
        ("rank", _U32),
        ("sizes", _PTR(_I64)),
        ("strides", _PTR(_I64)),
    ]


@lru_cache(maxsize=1)
def _load_library(path):
    try:
        if os.name == "nt":
            with os.add_dll_directory(str(path.parent)):
                library = ctypes.CDLL(str(path))
        else:
            library = ctypes.CDLL(str(path))

        version = library.hipep_pytorch_abi_version
        version.argtypes = []
        version.restype = _U32
        actual = version()
        if actual != _ABI_VERSION:
            raise HipepError(
                f"{path} has PyTorch backend ABI {actual}, expected {_ABI_VERSION}"
            )

        library.hipep_pytorch_compile_mlir.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            _PTR(_Blob),
            ctypes.c_size_t,
            ctypes.c_int32,
            ctypes.c_char_p,
            _PTR(_POINTER),
        ]
        library.hipep_pytorch_compile_mlir.restype = ctypes.c_int32
        library.hipep_pytorch_get_output_desc.argtypes = [
            _POINTER,
            _U32,
            _PTR(_TensorDesc),
        ]
        library.hipep_pytorch_get_output_desc.restype = ctypes.c_int32
        library.hipep_pytorch_run_graph.argtypes = [
            _POINTER,
            _PTR(_POINTER),
            _U32,
            _PTR(_POINTER),
            _U32,
            _POINTER,
        ]
        library.hipep_pytorch_run_graph.restype = ctypes.c_int32
        # The dynamic-shape calls are additive within ABI 3, so a library
        # without them still loads and compiles static graphs.
        try:
            library.hipep_pytorch_is_dynamic.argtypes = [_POINTER]
            library.hipep_pytorch_is_dynamic.restype = _U32
            library.hipep_pytorch_output_shapes.argtypes = [
                _POINTER,
                _PTR(_I64),
                ctypes.c_size_t,
                _PTR(_I64),
                ctypes.c_size_t,
            ]
            library.hipep_pytorch_output_shapes.restype = ctypes.c_int32
            library.hipep_pytorch_run_graph_shaped.argtypes = [
                _POINTER,
                _PTR(_POINTER),
                _U32,
                _PTR(_I64),
                ctypes.c_size_t,
                _PTR(_POINTER),
                _U32,
                _POINTER,
            ]
            library.hipep_pytorch_run_graph_shaped.restype = ctypes.c_int32
            library.supports_dynamic_shapes = True
        except AttributeError:
            library.supports_dynamic_shapes = False
        library.hipep_pytorch_capabilities_json.argtypes = []
        library.hipep_pytorch_capabilities_json.restype = ctypes.c_char_p
        library.hipep_pytorch_release_graph.argtypes = [_POINTER]
        library.hipep_pytorch_release_graph.restype = None
        library.hipep_pytorch_last_error.argtypes = []
        library.hipep_pytorch_last_error.restype = ctypes.c_char_p
    except (OSError, AttributeError) as error:
        raise HipepError(
            f"Could not load the hip-ep PyTorch backend from {path}: {error}"
        ) from error
    return library


def _check_hip_runtime():
    # The native library imports the HIP runtime and hipBLASLt that ROCm
    # PyTorch has already loaded, so both must come from the same HIP release.
    try:
        from ._build_info import HIP_VERSION
    except ImportError:
        return
    runtime = torch.version.hip or ""
    if runtime.split(".")[:2] != HIP_VERSION.split(".")[:2]:
        raise HipepError(
            f"pytorch-hip was built for HIP {HIP_VERSION}, but PyTorch uses "
            f"HIP {runtime or 'none'}"
        )


def library_path():
    """Return the native library path: the override or the bundled copy."""
    override = os.environ.get(LIBRARY_ENV)
    path = Path(override).expanduser() if override else _BUNDLED_LIBRARY
    if not path.is_file():
        source = LIBRARY_ENV if override else "the installed package"
        # An installation fault, not an unsupported graph: it must not be
        # mistaken for a reason to run the graph in PyTorch instead.
        raise HipepError(
            f"The hip-ep PyTorch backend library is missing from {source}: {path}"
        )
    return path.resolve()


def configured_library():
    path = library_path()
    _check_hip_runtime()
    return _load_library(path)


@lru_cache(maxsize=None)
def keep_whole_ops(library):
    """The ops the library lowers whole, which the importer must not decompose."""
    try:
        keep_whole = json.loads(library.hipep_pytorch_capabilities_json())["keep_whole"]
    except (ValueError, KeyError, TypeError) as error:
        raise HipepError(
            f"The hip-ep PyTorch backend library has no keep_whole list: {error!r}"
        ) from error
    return tuple(keep_whole)


def _check_status(library, status, operation, *, compiling=False):
    if status == 0:
        return
    message = library.hipep_pytorch_last_error()
    detail = message.decode(errors="replace") if message else "no native diagnostic"
    if compiling and status == _UNSUPPORTED:
        raise HipepUnsupportedError(detail)
    raise HipepError(f"{operation}: {detail}")


class ShapeMismatchError(HipepError):
    """Input sizes violate the signature a graph was compiled for."""


class Executable:
    """Own a native executable and its output descriptors.

    A graph compiled with symbolic sizes has ``dynamic`` set and reports -1 for
    each dynamic size in ``outputs``; ``output_shapes`` gives the sizes for
    concrete inputs and ``run_shaped`` runs on them.
    """

    def __init__(self, library, device, graph, output_count):
        handle = _POINTER()
        # The native side reads the weights during this call only. The tensors
        # are contiguous CPU tensors that ``graph`` keeps alive.
        blobs = (_Blob * len(graph.blobs))(
            *(_Blob(t.data_ptr(), t.numel() * t.element_size()) for t in graph.blobs)
        )
        status = library.hipep_pytorch_compile_mlir(
            graph.text,
            len(graph.text),
            blobs,
            len(graph.blobs),
            device,
            None,
            ctypes.byref(handle),
        )
        _check_status(library, status, "hip-ep compilation failed", compiling=True)
        if not handle:
            raise HipepError(
                "hip-ep returned no executable for a successful compilation"
            )

        release = weakref.finalize(self, library.hipep_pytorch_release_graph, handle)
        try:
            outputs = []
            for index in range(output_count):
                desc = _TensorDesc()
                status = library.hipep_pytorch_get_output_desc(
                    handle, index, ctypes.byref(desc)
                )
                _check_status(
                    library, status, "Could not read the hip-ep output descriptor"
                )
                dtype = _ABI_DTYPES.get(desc.dtype)
                if dtype is None:
                    raise HipepError(f"hip-ep returned unknown dtype {desc.dtype}")
                outputs.append(
                    (
                        dtype,
                        tuple(desc.sizes[: desc.rank]),
                        tuple(desc.strides[: desc.rank]),
                    )
                )
        except Exception:
            release()
            raise

        self._library = library
        self._handle = handle
        self.outputs = outputs
        self.dynamic = bool(
            getattr(library, "supports_dynamic_shapes", False)
            and library.hipep_pytorch_is_dynamic(handle)
        )

    def run(self, inputs, outputs, stream):
        input_ptrs = (_POINTER * len(inputs))(*(tensor.data_ptr() for tensor in inputs))
        output_ptrs = (_POINTER * len(outputs))(
            *(tensor.data_ptr() for tensor in outputs)
        )
        status = self._library.hipep_pytorch_run_graph(
            self._handle, input_ptrs, len(inputs), output_ptrs, len(outputs), stream
        )
        _check_status(self._library, status, "hip-ep execution failed")

    def output_shapes(self, input_shapes):
        """Return the output sizes for ``input_shapes``.

        Raises ``ShapeMismatchError`` if the sizes violate the compiled
        signature: a static size, a symbol's range, or a constraint between
        inputs.
        """
        if not getattr(self._library, "supports_dynamic_shapes", False):
            raise HipepError("This hip-ep library cannot query output shapes")
        flat = [size for shape in input_shapes for size in shape]
        total = sum(len(shape) for _, shape, _ in self.outputs)
        in_sizes = (_I64 * len(flat))(*flat)
        out_sizes = (_I64 * total)()
        status = self._library.hipep_pytorch_output_shapes(
            self._handle, in_sizes, len(flat), out_sizes, total
        )
        if status == _INVALID_ARGUMENT:
            raise ShapeMismatchError(self._detail())
        _check_status(self._library, status, "hip-ep could not infer output shapes")
        shapes, offset = [], 0
        for _, shape, _ in self.outputs:
            shapes.append(tuple(out_sizes[offset : offset + len(shape)]))
            offset += len(shape)
        return shapes

    def run_shaped(self, inputs, outputs, stream):
        """Run on ``inputs`` and ``outputs`` with concrete sizes."""
        flat = [size for tensor in inputs for size in tensor.shape]
        in_sizes = (_I64 * len(flat))(*flat)
        input_ptrs = (_POINTER * len(inputs))(*(tensor.data_ptr() for tensor in inputs))
        output_ptrs = (_POINTER * len(outputs))(
            *(tensor.data_ptr() for tensor in outputs)
        )
        status = self._library.hipep_pytorch_run_graph_shaped(
            self._handle,
            input_ptrs,
            len(inputs),
            in_sizes,
            len(flat),
            output_ptrs,
            len(outputs),
            stream,
        )
        if status == _INVALID_ARGUMENT:
            raise ShapeMismatchError(self._detail())
        _check_status(self._library, status, "hip-ep execution failed")

    def _detail(self):
        message = self._library.hipep_pytorch_last_error()
        return message.decode(errors="replace") if message else "no native diagnostic"
