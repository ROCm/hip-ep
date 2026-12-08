#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Runs per-model artifacts from hip_mlir.compiler.

Artifacts are loaded with the loader the Execution Provider uses: bitcode is
JIT-compiled in this process and a native artifact is loaded as a library.
Numpy inputs are copied to the GPU and outputs are copied back into new numpy
arrays. Model.run can instead take device arrays and write the outputs into
device arrays that the caller allocates.

On Windows the extension links the HIP runtime (amdhip64_*.dll), which has to
be on PATH, as it is for hip-test. Python does not search PATH for the
dependencies of an extension module, so this module adds the directory that
holds the HIP runtime with os.add_dll_directory before loading it.
"""

from __future__ import annotations

import functools
import glob
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .compiler import Artifact

__all__ = ["Model", "TensorInfo", "run"]

_dll_directory = None


def _add_hip_runtime_dll_directory():
    """Makes the HIP runtime DLL importable and returns the directory handle.

    The handle has to stay referenced: closing it removes the directory from
    the search path.
    """
    candidates = os.environ.get("PATH", "").split(os.pathsep)
    if os.environ.get("THEROCK_DIST"):
        candidates.insert(0, os.path.join(os.environ["THEROCK_DIST"], "bin"))
    for directory in candidates:
        if directory and glob.glob(os.path.join(directory, "amdhip64*.dll")):
            return os.add_dll_directory(directory)
    return None


@functools.cache
def _hip_runtime_extension():
    # Held for the process lifetime, see _add_hip_runtime_dll_directory.
    global _dll_directory
    if os.name == "nt":
        _dll_directory = _add_hip_runtime_dll_directory()
    try:
        from ._mlir_libs import _hipRuntime
    except ImportError as error:
        raise ImportError(
            "hip_mlir.runtime could not load its extension. On Windows, put the "
            "directory with the HIP runtime (amdhip64_*.dll) on PATH."
        ) from error
    return _hipRuntime


@dataclass(frozen=True)
class TensorInfo:
    """A graph input or output as recorded in the artifact's metadata.

    Dynamic extents are None.
    """

    shape: tuple[int | None, ...]
    element_size: int


def _tensor_infos(entries) -> tuple[TensorInfo, ...]:
    # FlatBuffers packs an empty vector as absent: a 0-d tensor has no "shape".
    return tuple(
        TensorInfo(
            tuple(None if extent < 0 else extent for extent in entry.get("shape", ())),
            entry["element_size"],
        )
        for entry in entries
    )


class Model:
    """A loaded artifact, initialized once and run any number of times.

    output_dtypes overrides the dtypes that an Artifact carries. A model
    loaded from a path needs output_dtypes to run, because the artifact's
    metadata records only element sizes.
    """

    def __init__(
        self,
        artifact: Artifact | str | os.PathLike,
        output_dtypes: Sequence[np.dtype] | None = None,
    ):
        if isinstance(artifact, Artifact):
            path = artifact.path
            dtypes = artifact.output_dtypes
        else:
            path = os.fspath(artifact)
            dtypes = None
        if output_dtypes is not None:
            dtypes = tuple(np.dtype(dtype) for dtype in output_dtypes)
        self._model = _hip_runtime_extension().Model(os.path.abspath(path))
        metadata = json.loads(self._model.metadata_json)
        self.inputs = _tensor_infos(metadata.get("inputs", []))
        self.outputs = _tensor_infos(metadata.get("outputs", []))
        if dtypes is not None and len(dtypes) != len(self.outputs):
            raise ValueError(
                f"got {len(dtypes)} output dtypes for {len(self.outputs)} outputs"
            )
        self.output_dtypes = dtypes

    def run(self, *inputs, allocator=None) -> list:
        """Runs the graph on one array per graph input, in signature order.

        Inputs are numpy arrays, which the runtime copies to the GPU, or
        C-contiguous device arrays (anything with __dlpack__, such as a torch
        tensor on the GPU), which are used in place; the caller must have
        synchronized the stream that produced them.

        Outputs are numpy arrays copied back to the host. With allocator, a
        callable(shape, dtype) that returns a device array of at least that
        many bytes, each output is written into the array it returns and that
        array is returned instead, so no host copy happens.
        """
        if self.output_dtypes is None:
            raise ValueError(
                "the output dtypes are unknown; pass output_dtypes, or load the "
                "Artifact returned by hip_mlir.compiler.compile"
            )
        if len(inputs) != len(self.inputs):
            raise ValueError(f"expected {len(self.inputs)} inputs, got {len(inputs)}")
        arrays = [
            # Not np.ascontiguousarray, which makes a 0-d array 1-d.
            np.asarray(array, order="C") if isinstance(array, np.ndarray) else array
            for array in inputs
        ]
        for index, (array, info) in enumerate(zip(arrays, self.inputs)):
            if array.dtype.itemsize != info.element_size:
                raise TypeError(
                    f"input {index} has {array.dtype.itemsize}-byte elements, "
                    f"the graph expects {info.element_size}-byte elements"
                )
            if len(array.shape) != len(info.shape) or any(
                expected is not None and expected != actual
                for expected, actual in zip(info.shape, array.shape)
            ):
                raise ValueError(
                    f"input {index} has shape {array.shape}, the graph expects "
                    f"{info.shape}"
                )

        if allocator is not None:
            return self._model.run(
                arrays,
                lambda index, shape: allocator(tuple(shape), self.output_dtypes[index]),
            )

        results = []
        outputs = self._model.run(arrays)
        for index, (shape, element_size, data) in enumerate(outputs):
            dtype = self.output_dtypes[index]
            if dtype.itemsize != element_size:
                raise TypeError(
                    f"output {index} has {element_size}-byte elements, which "
                    f"{dtype} does not store"
                )
            results.append(data.view(dtype).reshape(shape))
        return results


def run(
    artifact: Artifact | str | os.PathLike,
    *inputs: np.ndarray,
    output_dtypes: Sequence[np.dtype] | None = None,
) -> list[np.ndarray]:
    """Loads artifact, runs it once on inputs, and returns its outputs."""
    return Model(artifact, output_dtypes).run(*inputs)
