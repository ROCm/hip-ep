#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""vLLM compiler interface that compiles each piece of the model with hip-ep."""

from vllm.compilation.compiler_interface import CompilerInterface

from . import _regions
from ._regions import FALLBACK_ENV, STATS, ExecutableCache

__all__ = ["FALLBACK_ENV", "HipepCompiler", "compile_stats", "reset_compile_stats"]


def compile_stats():
    """Counts for this process: ``native_compiles``, ``reused``, ``fallbacks``."""
    return STATS.snapshot()


def reset_compile_stats():
    STATS.reset()


class HipepCompiler(CompilerInterface):
    """Compile vLLM's piecewise subgraphs, which sit between attention layers.

    No cache handle is returned: hip-ep keeps no artifact vLLM could reload,
    so vLLM compiles again on every start. ``compute_hash`` and
    ``initialize_cache`` are deliberately not defined; vLLM's defaults apply.
    """

    name = "hipep"

    def __init__(self):
        # Layers that import to the same module share one native executable
        # for as long as this compiler lives.
        self._executables = ExecutableCache()

    def compile(self, graph, example_inputs, compiler_config, compile_range, key=None):
        return _regions.compile_subgraph(
            graph, example_inputs, compile_range, self._executables
        ), None
