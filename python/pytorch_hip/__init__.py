#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""PyTorch integration for hip-ep.

Installing the wheel registers ``backend="hipep"`` with TorchDynamo through the
``torch_dynamo_backends`` entry point; no import is needed. ``compile_exported``
compiles a ``torch.export`` program.
"""


class HipepError(RuntimeError):
    """A hip-ep installation, compilation, or execution error."""


class HipepUnsupportedError(HipepError):
    """A graph cannot be executed by the hip-ep configuration in use."""


def compile_exported(program, *, device=None, max_cache_size=None):
    """Compile a ``torch.export.ExportedProgram``; see ``_export.compile_exported``."""
    # Imported on use: the package root stays importable without loading torch.
    from ._export import compile_exported as compile_program

    return compile_program(program, device=device, max_cache_size=max_cache_size)


__all__ = ["HipepError", "HipepUnsupportedError", "compile_exported"]
