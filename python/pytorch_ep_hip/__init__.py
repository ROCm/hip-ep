#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""torch.compile backend for hip-ep.

Installing the wheel registers ``backend="hipep"`` with TorchDynamo through the
``torch_dynamo_backends`` entry point; no import is needed.
"""


class HipepError(RuntimeError):
    """A hip-ep installation, compilation, or execution error."""


class HipepUnsupportedError(HipepError):
    """A graph cannot be executed by the hip-ep configuration in use."""


__all__ = ["HipepError", "HipepUnsupportedError"]
