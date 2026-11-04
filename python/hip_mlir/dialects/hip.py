#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""HIP dialect operation classes generated from HipOps.td, plus HIP types.

The HIP dialect itself is registered when ``hip_mlir._mlir_libs`` is first
imported (for example by ``hip_mlir.ir``) and runs ``_site_initialize_0``.
"""

from ._hip_ops_gen import *  # noqa: F403
from ._hip_ops_gen import _Dialect  # noqa: F401
from .._mlir_libs._hipDialects import *  # noqa: F403
