//
// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//

// Entry point for the HIP dialect Python bindings. mlir-tblgen places the
// generated module next to this file, so the wrapper lives under dialects/
// and includes the dialect's own definitions.
#ifndef PYTHON_BINDINGS_HIP_OPS
#define PYTHON_BINDINGS_HIP_OPS

include "hip/Dialect/IR/HipOps.td"

#endif // PYTHON_BINDINGS_HIP_OPS
