/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_TRANSFORMS_FUNCTIONROLES_H
#define HIP_TRANSFORMS_FUNCTIONROLES_H

#include "llvm/ADT/StringRef.h"

namespace mlir::hip {

/// The runtime initializes the host pool from this entry's metadata.
inline constexpr llvm::StringLiteral kMainGraphName = "main_graph";

/// Outlined device kernels are dispatch targets, not host pool owners.
inline constexpr llvm::StringLiteral kRockKernelAttrName = "rock.kernel";

} // namespace mlir::hip

#endif // HIP_TRANSFORMS_FUNCTIONROLES_H
