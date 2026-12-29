/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- Providers.h - The registration of each Loom operator ---------------===//
//
// One function per operator in lib/Loom/Ops/<Name>; Registry.cpp calls each
// to build the registry (Core/OperatorProvider.h).
//
//===----------------------------------------------------------------------===//

#ifndef HIP_COMPILER_LOOM_PROVIDERS_H
#define HIP_COMPILER_LOOM_PROVIDERS_H

namespace mlir::hip::loom {

class OperatorRegistry;

/// Packed matmul (MatmulPacked/Compiler/PackedMatmulProvider.cpp).
void registerPackedMatmulProvider(OperatorRegistry &registry);

} // namespace mlir::hip::loom

#endif // HIP_COMPILER_LOOM_PROVIDERS_H
