/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_LOOM_HOST_LAUNCH_LOWERING_H
#define HIP_LOOM_HOST_LAUNCH_LOWERING_H

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "llvm/Support/JSON.h"

namespace mlir::hip::loom {
// Emits an ordinary host function with this C ABI:
// int32_t(const int64_t *inputs, size_t count, uint64_t *results, size_t
// count). Zero denotes success. Rejected inputs leave the output array
// untouched. The caller owns invocation ordering and completion, including
// helper failure.
mlir::FailureOr<mlir::LLVM::LLVMFuncOp>
lowerHostLaunch(const llvm::json::Object &graph, mlir::OpBuilder &builder,
                mlir::Location location, llvm::StringRef name);
} // namespace mlir::hip::loom

#endif
