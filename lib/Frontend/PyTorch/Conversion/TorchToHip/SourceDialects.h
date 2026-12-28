/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_FRONTEND_PYTORCH_SOURCE_DIALECTS_H
#define HIP_FRONTEND_PYTORCH_SOURCE_DIALECTS_H

namespace mlir {
class DialectRegistry;
} // namespace mlir

namespace mlir::hip::pytorch {

/// Register the dialects used by torch-mlir's Torch backend contract.
void registerSourceDialects(DialectRegistry &registry);

} // namespace mlir::hip::pytorch

#endif // HIP_FRONTEND_PYTORCH_SOURCE_DIALECTS_H
