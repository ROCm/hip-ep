/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "SourceDialects.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "torch-mlir/Dialect/Torch/IR/TorchDialect.h"

void mlir::hip::pytorch::registerSourceDialects(DialectRegistry &registry) {
  registry.insert<func::FuncDialect, torch::Torch::TorchDialect>();
}
