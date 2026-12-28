/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "TargetDialects.h"

#include "Conversion/TorchToHip/TorchShape.h"

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/DialectRegistry.h"

void mlir::hip::pytorch::registerTargetDialects(DialectRegistry &registry) {
  registry.insert<arith::ArithDialect, func::FuncDialect, HipDialect,
                  tensor::TensorDialect>();
  registerShapeInterfaces(registry);
}
