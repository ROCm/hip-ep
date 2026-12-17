/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The `torch.operator` names the frontend lowers. The importer emits an
// unregistered ATen op as `torch.operator "torch.aten.<name>"`; the capability
// document publishes this table, and every pattern that lowers such an op
// matches it through matchAtenOperator, so no pattern can lower a name the
// document omits.

#include "Patterns.h"

#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "llvm/ADT/STLExtras.h"

namespace {

// Sorted. Each name is lowered by one of the patterns under Patterns/.
constexpr llvm::StringLiteral loweredTorchOperators[] = {
    "aten._weight_norm",
    "aten.concat",
    "aten.diff",
    "aten.upsample_bicubic2d",
    "aten.upsample_bicubic2d.vec",
    "aten.upsample_linear1d",
    "aten.upsample_linear1d.vec"};

} // namespace

llvm::ArrayRef<llvm::StringLiteral>
mlir::hip::pytorch::getLoweredTorchOperators() {
  return loweredTorchOperators;
}

bool mlir::hip::pytorch::isAtenOperator(torch::Torch::OperatorOp op,
                                        llvm::StringRef name) {
  llvm::StringRef actual = op.getName();
  actual.consume_front("torch.");
  return actual == name && llvm::is_contained(loweredTorchOperators, name);
}

bool mlir::hip::pytorch::matchAtenOperator(torch::Torch::OperatorOp op,
                                           llvm::StringRef name,
                                           unsigned numOperands,
                                           unsigned numResults) {
  return isAtenOperator(op, name) && op->getNumOperands() == numOperands &&
         op->getNumResults() == numResults && op->getNumRegions() == 0;
}
