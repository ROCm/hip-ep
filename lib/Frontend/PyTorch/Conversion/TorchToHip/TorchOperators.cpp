/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The `torch.operator` names the frontend lowers. The importer emits an ATen
// op that has no registered Torch op as `torch.operator "torch.aten.<name>"`.
// The capability document publishes this table, and every pattern that lowers
// such an op matches it through matchAtenOperator, so no pattern can lower a
// name the document omits.

#include "Conversion/TorchToHip/Patterns.h"

#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "llvm/ADT/STLExtras.h"

namespace {

// Sorted. Each name is lowered by one of the patterns under Patterns/.
constexpr llvm::StringLiteral loweredTorchOperators[] = {
    "aten._native_batch_norm_legit_no_training",
    "aten._upsample_nearest_exact1d.vec",
    "aten._upsample_nearest_exact2d.vec",
    "aten._weight_norm",
    "aten.argsort.stable",
    "aten.concat",
    "aten.diff",
    "aten.index_add",
    "aten.index_copy",
    "aten.sort.stable",
    "aten.squeeze.dims",
    "aten.take_along_dim",
    "aten.tensordot",
    "aten.upsample_linear1d",
    "aten.upsample_linear1d.vec",
    "aten.vstack"};

} // namespace

llvm::ArrayRef<llvm::StringLiteral>
mlir::hip::pytorch::getLoweredTorchOperators() {
  return loweredTorchOperators;
}

bool mlir::hip::pytorch::matchAtenOperator(torch::Torch::OperatorOp op,
                                           llvm::StringRef name,
                                           unsigned numOperands,
                                           unsigned numResults) {
  llvm::StringRef actual = op.getName();
  return actual.consume_front("torch.") && actual == name &&
         llvm::is_contained(loweredTorchOperators, name) &&
         op->getNumOperands() == numOperands &&
         op->getNumResults() == numResults && op->getNumRegions() == 0;
}
