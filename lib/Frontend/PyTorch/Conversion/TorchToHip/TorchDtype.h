/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_FRONTEND_PYTORCH_TORCH_DTYPE_H
#define HIP_FRONTEND_PYTORCH_TORCH_DTYPE_H

#include "mlir/IR/Matchers.h"
#include "mlir/IR/Value.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchTypes.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"

#include <cstdint>
#include <optional>

namespace mlir::hip::pytorch {

/// Returns the torch ScalarType code of a Torch-dialect element type, or
/// nullopt when the type has none.
///
/// torch::Torch::getScalarTypeForType aborts the process on a type it does
/// not know, and it knows only *signed* integers. Converted builtin tensors
/// carry signless integers, so asking it about a converted type crashes the
/// compiler on valid input. Callers must pass the element type of the Torch
/// value type, and an unsupported type becomes a match failure here.
inline std::optional<int64_t> getTorchScalarType(Type element) {
  if (!element)
    return std::nullopt;
  if (element.isF32() || element.isF64() || element.isF16() ||
      element.isBF16() || element.isSignedInteger(8) ||
      element.isSignedInteger(16) || element.isSignedInteger(32) ||
      element.isSignedInteger(64) || element.isUnsignedInteger(8) ||
      element.isSignlessInteger(1))
    return static_cast<int64_t>(torch::Torch::getScalarTypeForType(element));
  return std::nullopt;
}

/// True when the `dtype` operand of an allocation- or cast-style op agrees
/// with the Torch element type of its result: either it is None (the result
/// type already is the answer) or a constant ScalarType code equal to it.
inline bool dtypeOperandMatchesResult(Value dtype, Value torchResult) {
  if (isa<torch::Torch::NoneType>(dtype.getType()))
    return true;
  auto type = dyn_cast<torch::Torch::ValueTensorType>(torchResult.getType());
  if (!type || !type.hasDtype())
    return false;
  std::optional<int64_t> expected = getTorchScalarType(type.getDtype());
  int64_t actual;
  return expected &&
         matchPattern(dtype, torch::Torch::m_TorchConstantInt(&actual)) &&
         actual == *expected;
}

} // namespace mlir::hip::pytorch

#endif // HIP_FRONTEND_PYTORCH_TORCH_DTYPE_H
