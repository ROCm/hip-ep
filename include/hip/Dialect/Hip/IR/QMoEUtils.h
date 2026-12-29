/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_DIALECT_HIP_IR_QMOEUTILS_H
#define HIP_DIALECT_HIP_IR_QMOEUTILS_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Value.h"

namespace mlir::hip {
// Used before ONNX conversion and when verifying directly constructed HIP IR.
inline StringRef checkQMoEOperandLayout(Value fc1Weights, int64_t fusion,
                                        ArrayRef<Value> fp16Tensors) {
  for (Value tensor : fp16Tensors) {
    if (tensor && !getElementTypeOrSelf(tensor.getType()).isF16())
      return "expected FP16 QMoE data tensors";
  }
  auto fc1 = dyn_cast<ShapedType>(fc1Weights.getType());
  if (fusion == 1 && fc1 && fc1.hasRank() && fc1.getRank() == 3 &&
      !fc1.isDynamicDim(1) && fc1.getDimSize(1) % 2 != 0)
    return "interleaved gate/up requires an even FC1 output width";
  return {};
}
} // namespace mlir::hip

#endif // HIP_DIALECT_HIP_IR_QMOEUTILS_H
