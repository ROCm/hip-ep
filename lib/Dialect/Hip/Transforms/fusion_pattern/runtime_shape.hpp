/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- runtime_shape.hpp - prove two tensors share their runtime extents --===//
//
// Identical types do not prove a dynamic axis has one runtime extent:
// tensor<?x?x14336xf16> matches tensor<?x?x14336xf16> when one side is
// [4, S, 14336] and the other is [1, S, 14336], and an elementwise hip op
// would broadcast. Each dynamic axis must trace to the same extent. A block
// argument is its own extent. hip.matmul and hip.qmatmul contribute M from
// the activation and N from the weight; hip.matmul_nbits contributes every
// axis but the last from the activation and the last from its N attribute.
// That is the same source choice as reifyMatmulLikeShape and
// MatMulNBitsOp::reifyResultShapes. A matmul batch axis broadcasts, so it
// comes from an operand only when the other one lacks the axis or is
// statically 1 there. A destination sized as an extent plus or minus
// constants (a pad, a convolution window) is that extent with a constant
// offset, so a pad of 1 on each side followed by a 3-wide stride-1 window
// traces back to the input's extent. Two tensor.reshape results of one shape
// with a single dynamic axis share it when their sources are proven to share
// every extent.
//
// Otherwise both extents are expanded into index expressions over the
// extents no rule can follow further, through destination sizes, reshape
// shape elements and integer arithmetic. Broadcast and ONNX Reshape sizes
// guard an extent with `select(x == c, ...)`; an undecided comparison is
// proven under each outcome separately, with `x` replaced by `c` on the equal
// side, and the extents match when every case yields identical expressions.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Value.h"

namespace hip {
namespace fusion_transform {

/// True when `lhs` and `rhs` have the same ranked type and every dynamic
/// axis traces to a common, proven runtime extent.
bool sameRuntimeShape(mlir::Value lhs, mlir::Value rhs);

/// sameRuntimeShape for the two operands of one broadcasting elementwise op:
/// a case in which two dynamic extents are distinct constants above 1 cannot
/// broadcast and so needs no proof (a 0 extent is not an error at runtime).
/// True when the op cannot broadcast at runtime.
bool cannotBroadcast(mlir::Value lhs, mlir::Value rhs);

/// True when axis `lhsDim` of `lhs` and axis `rhsDim` of `rhs` trace to a
/// common, proven runtime extent (or the same static size).
bool sameRuntimeExtent(mlir::Value lhs, int64_t lhsDim, mlir::Value rhs,
                       int64_t rhsDim);

/// True when the declared size `size` (a constant, a tensor.dim, or a scalar
/// SSA value) is proven to equal axis `dim` of `value` at runtime.
bool sizeIsExtent(mlir::OpFoldResult size, mlir::Value value, int64_t dim);

} // namespace fusion_transform
} // namespace hip
