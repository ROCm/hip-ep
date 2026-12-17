/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_FRONTEND_PYTORCH_REDUCED_SHAPE_H
#define HIP_FRONTEND_PYTORCH_REDUCED_SHAPE_H

#include "mlir/Support/LLVM.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cstdint>

namespace mlir::hip::pytorch {

/// Normalizes reduction `axes` in place (negative axes wrap, the result is
/// sorted) and returns the reduced shape of `inputShape`.
///
/// Every reduction lowering derives both its accepted result type and the DPS
/// destination of the hip.reduce_* op from this one rule, so they cannot
/// disagree about which axes are dropped or kept. Fails, without side effects
/// beyond the normalization of `axes`, when an axis is out of range or
/// repeated, or, when `requireContiguous` is set, when the axes are not one
/// consecutive run. Callers that treat an empty axis list as "all axes" must
/// expand it first.
inline FailureOr<SmallVector<int64_t>>
inferReducedShape(ArrayRef<int64_t> inputShape, SmallVectorImpl<int64_t> &axes,
                  bool keepDims, bool requireContiguous) {
  const int64_t rank = static_cast<int64_t>(inputShape.size());
  if (axes.empty())
    return failure();
  for (int64_t &axis : axes) {
    if (axis < 0)
      axis += rank;
    if (axis < 0 || axis >= rank)
      return failure();
  }
  llvm::sort(axes);
  if (std::adjacent_find(axes.begin(), axes.end()) != axes.end())
    return failure();
  if (requireContiguous &&
      axes.back() - axes.front() + 1 != static_cast<int64_t>(axes.size()))
    return failure();

  SmallVector<int64_t> shape;
  for (int64_t dim = 0; dim < rank; ++dim) {
    if (llvm::is_contained(axes, dim)) {
      if (keepDims)
        shape.push_back(1);
    } else {
      shape.push_back(inputShape[dim]);
    }
  }
  return shape;
}

} // namespace mlir::hip::pytorch

#endif // HIP_FRONTEND_PYTORCH_REDUCED_SHAPE_H
