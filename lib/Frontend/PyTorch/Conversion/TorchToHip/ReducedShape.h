/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_FRONTEND_PYTORCH_REDUCED_SHAPE_H
#define HIP_FRONTEND_PYTORCH_REDUCED_SHAPE_H

#include "hip/Dialect/Hip/IR/HipShapeUtils.h"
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
/// destination of the hip.reduce_* op from the shared hip::inferReductionShape
/// rule, which hip.reduce_* reification uses as well, so they cannot disagree
/// about which axes are dropped or kept. This wrapper adds only the
/// Torch-specific axis checks: it fails, without side effects beyond the
/// normalization of `axes`, when an axis is out of range or repeated, or, when
/// `requireContiguous` is set, when the axes are not one consecutive run.
/// Callers that treat an empty axis list as "all axes" must expand it first.
inline FailureOr<SmallVector<int64_t>>
inferReducedShape(ArrayRef<int64_t> inputShape, SmallVectorImpl<int64_t> &axes,
                  bool keepDims, bool requireContiguous) {
  // The shared rule wraps negative axes and drops repeats; Torch rejects a
  // repeated axis, so compare the counts.
  FailureOr<SmallVector<int64_t>> normalized = hip::normalizeReductionAxes(
      static_cast<int64_t>(inputShape.size()), axes);
  if (failed(normalized) || normalized->size() != axes.size())
    return failure();
  axes.assign(normalized->begin(), normalized->end());
  if (requireContiguous && !axes.empty() &&
      axes.back() - axes.front() + 1 != static_cast<int64_t>(axes.size()))
    return failure();
  return hip::inferReductionShape(inputShape, axes, keepDims);
}

} // namespace mlir::hip::pytorch

#endif // HIP_FRONTEND_PYTORCH_REDUCED_SHAPE_H
