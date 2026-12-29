/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_FRONTEND_PYTORCH_BROADCAST_SHAPE_H
#define HIP_FRONTEND_PYTORCH_BROADCAST_SHAPE_H

#include "hip/Dialect/Hip/IR/HipShapeUtils.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::hip::pytorch {

/// Broadcast two static shapes with the HipShapeUtils rule that result-shape
/// reification also uses, so the conversion and reifyResultShapes agree.
/// inferBroadcastShape reports conflicts through an error callback; a failing
/// match is not an error here (another pattern may still apply and callers
/// choose the diagnostic), so the diagnostic is abandoned.
inline FailureOr<SmallVector<int64_t>>
inferBroadcast(Location loc, ArrayRef<int64_t> lhs, ArrayRef<int64_t> rhs) {
  return inferBroadcastShape({lhs, rhs}, [&] {
    InFlightDiagnostic diagnostic = emitError(loc);
    diagnostic.abandon();
    return diagnostic;
  });
}

} // namespace mlir::hip::pytorch

#endif // HIP_FRONTEND_PYTORCH_BROADCAST_SHAPE_H
