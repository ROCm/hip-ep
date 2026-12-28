/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_DIALECT_HIP_TRANSFORMS_WINOGRADREWRITE_H
#define HIP_DIALECT_HIP_TRANSFORMS_WINOGRADREWRITE_H

#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/Value.h>

namespace mlir::hip {
class ConvOp;

namespace winograd {

bool isI64Array(ArrayAttr attr, ArrayRef<int64_t> want);

/// Check the kernel and buffer requirements, not layout or profitability.
bool isCandidate(ConvOp conv);

/// Recognize resize, transpose, slice and reshape producers. The caller
/// decides whether the flow can consume the view or a materialized result.
bool isViewProducer(Value input);

/// Follow a single-reader, type-preserving pointwise chain and check that
/// every final reader extracts a slice of the result.
bool hasOnlySliceConsumers(ConvOp conv);

// conv -> [activation] -> [mul by scalar] -> add(residual) -> [activation].
// Every intermediate value is read once and has the conv result's type.
// Without a residual only the first activation can be fused.
struct Epilogue {
  SmallVector<Operation *, 4> ops; // in order; the last one is replaced
  StringRef activation = "none";
  double alpha = 0.0;
  Value residual;
  double scale = 1.0;
  StringRef postActivation = "none";
  double postAlpha = 0.0;
};

/// Use anyShape only to probe for a residual tail, not to rewrite it.
Epilogue matchEpilogue(ConvOp conv, bool fuseResidual, bool anyShape = false);

} // namespace winograd
} // namespace mlir::hip
#endif
