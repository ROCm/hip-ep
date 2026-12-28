/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- HipShapeUtilsReduction.cpp - Reduction shape helpers --------------===//

#include "hip/Dialect/Hip/IR/HipShapeUtils.h"

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallSet.h"

using namespace mlir;

FailureOr<SmallVector<int64_t>>
mlir::hip::normalizeReductionAxes(int64_t rank, ArrayRef<int64_t> axes) {
  SmallVector<int64_t> normalized;
  normalized.reserve(axes.size());
  for (int64_t axis : axes) {
    if (axis < 0)
      axis += rank;
    if (axis < 0 || axis >= rank)
      return failure();
    normalized.push_back(axis);
  }
  llvm::sort(normalized);
  normalized.erase(llvm::unique(normalized), normalized.end());
  return normalized;
}

FailureOr<SmallVector<int64_t>>
mlir::hip::inferReductionShape(ArrayRef<int64_t> inputShape,
                               ArrayRef<int64_t> axes, bool keepdims) {
  if (axes.empty())
    return failure();
  FailureOr<SmallVector<int64_t>> reduced =
      normalizeReductionAxes(static_cast<int64_t>(inputShape.size()), axes);
  if (failed(reduced))
    return failure();
  SmallVector<int64_t> shape;
  shape.reserve(inputShape.size());
  for (auto [dim, extent] : llvm::enumerate(inputShape)) {
    if (!llvm::is_contained(*reduced, static_cast<int64_t>(dim)))
      shape.push_back(extent);
    else if (keepdims)
      shape.push_back(1);
  }
  return shape;
}

LogicalResult mlir::hip::reifyReductionWithKeepdims(
    OpBuilder &b, Location loc, Value data, Value axes, int64_t keepdims,
    int64_t noopWithEmptyAxes, SmallVectorImpl<OpFoldResult> &out) {
  out.clear();
  SmallVector<int64_t> axesList;
  if (!matchConstantIntTensor(axes, axesList))
    return failure();
  return reifyReductionWithKeepdims(b, loc, data, axesList, keepdims,
                                    noopWithEmptyAxes, out);
}

LogicalResult mlir::hip::reifyReductionWithKeepdims(
    OpBuilder &b, Location loc, Value data, ArrayRef<int64_t> axesList,
    int64_t keepdims, int64_t noopWithEmptyAxes,
    SmallVectorImpl<OpFoldResult> &out) {
  out.clear();
  auto dataType = dyn_cast<RankedTensorType>(data.getType());
  if (!dataType)
    return failure();
  ArrayRef<int64_t> dataShape = dataType.getShape();
  int64_t dataRank = dataType.getRank();

  if (axesList.empty()) {
    if (noopWithEmptyAxes != 0) {
      out.reserve(dataRank);
      for (int64_t i : llvm::seq<int64_t>(0, dataRank))
        out.push_back(reifyDimOrConstant(b, loc, dataShape[i], data, i));
      return success();
    }
    if (keepdims) {
      out.append(dataRank, b.getIndexAttr(1));
      return success();
    }
    return success();
  }

  // Validate through the shared rule before any index SSA is created.
  if (failed(inferReductionShape(dataShape, axesList, keepdims)))
    return failure();
  FailureOr<SmallVector<int64_t>> reducedAxes =
      normalizeReductionAxes(dataRank, axesList);
  if (failed(reducedAxes))
    return failure();
  llvm::SmallSet<int64_t, 8> reducedSet(reducedAxes->begin(),
                                        reducedAxes->end());

  out.reserve(dataRank);
  for (int64_t i : llvm::seq<int64_t>(0, dataRank)) {
    if (reducedSet.contains(i)) {
      if (keepdims)
        out.push_back(b.getIndexAttr(1));
    } else {
      out.push_back(reifyDimOrConstant(b, loc, dataShape[i], data, i));
    }
  }
  return success();
}

LogicalResult
mlir::hip::reifyReductionShape(OpBuilder &b, Location loc, Value data,
                               Value axes, int64_t keepdims,
                               int64_t noopWithEmptyAxes, Operation *op,
                               ReifiedRankedShapedTypeDims &reified) {
  if (op->getNumResults() == 0)
    return failure();
  if (!isa<RankedTensorType>(data.getType()))
    return failure();

  SmallVector<OpFoldResult> dims;
  if (succeeded(reifyReductionWithKeepdims(b, loc, data, axes, keepdims,
                                           noopWithEmptyAxes, dims))) {
    reified.assign({std::move(dims)});
    return success();
  }
  return cast<HipDpsOp>(op).reifyResultShapes(b, reified);
}
