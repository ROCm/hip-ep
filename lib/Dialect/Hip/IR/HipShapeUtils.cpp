/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- HipShapeUtils.cpp - Core and broadcast shape helpers ---------------===//
//
// Category implementation for the public shape helpers declared in
// `hip/Dialect/Hip/IR/HipShapeUtils.h`.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipShapeUtils.h"
#include "HipShapeUtilsInternal.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Traits.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <functional>
#include <limits>
#include <optional>

using namespace mlir;
using namespace mlir::hip;

namespace mlir::hip::detail {

ArrayRef<int64_t> getShapeOf(Value value) {
  if (auto tensorType = dyn_cast<RankedTensorType>(value.getType()))
    return tensorType.getShape();
  if (auto memrefType = dyn_cast<MemRefType>(value.getType()))
    return memrefType.getShape();
  return {};
}

/// Pretty-print a shape vector with `?` for kDynamic. Used in diagnostics.
std::string formatShape(ArrayRef<int64_t> shape) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "[";
  llvm::interleaveComma(shape, os, [&](int64_t d) {
    if (ShapedType::isDynamic(d))
      os << "?";
    else
      os << d;
  });
  os << "]";
  return out;
}

} // namespace mlir::hip::detail

namespace {

FailureOr<OpFoldResult>
broadcastDim(OpBuilder &b, Location loc, OpFoldResult lhs, OpFoldResult rhs,
             function_ref<InFlightDiagnostic()> emitError) {
  if (lhs == rhs)
    return lhs;

  std::optional<int64_t> lhsStatic = getConstantIntValue(lhs);
  std::optional<int64_t> rhsStatic = getConstantIntValue(rhs);

  if (lhsStatic && rhsStatic) {
    if (*lhsStatic == 1)
      return rhs;
    if (*rhsStatic == 1 || *lhsStatic == *rhsStatic)
      return lhs;
    emitError() << "incompatible broadcast dimensions " << *lhsStatic << " and "
                << *rhsStatic;
    return failure();
  }

  // For a valid broadcast, the dynamic extent must be 1 or the known extent.
  // This also applies when the known extent is 0.
  if (lhsStatic)
    return *lhsStatic == 1 ? rhs : lhs;
  if (rhsStatic)
    return *rhsStatic == 1 ? lhs : rhs;

  Value lhsValue = getValueOrCreateConstantIndexOp(b, loc, lhs);
  Value rhsValue = getValueOrCreateConstantIndexOp(b, loc, rhs);
  Value one = arith::ConstantIndexOp::create(b, loc, 1);
  Value lhsIsOne =
      arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, lhsValue, one);
  return OpFoldResult(
      arith::SelectOp::create(b, loc, lhsIsOne, rhsValue, lhsValue));
}

} // namespace

/// Infer the right-aligned broadcast shape from static extents.
/// Use the upstream rule shared with matmul batch inference.
FailureOr<SmallVector<int64_t>>
mlir::hip::inferBroadcastShape(ArrayRef<ArrayRef<int64_t>> shapes,
                               function_ref<InFlightDiagnostic()> emitError) {
  if (shapes.empty()) {
    emitError() << "broadcast requires at least one input shape";
    return failure();
  }

  SmallVector<int64_t> result(shapes.front());
  for (ArrayRef<int64_t> shape : shapes.drop_front()) {
    SmallVector<int64_t> merged;
    if (!OpTrait::util::getBroadcastedShape(result, shape, merged)) {
      emitError() << "incompatible broadcast shapes "
                  << mlir::hip::detail::formatShape(result) << " and "
                  << mlir::hip::detail::formatShape(shape);
      return failure();
    }
    result = std::move(merged);
  }
  return result;
}

namespace {
/// product *= dim; false for a dynamic extent or an overflow.
bool multiplyDim(int64_t &product, int64_t dim) {
  if (dim < 0)
    return false;
  if (dim != 0 && product > std::numeric_limits<int64_t>::max() / dim)
    return false;
  product *= dim;
  return true;
}
} // namespace

FailureOr<SmallVector<ReassociationIndices>>
mlir::hip::packBroadcastAxes(ArrayRef<int64_t> outShape,
                             ArrayRef<ArrayRef<int64_t>> operandShapes,
                             int64_t maxRank) {
  int64_t rank = outShape.size();
  if (rank <= maxRank || operandShapes.empty())
    return failure();
  if (llvm::any_of(outShape, [](int64_t d) { return d < 0; }))
    return failure();

  // Right-align every operand against the result rank (a rank-0 shape is all
  // 1s) so the checks below can compare them axis by axis.
  SmallVector<SmallVector<int64_t>> aligned;
  for (ArrayRef<int64_t> operand : operandShapes) {
    if (static_cast<int64_t>(operand.size()) > rank ||
        llvm::any_of(operand, [](int64_t d) { return d < 0; }))
      return failure();
    SmallVector<int64_t> shape(rank, 1);
    llvm::copy(operand, shape.begin() + rank - operand.size());
    aligned.push_back(std::move(shape));
  }

  for (int64_t dim : llvm::seq<int64_t>(rank)) {
    bool someOperandCoversOut = false;
    for (const SmallVector<int64_t> &shape : aligned) {
      if (shape[dim] != 1 && shape[dim] != outShape[dim])
        return failure();
      if (shape[dim] == outShape[dim])
        someOperandCoversOut = true;
    }
    if (!someOperandCoversOut)
      return failure();
  }

  auto groupIsSafe = [&](int64_t begin, int64_t end) {
    int64_t outProduct = 1;
    for (int64_t axis = begin; axis < end; ++axis)
      if (!multiplyDim(outProduct, outShape[axis]))
        return false;
    for (const SmallVector<int64_t> &shape : aligned) {
      int64_t product = 1;
      for (int64_t axis = begin; axis < end; ++axis)
        if (!multiplyDim(product, shape[axis]))
          return false;
      if (product != 1 && product != outProduct)
        return false;
    }
    return true;
  };

  SmallVector<ReassociationIndices> chosen;
  for (int64_t wantedGroups = maxRank; wantedGroups >= 1 && chosen.empty();
       --wantedGroups) {
    SmallVector<ReassociationIndices> candidate;
    std::function<bool(int64_t, int64_t)> chooseGroups =
        [&](int64_t begin, int64_t groupsLeft) {
          if (groupsLeft == 1) {
            if (!groupIsSafe(begin, rank))
              return false;
            candidate.emplace_back();
            for (int64_t axis = begin; axis < rank; ++axis)
              candidate.back().push_back(axis);
            return true;
          }

          int64_t lastEnd = rank - (groupsLeft - 1);
          for (int64_t end = begin + 1; end <= lastEnd; ++end) {
            if (!groupIsSafe(begin, end))
              continue;
            candidate.emplace_back();
            for (int64_t axis = begin; axis < end; ++axis)
              candidate.back().push_back(axis);
            if (chooseGroups(end, groupsLeft - 1))
              return true;
            candidate.pop_back();
          }
          return false;
        };
    if (chooseGroups(0, wantedGroups))
      chosen = std::move(candidate);
  }
  if (chosen.empty())
    return failure();
  return chosen;
}

Value mlir::hip::packBroadcastOperand(OpBuilder &b, Location loc, Value operand,
                                      int64_t rank,
                                      ArrayRef<ReassociationIndices> groups) {
  auto type = cast<RankedTensorType>(operand.getType());
  if (type.getRank() == 0)
    return operand;
  if (type.getRank() < rank) {
    int64_t leadingOnes = rank - type.getRank();
    SmallVector<int64_t> alignedShape(leadingOnes, 1);
    llvm::append_range(alignedShape, type.getShape());
    auto alignedType = RankedTensorType::get(
        alignedShape, type.getElementType(), type.getEncoding());
    SmallVector<ReassociationIndices> reassociation;
    ReassociationIndices first;
    for (int64_t i = 0; i <= leadingOnes; ++i)
      first.push_back(i);
    reassociation.push_back(std::move(first));
    for (int64_t i = 1; i < type.getRank(); ++i)
      reassociation.push_back({leadingOnes + i});
    SmallVector<OpFoldResult> outputShape;
    for (int64_t dim : alignedShape)
      outputShape.push_back(b.getIndexAttr(dim));
    operand = tensor::ExpandShapeOp::create(b, loc, alignedType, operand,
                                            reassociation, outputShape);
  }
  return tensor::CollapseShapeOp::create(b, loc, operand, groups);
}

namespace mlir::hip::detail {

/// Merge reified operand shapes with the NumPy broadcast rule.
/// A folded extent can expose a conflict. Discard new operations on failure.
FailureOr<SmallVector<OpFoldResult>>
reifyBroadcastShape(OpBuilder &b, Location loc,
                    ArrayRef<SmallVector<OpFoldResult>> inputShapes,
                    function_ref<InFlightDiagnostic()> emitError) {
  if (inputShapes.empty()) {
    emitError() << "broadcast requires at least one input shape";
    return failure();
  }

  size_t resultRank = 0;
  for (const SmallVector<OpFoldResult> &shape : inputShapes)
    resultRank = std::max(resultRank, shape.size());

  SmallVector<OpFoldResult> result(resultRank, b.getIndexAttr(1));
  for (const SmallVector<OpFoldResult> &shape : inputShapes) {
    size_t pad = resultRank - shape.size();
    for (size_t i : llvm::seq<size_t>(0, resultRank)) {
      OpFoldResult inputDim =
          i < pad ? OpFoldResult(b.getIndexAttr(1)) : shape[i - pad];
      FailureOr<OpFoldResult> merged =
          broadcastDim(b, loc, result[i], inputDim, emitError);
      if (failed(merged))
        return failure();
      result[i] = *merged;
    }
  }
  return result;
}

} // namespace mlir::hip::detail

LogicalResult mlir::hip::verifyDpsComputeOp(Operation *op,
                                            ArrayRef<Value> dataOperands,
                                            unsigned numInits) {
  if (dataOperands.empty())
    return op->emitOpError("expected at least one data operand");

  auto dpsOp = dyn_cast<DestinationStyleOpInterface>(op);
  if (!dpsOp)
    return op->emitOpError(
        "DPS verification requires DestinationStyleOpInterface");
  SmallVector<Value> inits = dpsOp.getDpsInits();
  if (inits.size() != numInits)
    return op->emitOpError("expected ")
           << numInits << " DPS init operand(s), got " << inits.size();

  auto isTensor = [](Value value) {
    return isa<RankedTensorType>(value.getType());
  };
  auto isMemref = [](Value value) { return isa<MemRefType>(value.getType()); };
  if (!isTensor(dataOperands.front()) && !isMemref(dataOperands.front()))
    return op->emitOpError("data operands must be ranked tensors or memrefs");
  bool tensorMode = isTensor(dataOperands.front());
  for (Value value : dataOperands) {
    if (!isTensor(value) && !isMemref(value))
      return op->emitOpError("data operands must be ranked tensors or memrefs");
    if (isTensor(value) != tensorMode)
      return op->emitOpError(
          "all data operands must be the same kind (all tensor or all memref)");
  }

  if (!tensorMode) {
    if (op->getNumResults() != 0)
      return op->emitOpError("memref mode must have zero results, got ")
             << op->getNumResults();
    return success();
  }

  if (op->getNumResults() != numInits)
    return op->emitOpError("tensor mode requires ")
           << numInits << " result(s), got " << op->getNumResults();
  for (unsigned index = 0; index < numInits; ++index) {
    Type resultType = op->getResult(index).getType();
    Type initType = inits[index].getType();
    if (!isa<RankedTensorType>(resultType))
      return op->emitOpError("result #") << index << " must be a ranked tensor";
    if (resultType != initType)
      return op->emitOpError("result type #")
             << index << " (" << resultType << ") must match DPS init type #"
             << index << " (" << initType << ")";
  }
  return success();
}

LogicalResult mlir::hip::verifyHipOpShape(
    Operation *op, function_ref<FailureOr<SmallVector<int64_t>>()> inferShape,
    unsigned initIndex) {
  auto dpsOp = dyn_cast<DestinationStyleOpInterface>(op);
  if (!dpsOp)
    return op->emitOpError(
        "shape verification requires DestinationStyleOpInterface");
  auto inits = dpsOp.getDpsInits();
  if (initIndex >= inits.size())
    return op->emitOpError("shape verification requested DPS init #")
           << initIndex << " but op has " << inits.size() << " init(s)";

  // The shape helper has already emitted a diagnostic on failure.
  FailureOr<SmallVector<int64_t>> expected = inferShape();
  if (failed(expected))
    return failure();

  auto initType = dyn_cast<ShapedType>(inits[initIndex].getType());
  if (!initType)
    return op->emitOpError("init operand is not a shaped type");
  ArrayRef<int64_t> actual = initType.getShape();
  if (actual.size() != expected->size())
    return op->emitOpError("rank mismatch on result: expected rank ")
           << expected->size() << " " << detail::formatShape(*expected)
           << " but outs has rank " << actual.size() << " "
           << detail::formatShape(actual);

  for (size_t d : llvm::seq<size_t>(0, actual.size())) {
    // kDynamic on either side is a wildcard.
    if (ShapedType::isDynamic(actual[d]) ||
        ShapedType::isDynamic((*expected)[d]))
      continue;
    if (actual[d] != (*expected)[d])
      return op->emitOpError("dim ")
             << d << " of result mismatch: expected " << (*expected)[d] << " "
             << detail::formatShape(*expected) << " but outs has " << actual[d]
             << " " << detail::formatShape(actual);
  }
  return success();
}

OpFoldResult mlir::hip::reifyDimOrConstant(OpBuilder &b, Location loc,
                                           int64_t staticDim, Value source,
                                           int64_t sourceDim) {
  if (!ShapedType::isDynamic(staticDim))
    return b.getIndexAttr(staticDim);
  // Reify interface restricts callers to tensor results; if a memref
  // reify path is added later, also add a memref.dim branch + LIT case.
  return tensor::getMixedSize(b, loc, source, sourceDim);
}

Value mlir::hip::createEmptyLike(OpBuilder &builder, Location loc,
                                 RankedTensorType type, Value source) {
  SmallVector<Value> dynSizes;
  for (int64_t dim : llvm::seq<int64_t>(0, type.getRank()))
    if (type.isDynamicDim(dim))
      dynSizes.push_back(tensor::DimOp::create(builder, loc, source, dim));
  return tensor::EmptyOp::create(builder, loc, type.getShape(),
                                 type.getElementType(), dynSizes,
                                 type.getEncoding());
}

FailureOr<SmallVector<OpFoldResult>>
mlir::hip::reifyElementwiseSameShape(OpBuilder &b, Location loc, Value source) {
  auto sourceType = dyn_cast<RankedTensorType>(source.getType());
  if (!sourceType)
    return failure();
  ArrayRef<int64_t> shape = sourceType.getShape();
  SmallVector<OpFoldResult> dims;
  dims.reserve(shape.size());
  for (size_t i : llvm::seq<size_t>(0, shape.size()))
    dims.push_back(reifyDimOrConstant(b, loc, shape[i], source, i));
  return dims;
}

LogicalResult
mlir::hip::reifyElementwiseSameShapeFor(OpBuilder &b, Location loc,
                                        Value source, Operation *op,
                                        ReifiedRankedShapedTypeDims &reified) {
  if (op->getNumResults() == 0)
    return op->emitOpError(
        "same-shape reification requires at least one result");
  FailureOr<SmallVector<OpFoldResult>> dims =
      reifyElementwiseSameShape(b, loc, source);
  if (failed(dims))
    return op->emitOpError(
        "same-shape reification requires a ranked tensor source");
  reified.assign({std::move(*dims)});
  return success();
}

FailureOr<SmallVector<OpFoldResult>> mlir::hip::reifyBroadcastResultShape(
    OpBuilder &b, Location loc, ValueRange operands,
    function_ref<InFlightDiagnostic()> emitError) {
  if (operands.empty()) {
    emitError() << "broadcast requires at least one operand";
    return failure();
  }

  SmallVector<ArrayRef<int64_t>> staticShapes;
  staticShapes.reserve(operands.size());
  for (Value operand : operands) {
    auto operandType = dyn_cast<RankedTensorType>(operand.getType());
    if (!operandType) {
      emitError() << "broadcast operand must be a ranked tensor";
      return failure();
    }
    staticShapes.push_back(operandType.getShape());
  }
  // Reject conflicts visible in the types before reifying dynamic dimensions.
  if (failed(mlir::hip::inferBroadcastShape(staticShapes, emitError)))
    return failure();

  // A dynamic dimension can fold to a constant and expose a later conflict.
  // Keep speculative operations detached until all dimensions are compatible.
  Block pending;
  OpBuilder shapeBuilder(b.getContext());
  shapeBuilder.setInsertionPointToEnd(&pending);

  SmallVector<SmallVector<OpFoldResult>> shapes;
  shapes.reserve(operands.size());
  for (size_t i : llvm::seq<size_t>(0, operands.size())) {
    Value operand = operands[i];
    bool reused = false;
    // Reuse the shape for repeated operands to avoid redundant selections.
    // A linear scan is sufficient for the usual two or three operands.
    for (size_t j : llvm::seq<size_t>(0, i)) {
      if (operand == operands[j]) {
        shapes.push_back(shapes[j]);
        reused = true;
        break;
      }
    }
    if (reused)
      continue;
    shapes.push_back(tensor::getMixedSizes(shapeBuilder, loc, operand));
  }
  auto result =
      detail::reifyBroadcastShape(shapeBuilder, loc, shapes, emitError);
  if (failed(result))
    return failure();

  // Insert in dependency order. Notify the caller's listener only on success.
  while (!pending.empty()) {
    Operation *op = &pending.front();
    op->remove();
    b.insert(op);
  }
  return result;
}

bool mlir::hip::parseDenseIntElements(DenseElementsAttr dense,
                                      SmallVectorImpl<int64_t> &out,
                                      std::optional<int64_t> expectedRank) {
  out.clear();
  if (!dense)
    return false;
  auto tensorType = dyn_cast<RankedTensorType>(dense.getType());
  if (!tensorType || tensorType.getRank() > 1 ||
      (expectedRank && tensorType.getRank() != *expectedRank))
    return false;
  Type elementType = tensorType.getElementType();
  if (!elementType.isInteger(32) && !elementType.isInteger(64))
    return false;
  for (APInt value : dense.getValues<APInt>())
    out.push_back(value.getSExtValue());
  return true;
}

bool mlir::hip::matchConstantIntTensor(Value value,
                                       SmallVectorImpl<int64_t> &out,
                                       std::optional<int64_t> expectedRank) {
  out.clear();
  if (!value)
    return false;
  IntegerAttr intAttr;
  DenseIntElementsAttr denseAttr;
  if (matchPattern(value, m_Constant(&intAttr))) {
    if (expectedRank && *expectedRank != 0)
      return false;
    out.push_back(intAttr.getInt());
    return true;
  }
  if (matchPattern(value, m_Constant(&denseAttr)))
    return parseDenseIntElements(denseAttr, out, expectedRank);
  return false;
}

LogicalResult
mlir::hip::reifyBroadcastShapeFor(OpBuilder &b, Location loc,
                                  ValueRange operands, Operation *op,
                                  ReifiedRankedShapedTypeDims &reified) {
  if (op->getNumResults() == 0)
    return failure();
  for (Value v : operands)
    if (!isa<RankedTensorType>(v.getType()))
      return failure();
  FailureOr<SmallVector<OpFoldResult>> dims = reifyBroadcastResultShape(
      b, loc, operands, [&]() { return op->emitOpError(); });
  if (failed(dims))
    return failure();
  reified.assign({std::move(*dims)});
  return success();
}
