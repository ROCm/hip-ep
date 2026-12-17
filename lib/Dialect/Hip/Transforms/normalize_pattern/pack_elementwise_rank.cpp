/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- pack_elementwise_rank.cpp - elementwise rank packing ---------------===//
//
// See pack_elementwise_rank.hpp for the rewrite.
//===----------------------------------------------------------------------===//

#include "pack_elementwise_rank.hpp"

#include "normalize_utils.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/IR/HipShapeUtils.h"

#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/PatternMatch.h>

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVector.h>

#include <cstdint>

namespace mlir::hip::normalize {
namespace {

/// Right-align v to rank with leading unit dims (rank-0 passes through), then
/// collapse it along groups.
Value packOperand(OpBuilder &b, Location loc, Value v, int64_t rank,
                  ArrayRef<ReassociationIndices> groups) {
  auto type = cast<RankedTensorType>(v.getType());
  if (type.getRank() == 0)
    return v;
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
    v = tensor::ExpandShapeOp::create(b, loc, alignedType, v, reassociation,
                                      outputShape);
    type = alignedType;
  }
  SmallVector<int64_t> packedShape;
  for (const ReassociationIndices &group : groups) {
    int64_t product = 1;
    for (int64_t dim : group)
      product *= type.getDimSize(dim);
    packedShape.push_back(product);
  }
  auto packedType = RankedTensorType::get(packedShape, type.getElementType(),
                                          type.getEncoding());
  return tensor::CollapseShapeOp::create(b, loc, packedType, v, groups);
}

/// A tensor.empty destination is recreated at the packed shape; any other
/// destination keeps its buffer through a collapse.
Value packDestination(OpBuilder &b, Location loc, Value output,
                      RankedTensorType packedType,
                      ArrayRef<ReassociationIndices> groups) {
  if (output.getDefiningOp<tensor::EmptyOp>())
    return tensor::EmptyOp::create(b, loc, packedType.getShape(),
                                   packedType.getElementType());
  return tensor::CollapseShapeOp::create(b, loc, packedType, output, groups);
}

/// Rewrites a static rank > 4 broadcast op into the same op at rank <= 4.
template <typename OpTy>
struct PackElementwiseRank : public OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    if (op->getNumResults() != 1)
      return rewriter.notifyMatchFailure(op, "expects the tensor form");
    auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!resultType || resultType.getRank() <= kMaxElementwiseRank)
      return rewriter.notifyMatchFailure(op,
                                         "rank <= 4 takes the kernel as is");
    if (!resultType.hasStaticShape())
      return rewriter.notifyMatchFailure(
          op, "packing groups dims by static extents; a dynamic rank > 4 "
              "stays");
    if (op.getOutput().getType() != resultType)
      return rewriter.notifyMatchFailure(op,
                                         "destination and result types differ");
    auto lhsType = dyn_cast<RankedTensorType>(op.getLhs().getType());
    auto rhsType = dyn_cast<RankedTensorType>(op.getRhs().getType());
    if (!lhsType || !rhsType || !lhsType.hasStaticShape() ||
        !rhsType.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "expects static ranked operands");

    FailureOr<SmallVector<ReassociationIndices>> groups = packBroadcastAxes(
        resultType.getShape(), {lhsType.getShape(), rhsType.getShape()},
        kMaxElementwiseRank);
    if (failed(groups))
      return rewriter.notifyMatchFailure(
          op, "no grouping keeps every operand fully broadcast or fully "
              "present");

    SmallVector<int64_t> packedShape;
    for (const ReassociationIndices &group : *groups) {
      int64_t product = 1;
      for (int64_t dim : group)
        product *= resultType.getDimSize(dim);
      packedShape.push_back(product);
    }
    auto packedType = RankedTensorType::get(
        packedShape, resultType.getElementType(), resultType.getEncoding());

    Location loc = op.getLoc();
    int64_t rank = resultType.getRank();
    Value lhs = packOperand(rewriter, loc, op.getLhs(), rank, *groups);
    Value rhs = packOperand(rewriter, loc, op.getRhs(), rank, *groups);
    Value init =
        packDestination(rewriter, loc, op.getOutput(), packedType, *groups);

    // Rebuild generically so every attribute (hip.mod's fmod) is kept.
    OperationState state(loc, op->getName());
    state.addOperands({op.getCtx(), lhs, rhs, init});
    state.addTypes(packedType);
    state.addAttributes(op->getAttrs());
    Operation *packed = rewriter.create(state);

    SmallVector<OpFoldResult> outputShape;
    for (int64_t dim : resultType.getShape())
      outputShape.push_back(rewriter.getIndexAttr(dim));
    rewriter.replaceOpWithNewOp<tensor::ExpandShapeOp>(
        op, resultType, packed->getResult(0), *groups, outputShape);
    return success();
  }
};

} // namespace

void populatePackElementwiseRankPattern(RewritePatternSet &patterns) {
  patterns.add<PackElementwiseRank<AddOp>, PackElementwiseRank<SubOp>,
               PackElementwiseRank<MulOp>, PackElementwiseRank<DivOp>,
               PackElementwiseRank<MaxOp>, PackElementwiseRank<MinOp>,
               PackElementwiseRank<AndOp>, PackElementwiseRank<OrOp>,
               PackElementwiseRank<EqualOp>, PackElementwiseRank<LessOp>,
               PackElementwiseRank<ModOp>>(patterns.getContext());
}

} // namespace mlir::hip::normalize
