/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- mul_reduce_sum_fusion.cpp - one kernel for a weighted sum ---------===//
//
//   Before:
//     %j  = hip.concat(%ctx) ins(%a, %b : tensor<8x32x300x1x4xf32>, ...)
//               outs(%e0 : tensor<8x32x300x2x4xf32>) {axis = 3}
//     %x  = tensor.collapse_shape %j [[0], [1], [2], [3, 4]]
//               : tensor<8x32x300x2x4xf32> into tensor<8x32x300x8xf32>
//     %p  = hip.mul(%ctx) ins(%x, %w : tensor<8x32x300x8xf32>,
//               tensor<8x1x300x8xf32>) outs(%e1 : tensor<8x32x300x8xf32>)
//     %y  = hip.reduce_sum(%ctx) ins(%p, %axes : tensor<8x32x300x8xf32>,
//               tensor<1xi64>) outs(%e2 : tensor<8x32x300xf32>)
//               {keepdims = 0, reduced_axes = [3]}
//   After:
//     %ra = tensor.collapse_shape %a [[0], [1], [2], [3, 4]]   (or its source)
//     %rb = tensor.collapse_shape %b [[0], [1], [2], [3, 4]]
//     %y  = hip.mul_reduce_sum(%ctx) ins(%w, %ra, %rb :
//               tensor<8x1x300x8xf32>, tensor<8x32x300x4xf32>,
//               tensor<8x32x300x4xf32>) outs(%e2 : tensor<8x32x300xf32>)
//               {reduced_axes = [3]}
//
// The product and the joined x are tensors as large as the input; each is
// written once and read back by the next op. The fused op reads the pieces
// of x and the weights once and writes only the sum.
//
// The concatenation is taken only when it joins along the first axis that the
// following collapse (or x itself) merges into the last axis, so each input is
// one [outer, width] row buffer, and only the last axis is reduced.
//
//===----------------------------------------------------------------------===//

#include "mul_reduce_sum_fusion.hpp"

#include "fusion_utils.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <optional>

namespace hip {
namespace fusion_transform {
namespace {

// The kernel takes this many inputs, outer groups and inner groups
// (hip_mul_reduce_sum).
constexpr int64_t kMaxInputs = 16;
constexpr int64_t kMaxOuterGroups = 4;
constexpr int64_t kMaxInnerGroups = 3;

/// The number of groups the axes in [from, to) form: size-1 axes drop out and
/// neighbours the weights treat alike (matched or 1) merge.
int64_t countGroups(llvm::ArrayRef<int64_t> x, llvm::ArrayRef<int64_t> w,
                    int64_t from, int64_t to) {
  int64_t groups = 0;
  std::optional<bool> lastKind;
  for (int64_t d : llvm::seq<int64_t>(from, to)) {
    if (x[d] == 1)
      continue;
    const bool same = w[d] == x[d];
    if (lastKind != same)
      ++groups;
    lastKind = same;
  }
  return groups;
}

/// A value of `type` equal in memory to `value`: the source when `value` is
/// an expansion of it, else a collapse of `value`.
mlir::Value rowView(mlir::PatternRewriter &rewriter, mlir::Value value,
                    mlir::RankedTensorType type) {
  if (value.getType() == type)
    return value;
  if (auto expand = value.getDefiningOp<mlir::tensor::ExpandShapeOp>())
    if (expand.getSrc().getType() == type)
      return expand.getSrc();
  const int64_t rank = type.getRank();
  llvm::SmallVector<mlir::ReassociationIndices> groups;
  for (int64_t d : llvm::seq<int64_t>(rank - 1))
    groups.push_back({d});
  mlir::ReassociationIndices last;
  for (int64_t d : llvm::seq<int64_t>(
           rank - 1,
           mlir::cast<mlir::RankedTensorType>(value.getType()).getRank()))
    last.push_back(d);
  groups.push_back(last);
  return mlir::tensor::CollapseShapeOp::create(rewriter, value.getLoc(), type,
                                               value, groups);
}

/// True when `concat`, read by `collapse` (when there is one) or directly,
/// joins its inputs along the first axis of x's last axis, with static inputs
/// and at most kMaxInputs of them.
bool joinsLastAxis(mlir::hip::ConcatOp concat,
                   mlir::tensor::CollapseShapeOp collapse, int64_t rank) {
  if (concat.getAxis() != rank - 1 ||
      static_cast<int64_t>(concat.getInputs().size()) > kMaxInputs ||
      !llvm::all_of(concat.getInputs().getTypes(), [](mlir::Type type) {
        auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(type);
        return tensor && tensor.hasStaticShape();
      }))
    return false;
  auto concatType =
      mlir::dyn_cast<mlir::RankedTensorType>(concat->getResult(0).getType());
  if (!concatType || !concatType.hasStaticShape())
    return false;
  if (!collapse)
    return concatType.getRank() == rank;
  // Groups [0] .. [rank - 2] stay, and [rank - 1, ...] is the joined axis.
  llvm::SmallVector<mlir::ReassociationIndices> groups =
      collapse.getReassociationIndices();
  if (static_cast<int64_t>(groups.size()) != rank)
    return false;
  for (int64_t d : llvm::seq<int64_t>(rank - 1))
    if (groups[d] != mlir::ReassociationIndices{d})
      return false;
  return groups.back().front() == rank - 1;
}

struct MulReduceSumFusion
    : public mlir::OpRewritePattern<mlir::hip::ReduceSumOp> {
  using OpRewritePattern::OpRewritePattern;
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MulReduceSumFusion)

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::ReduceSumOp reduce,
                  mlir::PatternRewriter &rewriter) const override {
    if (reduce->getNumResults() != 1)
      return rewriter.notifyMatchFailure(reduce, "not in tensor form");
    mlir::DenseI64ArrayAttr axesAttr = reduce.getReducedAxesAttr();
    auto mul = reduce.getData().getDefiningOp<mlir::hip::MulOp>();
    if (!axesAttr || !mul || !reduce.getData().hasOneUse() ||
        mul.getCtx() != reduce.getCtx())
      return rewriter.notifyMatchFailure(
          reduce, "data is not a hip.mul read by this reduction only");
    llvm::ArrayRef<int64_t> axes = axesAttr.asArrayRef();
    if (axes.empty() ||
        axes.back() - axes.front() + 1 != static_cast<int64_t>(axes.size()))
      return rewriter.notifyMatchFailure(reduce, "axes are not one run");
    if (mul.getLhs() == mul.getRhs())
      return rewriter.notifyMatchFailure(reduce, "square, left for reduce_l2");

    auto productType =
        mlir::dyn_cast<mlir::RankedTensorType>(mul->getResult(0).getType());
    auto resultType =
        mlir::dyn_cast<mlir::RankedTensorType>(reduce->getResult(0).getType());
    if (!productType || !resultType || !productType.hasStaticShape() ||
        !resultType.hasStaticShape() ||
        !(productType.getElementType().isF16() ||
          productType.getElementType().isF32()))
      return rewriter.notifyMatchFailure(reduce,
                                         "need static f16 or f32 tensors");
    const int64_t rank = productType.getRank();
    if (axes.front() < 0 || axes.back() >= rank)
      return rewriter.notifyMatchFailure(reduce, "axis out of range");

    // x is the operand with the shape of the product, the weights the other.
    mlir::Value x = mul.getLhs(), w = mul.getRhs();
    if (x.getType() != productType)
      std::swap(x, w);
    auto weightsType = mlir::dyn_cast<mlir::RankedTensorType>(w.getType());
    if (x.getType() != productType || !weightsType ||
        weightsType.getRank() != rank ||
        weightsType.getElementType() != productType.getElementType() ||
        !weightsType.hasStaticShape())
      return rewriter.notifyMatchFailure(
          mul, "operands are not a product-shaped x and same-rank weights");
    if (!isMulReduceSumLayout(productType.getShape(), weightsType.getShape(),
                              axes.front(), axes.size()))
      return rewriter.notifyMatchFailure(mul, "layout not handled by kernel");

    // x as the join of row buffers, when nothing else reads the join. The
    // concat is along the first axis of the one joined axis of x (itself, or
    // the tail a collapse merges into x's last axis), so each input is one
    // [outer, width] row buffer.
    llvm::SmallVector<mlir::Value> pieces;
    mlir::hip::ConcatOp concat;
    mlir::tensor::CollapseShapeOp collapse;
    if (axes.size() == 1 && axes.front() == rank - 1 && x.hasOneUse()) {
      mlir::Value joined = x;
      collapse = x.getDefiningOp<mlir::tensor::CollapseShapeOp>();
      if (collapse && collapse.getSrc().hasOneUse())
        joined = collapse.getSrc();
      else
        collapse = {};
      concat = joined.getDefiningOp<mlir::hip::ConcatOp>();
      if (concat && (concat.getCtx() != reduce.getCtx() ||
                     !joinsLastAxis(concat, collapse, rank)))
        concat = {};
    }
    if (concat) {
      for (mlir::Value input : concat.getInputs()) {
        auto inputType = mlir::cast<mlir::RankedTensorType>(input.getType());
        llvm::SmallVector<int64_t> shape(
            inputType.getShape().take_front(rank - 1));
        int64_t width = 1;
        for (int64_t d : llvm::seq<int64_t>(rank - 1, inputType.getRank()))
          width *= inputType.getDimSize(d);
        shape.push_back(width);
        pieces.push_back(rowView(
            rewriter, input,
            mlir::RankedTensorType::get(shape, inputType.getElementType())));
      }
    } else {
      pieces.push_back(x);
    }

    auto fused = mlir::hip::MulReduceSumOp::create(
        rewriter, reduce.getLoc(), resultType, reduce.getCtx(), w, pieces,
        reduce.getOutput(), axesAttr);
    rewriter.replaceOp(reduce, fused->getResult(0));
    mlir::Operation *mulInit = mul.getOutput().getDefiningOp();
    rewriter.eraseOp(mul);
    mlir::Operation *concatInit = nullptr;
    if (concat) {
      concatInit = concat.getOutput().getDefiningOp();
      if (collapse)
        rewriter.eraseOp(collapse);
      rewriter.eraseOp(concat);
    }
    for (mlir::Operation *init : {mulInit, concatInit})
      if (init && mlir::isOpTriviallyDead(init))
        rewriter.eraseOp(init);
    return mlir::success();
  }
};

} // namespace

bool isMulReduceSumLayout(llvm::ArrayRef<int64_t> x, llvm::ArrayRef<int64_t> w,
                          int64_t first, int64_t count) {
  const int64_t rank = x.size();
  if (static_cast<int64_t>(w.size()) != rank)
    return false;
  for (int64_t d : llvm::seq<int64_t>(rank)) {
    if (w[d] != x[d] && w[d] != 1)
      return false;
    // The weights match the product over the reduced axes.
    if (d >= first && d < first + count && w[d] != x[d])
      return false;
  }
  return countGroups(x, w, 0, first) <= kMaxOuterGroups &&
         countGroups(x, w, first + count, rank) <= kMaxInnerGroups;
}

void populateMulReduceSumFusionPattern(mlir::RewritePatternSet &patterns,
                                       mlir::PatternBenefit benefit) {
  patterns.add<MulReduceSumFusion>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip
