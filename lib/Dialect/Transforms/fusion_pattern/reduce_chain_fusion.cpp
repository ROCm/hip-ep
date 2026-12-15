/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- reduce_chain_fusion.cpp - one reduction for a chain of reductions --===//
//
//   Before:
//     %t = hip.reduce_max(%ctx) ins(%x, %a : tensor<8x64x7x7xf16>,
//              tensor<1xi64>) outs(%e0 : tensor<8x64x7xf16>)
//              {keepdims = 0, reduced_axes = [3]}
//     %y = hip.reduce_max(%ctx) ins(%t, %b : tensor<8x64x7xf16>,
//              tensor<1xi64>) outs(%e1 : tensor<8x64xf16>)
//              {keepdims = 0, reduced_axes = [2]}
//   After:
//     %ab = arith.constant dense<[2, 3]> : tensor<2xi64>
//     %y  = hip.reduce_max(%ctx) ins(%x, %ab : tensor<8x64x7x7xf16>,
//               tensor<2xi64>) outs(%e1 : tensor<8x64xf16>)
//               {keepdims = 0, reduced_axes = [2, 3]}
//
// The intermediate tensor is no longer written and one kernel runs instead of
// two. An exporter writes the chain for a reduction that the framework spelled
// one axis at a time.
//
// The outer axes index the inner result. With keepdims that is the indexing of
// the inner input; without it, the inner axes were dropped and each outer axis
// is mapped back to the input axis it came from. Both reductions must agree on
// keepdims, since one op either keeps every reduced axis or drops every one.
//
// The runtime reduces one run of consecutive axes, so a chain whose axes are
// not one run stays a chain. The ONNX conversion writes such chains itself,
// for a reduction over several runs, and this pattern leaves those as they are.
//
// For max and min the merged result is the same bit for bit. For sum and mean
// it differs by rounding: the chain rounds the partial result to the element
// type between the two steps.
//
//===----------------------------------------------------------------------===//

#include "reduce_chain_fusion.hpp"

#include "hip/Dialect/IR/HipDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/STLExtras.h"

namespace hip {
namespace fusion_transform {
namespace {

/// The axes `op` reduces, sorted, or an empty vector when they are not known
/// at compile time or `op` reduces nothing.
template <typename OpTy> llvm::SmallVector<int64_t> getStaticAxes(OpTy op) {
  mlir::DenseI64ArrayAttr reduced = op.getReducedAxesAttr();
  if (!reduced)
    return {};
  llvm::SmallVector<int64_t> axes(reduced.asArrayRef());
  llvm::sort(axes);
  return axes;
}

template <typename OpTy>
struct ReduceChainFusion : public mlir::OpRewritePattern<OpTy> {
  ReduceChainFusion(mlir::MLIRContext *context, mlir::PatternBenefit benefit)
      : mlir::OpRewritePattern<OpTy>(context, benefit) {}

  mlir::LogicalResult
  matchAndRewrite(OpTy outer, mlir::PatternRewriter &rewriter) const override {
    if (outer->getNumResults() != 1)
      return rewriter.notifyMatchFailure(outer, "not in tensor form");
    auto inner = outer.getData().template getDefiningOp<OpTy>();
    if (!inner || !outer.getData().hasOneUse() ||
        inner.getCtx() != outer.getCtx())
      return rewriter.notifyMatchFailure(
          outer, "data is not a reduction of this kind read by this op only");
    if (inner.getKeepdims() != outer.getKeepdims())
      return rewriter.notifyMatchFailure(outer, "keepdims differ");
    bool keepdims = outer.getKeepdims() != 0;

    auto inputType =
        mlir::dyn_cast<mlir::RankedTensorType>(inner.getData().getType());
    auto resultType =
        mlir::dyn_cast<mlir::RankedTensorType>(outer->getResult(0).getType());
    llvm::SmallVector<int64_t> innerAxes = getStaticAxes(inner);
    llvm::SmallVector<int64_t> outerAxes = getStaticAxes(outer);
    if (!inputType || !resultType || innerAxes.empty() || outerAxes.empty())
      return rewriter.notifyMatchFailure(outer, "axes are not static");
    int64_t rank = inputType.getRank();
    if (innerAxes.front() < 0 || innerAxes.back() >= rank)
      return rewriter.notifyMatchFailure(outer, "inner axis out of range");

    // The input axis behind each axis of the inner result.
    llvm::SmallVector<int64_t> inputAxisOf;
    for (int64_t axis : llvm::seq<int64_t>(0, rank))
      if (keepdims || !llvm::is_contained(innerAxes, axis))
        inputAxisOf.push_back(axis);
    llvm::SmallVector<int64_t> axes(innerAxes);
    for (int64_t axis : outerAxes) {
      if (axis < 0 || axis >= static_cast<int64_t>(inputAxisOf.size()))
        return rewriter.notifyMatchFailure(outer, "outer axis out of range");
      axes.push_back(inputAxisOf[axis]);
    }
    llvm::sort(axes);
    axes.erase(std::unique(axes.begin(), axes.end()), axes.end());
    // One reduction takes one run of consecutive axes.
    if (axes.back() - axes.front() + 1 != static_cast<int64_t>(axes.size()))
      return rewriter.notifyMatchFailure(outer, "axes are not one run");

    // The merged op writes the outer destination, so it must produce the
    // outer result type.
    llvm::SmallVector<int64_t> shape;
    for (int64_t axis : llvm::seq<int64_t>(0, rank)) {
      if (!llvm::is_contained(axes, axis))
        shape.push_back(inputType.getDimSize(axis));
      else if (keepdims)
        shape.push_back(1);
    }
    if (llvm::ArrayRef<int64_t>(shape) != resultType.getShape())
      return rewriter.notifyMatchFailure(
          outer, "result type is not the type of the merged reduction");

    auto axesType = mlir::RankedTensorType::get(
        {static_cast<int64_t>(axes.size())}, rewriter.getI64Type());
    mlir::Value axesOperand = mlir::arith::ConstantOp::create(
        rewriter, outer.getLoc(), axesType,
        mlir::DenseIntElementsAttr::get(axesType,
                                        llvm::ArrayRef<int64_t>(axes)));
    rewriter.template replaceOpWithNewOp<OpTy>(
        outer, mlir::TypeRange{resultType}, outer.getCtx(), inner.getData(),
        axesOperand, outer.getOutput(), outer.getKeepdimsAttr(),
        outer.getNoopWithEmptyAxesAttr(), rewriter.getDenseI64ArrayAttr(axes));
    return mlir::success();
  }
};

} // namespace

void populateReduceChainFusionPattern(mlir::RewritePatternSet &patterns,
                                      mlir::PatternBenefit benefit) {
  mlir::MLIRContext *context = patterns.getContext();
  patterns.add<ReduceChainFusion<mlir::hip::ReduceSumOp>,
               ReduceChainFusion<mlir::hip::ReduceMeanOp>,
               ReduceChainFusion<mlir::hip::ReduceMaxOp>,
               ReduceChainFusion<mlir::hip::ReduceMinOp>>(context, benefit);
}

} // namespace fusion_transform
} // namespace hip
