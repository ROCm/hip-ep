/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/Dialect/Traits.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Support/LLVM.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

namespace mlir::hip {
#define GEN_PASS_DEF_FUSEREDUCEOFPRODUCTPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

/// A hip.mul whose only reader is a hip.reduce_sum or hip.reduce_mean writes
/// the product tensor for the reduction to read back:
///
///   %p = hip.mul(%ctx) ins(%a, %b : tensor<1x2x32x32x32xf32>,
///                          tensor<1x2x1x32x32xf32>) ...
///   %y = hip.reduce_sum(%ctx) ins(%p, %axes : ...) outs(...)
///          {keepdims = 0, reduced_axes = array<i64: 1>}
///
/// hip.reduce_product reads %a and %b and writes %y in one kernel:
///
///   %y = hip.reduce_product(%ctx) ins(%a, %b : ...) outs(...)
///          {reduced_axes = array<i64: 1>, keepdims = 0, mean = 0}
///
/// A square (hip.mul(%x, %x), which is also what ReduceSumSquare and a
/// constant Pow(x, 2) convert to) is the same op with one value twice. A
/// product of rank above 4 arrives packed (collapse_shape of both operands,
/// hip.mul, expand_shape); the operands in front of the pack are taken.
template <typename ReduceOpTy>
struct FuseReduceOfProduct : public OpRewritePattern<ReduceOpTy> {
  FuseReduceOfProduct(MLIRContext *context, bool mean)
      : OpRewritePattern<ReduceOpTy>(context), mean(mean) {}

  LogicalResult matchAndRewrite(ReduceOpTy reduce,
                                PatternRewriter &rewriter) const override {
    // The product, or the product in the pack the conversion gives a tensor
    // of rank above 4: both operands collapsed to rank 4, multiplied, and the
    // result expanded back. The pack merges the same dimensions on all three,
    // so the operands in front of it broadcast to the expanded product.
    Value product = reduce.getData();
    auto unpack = product.template getDefiningOp<tensor::ExpandShapeOp>();
    if (unpack && unpack->hasOneUse())
      product = unpack.getSrc();
    else
      unpack = {};
    auto mul = product.template getDefiningOp<MulOp>();
    if (!mul || !mul->getResult(0).hasOneUse() ||
        mul.getCtx() != reduce.getCtx() || reduce->getNumResults() != 1)
      return rewriter.notifyMatchFailure(reduce, "not a single-use product");
    Value lhs = mul.getLhs();
    Value rhs = mul.getRhs();
    // Sqrt(ReduceSum(x * x)) is hip.reduce_l2, one kernel, which the
    // canonicalization of hip.sqrt recognizes after this pass.
    if (!mean && lhs == rhs && reduce->getResult(0).hasOneUse() &&
        isa<SqrtOp>(*reduce->getResult(0).getUsers().begin()))
      return rewriter.notifyMatchFailure(reduce,
                                         "the square sum of an L2 norm");
    if (unpack) {
      auto packLhs = lhs.template getDefiningOp<tensor::CollapseShapeOp>();
      auto packRhs = rhs.template getDefiningOp<tensor::CollapseShapeOp>();
      if (!packLhs || !packRhs ||
          packLhs.getReassociationIndices() !=
              unpack.getReassociationIndices() ||
          packRhs.getReassociationIndices() != unpack.getReassociationIndices())
        return rewriter.notifyMatchFailure(reduce, "not the rank pack");
      lhs = packLhs.getSrc();
      rhs = packRhs.getSrc();
    }

    auto lhsType = dyn_cast<RankedTensorType>(lhs.getType());
    auto rhsType = dyn_cast<RankedTensorType>(rhs.getType());
    auto productType = dyn_cast<RankedTensorType>(reduce.getData().getType());
    auto resultType =
        dyn_cast<RankedTensorType>(reduce->getResult(0).getType());
    if (!lhsType || !rhsType || !productType || !resultType ||
        !lhsType.hasStaticShape() || !rhsType.hasStaticShape() ||
        !productType.hasStaticShape() || !resultType.hasStaticShape())
      return rewriter.notifyMatchFailure(reduce, "shapes are not static");
    // The kernel takes operands of up to eight axes (a product behind the
    // rank pack can have more), and writes nothing for an empty slice.
    constexpr int64_t kMaxRank = 8;
    if (lhsType.getRank() > kMaxRank || rhsType.getRank() > kMaxRank ||
        productType.getRank() > kMaxRank)
      return rewriter.notifyMatchFailure(reduce, "more axes than the kernel");
    if (productType.getNumElements() == 0)
      return rewriter.notifyMatchFailure(reduce, "empty product");
    Type elementType = productType.getElementType();
    if ((!elementType.isF16() && !elementType.isF32()) ||
        lhsType.getElementType() != elementType ||
        rhsType.getElementType() != elementType ||
        resultType.getElementType() != elementType)
      return rewriter.notifyMatchFailure(reduce, "not one f16 / f32 type");

    // The axes the conversion resolved: one run of adjacent axes, which is
    // also what the reduce kernels take.
    DenseI64ArrayAttr reducedAxes = reduce.getReducedAxesAttr();
    if (!reducedAxes || reducedAxes.empty())
      return rewriter.notifyMatchFailure(reduce, "axes are not constant");
    SmallVector<int64_t> axes(reducedAxes.asArrayRef());
    llvm::sort(axes);
    int64_t rank = productType.getRank();
    for (auto [index, axis] : llvm::enumerate(axes))
      if (axis < 0 || axis >= rank ||
          axis != axes.front() + static_cast<int64_t>(index))
        return rewriter.notifyMatchFailure(reduce, "axes are not one run");

    // The kernel steps each operand along the reduced run with one stride:
    // the operand either has the product's extents there or is broadcast
    // along all of it.
    SmallVector<int64_t> shape;
    if (!OpTrait::util::getBroadcastedShape(lhsType.getShape(),
                                            rhsType.getShape(), shape) ||
        ArrayRef<int64_t>(shape) != productType.getShape())
      return rewriter.notifyMatchFailure(reduce, "unexpected product shape");
    for (RankedTensorType type : {lhsType, rhsType}) {
      int64_t lead = rank - type.getRank();
      bool full = true, unit = true;
      for (int64_t axis : axes) {
        int64_t extent = axis < lead ? 1 : type.getDimSize(axis - lead);
        full &= extent == shape[axis];
        unit &= extent == 1;
      }
      if (!full && !unit)
        return rewriter.notifyMatchFailure(
            reduce, "an operand is partly broadcast along the axes");
    }

    auto fused = ReduceProductOp::create(
        rewriter, reduce.getLoc(), TypeRange{resultType}, reduce.getCtx(), lhs,
        rhs, reduce.getOutput(), rewriter.getDenseI64ArrayAttr(axes),
        rewriter.getI64IntegerAttr(reduce.getKeepdims()),
        rewriter.getI64IntegerAttr(mean ? 1 : 0));
    rewriter.replaceOp(reduce, fused->getResults());
    // The product and its pack are dead now; the packs of the operands go
    // with them unless something else reads them.
    SmallVector<Operation *, 4> dead;
    if (unpack)
      dead.push_back(unpack);
    dead.push_back(mul);
    for (Value operand : {mul.getLhs(), mul.getRhs()})
      if (unpack && !llvm::is_contained(dead, operand.getDefiningOp()))
        dead.push_back(operand.getDefiningOp());
    for (Operation *op : dead)
      if (op->use_empty())
        rewriter.eraseOp(op);
    return success();
  }

  bool mean;
};

struct FuseReduceOfProductPass
    : public impl::FuseReduceOfProductPassBase<FuseReduceOfProductPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<FuseReduceOfProduct<ReduceSumOp>>(&getContext(),
                                                   /*mean=*/false);
    patterns.add<FuseReduceOfProduct<ReduceMeanOp>>(&getContext(),
                                                    /*mean=*/true);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::hip
