/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- mul_reduce_sum_count_fusion.cpp - masked sum and count in one pass -===//
//
//   Before (the reshapes between the ops are views of one memory order):
//     %m   = hip.mul(%x, %w)            x [6,128,200,1600], w [6,1,200,1600]
//     %ab  = hip.abs(%m)
//     %lt  = hip.less(%zero, %ab)       ui8 mask
//     %c   = hip.cast(%lt)              f32
//     %y   = hip.mul(%m, %c)
//     %num = hip.reduce_sum(%y)  {reduced_axes = [1]}     over [1,6,128,...]
//     %den = hip.reduce_sum(%c)  {reduced_axes = [1]}
//   After:
//     %s, %n = hip.mul_reduce_sum_count(%ctx) ins(%w, %x) outs(%e0, %e1)
//                  {reduced_axes = [0]}                    [128,200,1600]
//     %num = reshape(%s)    %den = reshape(%n)
//
// The mask is 1 where the product has a magnitude above zero. Multiplying the
// product by it gives the product back, so the first sum is a sum of products
// and the second counts the non-zero ones; both come out of one pass over x.
//
// The reduction runs over one axis. It is found in the shape of the product
// as the axis with the same extent and the same extent in front of it, so the
// reshapes that the reduction sits behind do not matter.
//
//===----------------------------------------------------------------------===//

#include "mul_reduce_sum_count_fusion.hpp"

#include "fusion_utils.hpp"
#include "mul_reduce_sum_fusion.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include <optional>

namespace hip {
namespace fusion_transform {
namespace {

bool isView(mlir::Operation *op) {
  return mlir::isa_and_present<mlir::tensor::ExpandShapeOp,
                               mlir::tensor::CollapseShapeOp>(op);
}

/// `value` without the reshapes that produce it; each is appended to `views`.
mlir::Value stripViews(mlir::Value value,
                       llvm::SmallVectorImpl<mlir::Operation *> &views) {
  while (mlir::Operation *def = value.getDefiningOp()) {
    if (!isView(def))
      break;
    views.push_back(def);
    value = def->getOperand(0);
  }
  return value;
}

/// The ops that read `value` or a reshape of it, past the reshapes (which are
/// appended to `views`).
void terminalUsers(mlir::Value value,
                   llvm::SmallVectorImpl<mlir::Operation *> &views,
                   llvm::SmallVectorImpl<mlir::Operation *> &terminals) {
  for (mlir::OpOperand &use : value.getUses()) {
    mlir::Operation *user = use.getOwner();
    if (isView(user)) {
      views.push_back(user);
      terminalUsers(user->getResult(0), views, terminals);
    } else {
      terminals.push_back(user);
    }
  }
}

/// True when `terminals` is exactly `expected`, each once, in any order.
bool isExactly(llvm::ArrayRef<mlir::Operation *> terminals,
               llvm::ArrayRef<mlir::Operation *> expected) {
  return terminals.size() == expected.size() &&
         llvm::all_of(expected, [&](mlir::Operation *op) {
           return llvm::count(terminals, op) == 1;
         });
}

/// `value` in memory order as a tensor of `type`: itself, one expansion or
/// collapse when the shapes refine one another, else a collapse to one axis
/// followed by an expansion.
mlir::Value reshapeTo(mlir::PatternRewriter &rewriter, mlir::Value value,
                      mlir::RankedTensorType type) {
  auto source = mlir::cast<mlir::RankedTensorType>(value.getType());
  if (source == type)
    return value;
  mlir::Location loc = value.getLoc();
  if (std::optional<llvm::SmallVector<mlir::ReassociationIndices>> groups =
          mlir::getReassociationIndicesForReshape(source, type)) {
    if (source.getRank() > type.getRank())
      return mlir::tensor::CollapseShapeOp::create(rewriter, loc, type, value,
                                                   *groups);
    return mlir::tensor::ExpandShapeOp::create(rewriter, loc, type, value,
                                               *groups);
  }
  mlir::ReassociationIndices sourceAxes, typeAxes;
  for (int64_t d : llvm::seq<int64_t>(source.getRank()))
    sourceAxes.push_back(d);
  for (int64_t d : llvm::seq<int64_t>(type.getRank()))
    typeAxes.push_back(d);
  value = mlir::tensor::CollapseShapeOp::create(
      rewriter, loc,
      mlir::RankedTensorType::get({source.getNumElements()},
                                  source.getElementType()),
      value, llvm::SmallVector<mlir::ReassociationIndices>{sourceAxes});
  return mlir::tensor::ExpandShapeOp::create(
      rewriter, loc, type, value,
      llvm::SmallVector<mlir::ReassociationIndices>{typeAxes});
}

struct MulReduceSumCountFusion
    : public mlir::OpRewritePattern<mlir::hip::ReduceSumOp> {
  using OpRewritePattern::OpRewritePattern;
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MulReduceSumCountFusion)

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::ReduceSumOp den,
                  mlir::PatternRewriter &rewriter) const override {
    if (den->getNumResults() != 1 || !den.getReducedAxesAttr() ||
        den.getReducedAxes()->size() != 1)
      return rewriter.notifyMatchFailure(den, "not one static axis");

    // The mask, from the sum that counts it back to the product.
    llvm::SmallVector<mlir::Operation *> views;
    auto cast =
        stripViews(den.getData(), views).getDefiningOp<mlir::hip::CastOp>();
    if (!cast)
      return rewriter.notifyMatchFailure(den, "data is not a cast");
    auto less =
        stripViews(cast.getInput(), views).getDefiningOp<mlir::hip::LessOp>();
    if (!less)
      return rewriter.notifyMatchFailure(den, "cast does not read a compare");
    std::optional<double> zero = getScalarFloatConstant(less.getLhs());
    auto abs =
        stripViews(less.getRhs(), views).getDefiningOp<mlir::hip::AbsOp>();
    if (!zero || *zero != 0.0 || !abs)
      return rewriter.notifyMatchFailure(den, "mask is not 0 < abs(...)");
    auto mul = stripViews(abs.getX(), views).getDefiningOp<mlir::hip::MulOp>();
    if (!mul || mul.getLhs() == mul.getRhs() || mul.getCtx() != den.getCtx() ||
        cast.getCtx() != den.getCtx() || less.getCtx() != den.getCtx() ||
        abs.getCtx() != den.getCtx())
      return rewriter.notifyMatchFailure(den, "mask is not of a hip.mul");

    // The masked product, which the product's other reader must be, and the
    // sum over it.
    llvm::SmallVector<mlir::Operation *> castViews, castTerminals;
    terminalUsers(cast->getResult(0), castViews, castTerminals);
    mlir::hip::MulOp masked;
    for (mlir::Operation *user : castTerminals)
      if (auto candidate = mlir::dyn_cast<mlir::hip::MulOp>(user))
        masked = candidate;
    if (!masked || masked.getCtx() != den.getCtx())
      return rewriter.notifyMatchFailure(den, "the mask is not multiplied in");
    llvm::SmallVector<mlir::Operation *> maskedViews;
    auto readsOnly = [&](mlir::Value operand, mlir::Operation *def) {
      return stripViews(operand, maskedViews).getDefiningOp() == def;
    };
    if (!((readsOnly(masked.getLhs(), mul) &&
           readsOnly(masked.getRhs(), cast)) ||
          (readsOnly(masked.getRhs(), mul) &&
           readsOnly(masked.getLhs(), cast))))
      return rewriter.notifyMatchFailure(
          den, "the masked product is not the product times the mask");
    llvm::SmallVector<mlir::Operation *> maskedOutViews, maskedOutTerminals;
    terminalUsers(masked->getResult(0), maskedOutViews, maskedOutTerminals);
    if (maskedOutTerminals.size() != 1)
      return rewriter.notifyMatchFailure(den,
                                         "masked product has other readers");
    auto num = mlir::dyn_cast<mlir::hip::ReduceSumOp>(maskedOutTerminals[0]);
    if (!num || num.getCtx() != den.getCtx() || !num.getReducedAxesAttr() ||
        *num.getReducedAxes() != *den.getReducedAxes() ||
        num.getData().getType() != den.getData().getType() ||
        num->getResult(0).getType() != den->getResult(0).getType())
      return rewriter.notifyMatchFailure(
          den, "the masked product is not summed as the mask is");

    // Nothing outside the chain reads the product or the mask.
    llvm::SmallVector<mlir::Operation *> productViews, productTerminals;
    terminalUsers(mul->getResult(0), productViews, productTerminals);
    if (!isExactly(productTerminals,
                   {abs.getOperation(), masked.getOperation()}))
      return rewriter.notifyMatchFailure(den, "the product has other readers");
    llvm::SmallVector<mlir::Operation *> absViews, absTerminals, lessViews,
        lessTerminals;
    terminalUsers(abs->getResult(0), absViews, absTerminals);
    terminalUsers(less->getResult(0), lessViews, lessTerminals);
    if (!isExactly(absTerminals, {less.getOperation()}) ||
        !isExactly(lessTerminals, {cast.getOperation()}) ||
        !isExactly(castTerminals, {den.getOperation(), masked.getOperation()}))
      return rewriter.notifyMatchFailure(den, "the chain has other readers");

    // The product's own shape, and the reduced axis in it.
    auto productType =
        mlir::dyn_cast<mlir::RankedTensorType>(mul->getResult(0).getType());
    auto reducedType =
        mlir::dyn_cast<mlir::RankedTensorType>(den.getData().getType());
    auto resultType =
        mlir::dyn_cast<mlir::RankedTensorType>(den->getResult(0).getType());
    auto maskType =
        mlir::dyn_cast<mlir::RankedTensorType>(cast->getResult(0).getType());
    if (!productType || !reducedType || !resultType || !maskType ||
        !productType.hasStaticShape() || !reducedType.hasStaticShape() ||
        !resultType.hasStaticShape() ||
        !(productType.getElementType().isF16() ||
          productType.getElementType().isF32()) ||
        maskType.getElementType() != productType.getElementType() ||
        resultType.getElementType() != productType.getElementType() ||
        reducedType.getNumElements() != productType.getNumElements())
      return rewriter.notifyMatchFailure(den, "need static f16 or f32 tensors");
    const int64_t axis = den.getReducedAxes()->front();
    if (axis < 0 || axis >= reducedType.getRank())
      return rewriter.notifyMatchFailure(den, "axis out of range");
    int64_t outer = 1;
    for (int64_t d : llvm::seq<int64_t>(axis))
      outer *= reducedType.getDimSize(d);
    const int64_t reduce = reducedType.getDimSize(axis);
    std::optional<int64_t> productAxis;
    int64_t front = 1;
    for (int64_t d : llvm::seq<int64_t>(productType.getRank())) {
      if (front == outer && productType.getDimSize(d) == reduce) {
        productAxis = d;
        break;
      }
      front *= productType.getDimSize(d);
    }
    if (!productAxis)
      return rewriter.notifyMatchFailure(den, "axis not found in the product");

    // x is the operand with the shape of the product, the weights the other.
    mlir::Value x = mul.getLhs(), w = mul.getRhs();
    if (x.getType() != productType)
      std::swap(x, w);
    auto weightsType = mlir::dyn_cast<mlir::RankedTensorType>(w.getType());
    if (x.getType() != productType || !weightsType ||
        weightsType.getRank() != productType.getRank() ||
        weightsType.getElementType() != productType.getElementType() ||
        !weightsType.hasStaticShape() ||
        !isMulReduceSumLayout(productType.getShape(), weightsType.getShape(),
                              *productAxis, 1))
      return rewriter.notifyMatchFailure(mul, "layout not handled by kernel");

    llvm::SmallVector<int64_t> sumShape;
    for (int64_t d : llvm::seq<int64_t>(productType.getRank()))
      if (d != *productAxis)
        sumShape.push_back(productType.getDimSize(d));
    auto sumType =
        mlir::RankedTensorType::get(sumShape, productType.getElementType());
    mlir::Value sumInit = mlir::tensor::EmptyOp::create(
        rewriter, den.getLoc(), sumShape, sumType.getElementType());
    mlir::Value countInit = mlir::tensor::EmptyOp::create(
        rewriter, den.getLoc(), sumShape, sumType.getElementType());
    llvm::SmallVector<mlir::Type, 2> fusedTypes = {sumType, sumType};
    auto fused = mlir::hip::MulReduceSumCountOp::create(
        rewriter, den.getLoc(), fusedTypes, den.getCtx(), w, x, sumInit,
        countInit, rewriter.getDenseI64ArrayAttr({*productAxis}));
    mlir::Value sum = reshapeTo(rewriter, fused.getResult(0), resultType);
    mlir::Value count = reshapeTo(rewriter, fused.getResult(1), resultType);

    // Drop the chain, readers first.
    mlir::Operation *numInit = num.getOutput().getDefiningOp();
    mlir::Operation *denInit = den.getOutput().getDefiningOp();
    rewriter.replaceOp(num, sum);
    rewriter.replaceOp(den, count);
    llvm::SmallVector<mlir::Operation *> dead;
    for (auto *group : {&maskedOutViews, &views, &castViews, &maskedViews,
                        &productViews, &absViews, &lessViews})
      llvm::append_range(dead, *group);
    dead.push_back(masked);
    dead.push_back(cast);
    dead.push_back(less);
    dead.push_back(abs);
    dead.push_back(mul);
    // A view can be on two of the lists; each op is erased once.
    llvm::SmallPtrSet<mlir::Operation *, 16> seen;
    bool progress = true;
    while (progress) {
      progress = false;
      for (mlir::Operation *op : dead) {
        if (!seen.contains(op) && op->use_empty()) {
          for (mlir::Value operand : op->getOperands())
            if (mlir::Operation *def = operand.getDefiningOp())
              if (mlir::isa<mlir::tensor::EmptyOp>(def))
                dead.push_back(def);
          seen.insert(op);
          rewriter.eraseOp(op);
          progress = true;
          break;
        }
      }
    }
    for (mlir::Operation *init : {numInit, denInit})
      if (init && !seen.contains(init) && mlir::isOpTriviallyDead(init))
        rewriter.eraseOp(init);
    return mlir::success();
  }
};

} // namespace

void populateMulReduceSumCountFusionPattern(mlir::RewritePatternSet &patterns,
                                            mlir::PatternBenefit benefit) {
  patterns.add<MulReduceSumCountFusion>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip
