/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "ReduceConversionUtils.h"

#include <cmath>

namespace mlir::hip {
namespace {

// Match backwards from the gain multiply, so every node we remove (except
// the common widening cast) must have exactly one use.
Operation *singleUseProducer(Value v, StringRef name, unsigned arity) {
  Operation *op = onnxProducer(v, name);
  return op && op->getNumResults() == 1 && op->getNumOperands() == arity &&
                 v.hasOneUse()
             ? op
             : nullptr;
}

std::optional<float> scalarF32(Value v) {
  auto c = getConstantDense(v);
  if (!c || v.getType() != c.getType() || c.getType().getRank() != 0 ||
      !c.getElementType().isF32())
    return std::nullopt;
  return c.getSplatValue<float>();
}

bool keepsLastAxis(Operation *mean, int64_t rank, PatternRewriter &rewriter) {
  if (failed(checkReductionAttributes(mean, rewriter, "ReduceMean")))
    return false;
  if (auto keep = mean->getAttrOfType<IntegerAttr>("keepdims"))
    if (keep.getInt() != 1)
      return false;
  auto axes = mean->getAttrOfType<ArrayAttr>("axes");
  int64_t axis;
  if (mean->getNumOperands() == 2 &&
      !isa<NoneType>(mean->getOperand(1).getType())) {
    auto c = getConstantDense(mean->getOperand(1));
    if (axes || !c || c.getType().getRank() != 1 ||
        !c.getElementType().isInteger(64) || c.getNumElements() != 1)
      return false;
    axis = c.getSplatValue<APInt>().getSExtValue();
  } else {
    if (!axes || axes.size() != 1 || !isa<IntegerAttr>(axes[0]))
      return false;
    axis = cast<IntegerAttr>(axes[0]).getInt();
  }
  return axis == -1 || axis == rank - 1;
}

// f32(x) / sqrt(mean(square(f32(x)), -1, keepdims=1) + eps)
//     -> cast to f16 -> multiply by a shared f16[64] gain.
struct RoundedRmsNormFusion : RewritePattern {
  explicit RoundedRmsNormFusion(MLIRContext *ctx)
      : RewritePattern("onnx.Mul", /*benefit=*/1, ctx) {}

  LogicalResult matchAndRewrite(Operation *mul,
                                PatternRewriter &rewriter) const override {
    if (mul->getNumOperands() != 2 || mul->getNumResults() != 1)
      return failure();
    auto out = dyn_cast<RankedTensorType>(mul->getResult(0).getType());
    if (!out || !out.getElementType().isF16() || out.getRank() == 0 ||
        out.getShape().back() != 64)
      return failure();
    auto wideType =
        RankedTensorType::get(out.getShape(), rewriter.getF32Type());
    auto rowType = reducedType(wideType, {out.getRank() - 1}, /*keepdims=*/1);
    for (unsigned i : {0u, 1u}) {
      Value gain = mul->getOperand(1 - i);
      Value rounded = mul->getOperand(i);
      auto *round = singleUseProducer(rounded, "onnx.Cast", 1);
      auto gainType = dyn_cast<RankedTensorType>(gain.getType());
      if (!round || rounded.getType() != out || !gainType ||
          gainType.getEncoding() || !gainType.getElementType().isF16() ||
          gainType.getRank() == 0 || gainType.getRank() > out.getRank() ||
          gainType.getShape().back() != 64 ||
          !llvm::all_of(gainType.getShape().drop_back(),
                        [](int64_t dim) { return dim == 1; }))
        continue;
      auto *div = singleUseProducer(round->getOperand(0), "onnx.Div", 2);
      if (!div || div->getResult(0).getType() != wideType)
        continue;
      Value wide = div->getOperand(0);
      auto *cast = onnxProducer(wide, "onnx.Cast");
      if (!cast || cast->getNumOperands() != 1 || cast->getNumResults() != 1 ||
          wide.getType() != wideType || cast->getOperand(0).getType() != out)
        continue;
      auto *sqrt = singleUseProducer(div->getOperand(1), "onnx.Sqrt", 1);
      auto *add = sqrt ? singleUseProducer(sqrt->getOperand(0), "onnx.Add", 2)
                       : nullptr;
      if (!add || sqrt->getResult(0).getType() != rowType ||
          add->getResult(0).getType() != rowType)
        continue;
      unsigned e = onnxProducer(add->getOperand(0), "onnx.ReduceMean") ? 1 : 0;
      auto eps = scalarF32(add->getOperand(e));
      Value meanValue = add->getOperand(1 - e);
      auto *mean = onnxProducer(meanValue, "onnx.ReduceMean");
      if (!eps || !std::isfinite(*eps) || *eps <= 0 || !mean ||
          !meanValue.hasOneUse() || meanValue.getType() != rowType ||
          mean->getNumResults() != 1 || mean->getNumOperands() < 1 ||
          mean->getNumOperands() > 2 ||
          !keepsLastAxis(mean, out.getRank(), rewriter))
        continue;
      Value squareValue = mean->getOperand(0);
      if (squareValue.getType() != wideType)
        continue;
      // PowDecomposition can already have replaced Pow(x, 2) with Mul(x,x).
      auto *square = singleUseProducer(squareValue, "onnx.Pow", 2);
      if (square) {
        if (scalarF32(square->getOperand(1)) != 2.0f)
          continue;
      } else {
        square = singleUseProducer(squareValue, "onnx.Mul", 2);
        if (!square || square->getOperand(1) != wide)
          continue;
      }
      if (square->getOperand(0) != wide ||
          !llvm::all_of(wide.getUsers(), [&](Operation *op) {
            return op == div || op == square;
          }))
        continue;

      auto ctx = getContextArg(mul, rewriter);
      if (failed(ctx))
        return failure();
      // [1, ..., 1, 64] indexes exactly the same gain as [64] for every
      // row. Drop only the broadcast axes with a view, even for an SSA gain.
      if (gainType.getRank() > 1) {
        SmallVector<ReassociationIndices> groups = {
            llvm::to_vector(llvm::seq(gainType.getRank()))};
        gain = tensor::CollapseShapeOp::create(rewriter, mul->getLoc(), gain,
                                               groups);
      }
      Value x = cast->getOperand(0);
      Value init = createEmptyTensor(rewriter, mul->getLoc(), out, x);
      rewriter.replaceOpWithNewOp<RoundedRmsNormOp>(
          mul, *ctx, x, gain, Value{}, init, rewriter.getF32FloatAttr(*eps));
      for (Operation *op : {round, div, sqrt, add, mean, square, cast})
        rewriter.eraseOp(op);
      return success();
    }
    return failure();
  }
};

// Do not evaluate this expression on the host. Pass its actual device tensor
// to the kernel so casts, sqrt and division keep their backend semantics.
bool isConstantScalarExpr(Value v, unsigned depth = 0) {
  auto ty = dyn_cast<RankedTensorType>(v.getType());
  if (!ty || ty.getEncoding() || !ty.hasStaticShape() ||
      ty.getNumElements() != 1 || depth > 8)
    return false;
  if (auto c = getConstantDense(v))
    return c.getType() == ty;
  Operation *op = v.getDefiningOp();
  if (!op || op->getNumResults() != 1)
    return false;
  StringRef name = op->getName().getStringRef();
  if (name == "onnx.Unsqueeze" && op->getNumOperands() == 2 &&
      getConstantDense(op->getOperand(1)))
    return isConstantScalarExpr(op->getOperand(0), depth + 1);
  if ((name == "onnx.Sqrt" || name == "onnx.Cast" ||
       name == "onnx.Transpose") &&
      op->getNumOperands() == 1)
    return isConstantScalarExpr(op->getOperand(0), depth + 1);
  return name == "onnx.Div" && op->getNumOperands() == 2 &&
         isConstantScalarExpr(op->getOperand(0), depth + 1) &&
         isConstantScalarExpr(op->getOperand(1), depth + 1);
}

// A uniform multiply distributes over concatenation without changing row
// order. Update all leaves atomically; a shared result or unrecognized input
// leaves the whole multiply in place, including the other concat branches.
struct RoundedRmsPostScale : RewritePattern {
  explicit RoundedRmsPostScale(MLIRContext *ctx)
      : RewritePattern("onnx.Mul", /*benefit=*/1, ctx) {}

  LogicalResult matchAndRewrite(Operation *mul,
                                PatternRewriter &rewriter) const override {
    if (mul->getNumOperands() != 2 || mul->getNumResults() != 1 ||
        !mul->getResult(0).hasOneUse())
      return failure();
    auto out = dyn_cast<RankedTensorType>(mul->getResult(0).getType());
    if (!out || out.getEncoding() || !out.hasStaticShape() ||
        !out.getElementType().isF16() || !out.getRank() ||
        out.getShape().back() != 64)
      return failure();
    for (unsigned i : {0u, 1u}) {
      Value data = mul->getOperand(i), scale = mul->getOperand(1 - i);
      auto ty = dyn_cast<RankedTensorType>(scale.getType());
      if (data.getType() != out || !data.hasOneUse() || !ty ||
          !ty.getElementType().isF16() || ty.getRank() > out.getRank() ||
          !isConstantScalarExpr(scale))
        continue;
      SmallVector<Value> leaves{data};
      if (Operation *cat = onnxProducer(data, "onnx.Concat")) {
        auto axis = cat->getAttrOfType<IntegerAttr>("axis");
        if (!axis || cat->getNumOperands() < 2 ||
            axis.getInt() < -out.getRank() || axis.getInt() >= out.getRank() ||
            axis.getInt() == -1 || axis.getInt() == out.getRank() - 1)
          continue;
        leaves.assign(cat->operand_begin(), cat->operand_end());
      }
      if (!llvm::all_of(leaves, [&](Value v) {
            auto rms = v.getDefiningOp<RoundedRmsNormOp>();
            auto leafTy = dyn_cast<RankedTensorType>(v.getType());
            return rms && !rms.getPostScale() && v.hasOneUse() && leafTy &&
                   !leafTy.getEncoding() && leafTy.hasStaticShape() &&
                   scale.getDefiningOp()->getBlock() == rms->getBlock() &&
                   scale.getDefiningOp()->isBeforeInBlock(rms);
          }))
        continue;
      for (Value v : leaves) {
        auto rms = v.getDefiningOp<RoundedRmsNormOp>();
        rewriter.modifyOpInPlace(
            rms, [&] { rms.getPostScaleMutable().assign(scale); });
      }
      rewriter.replaceOp(mul, data);
      return success();
    }
    return failure();
  }
};

} // namespace

void populateRoundedRmsNormFusionPatterns(RewritePatternSet &patterns,
                                          MLIRContext *ctx) {
  patterns.add<RoundedRmsNormFusion, RoundedRmsPostScale>(ctx);
}
} // namespace mlir::hip
