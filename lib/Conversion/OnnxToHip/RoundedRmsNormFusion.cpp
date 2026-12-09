/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- RoundedRmsNormFusion.cpp - Fold an explicitly widened RMS norm -----===//
//
// Before: a = cast<f32>(x); b = cast<f32>(x)     // possibly distinct ops
//         inv = 1 / sqrt(mean(a * a, axis=-1, keepdims=1) + eps)
//         y = cast<f16>(b * inv) * gain
// After:  y = hip.rms_norm(x, ones<f16>[width], eps) * gain
//
// Stop at the narrowing Cast: the existing norm kernel accumulates in f32
// and rounds on store. Giving it the actual gain would move that multiply
// across the observable f16 rounding boundary.
//===----------------------------------------------------------------------===//

#include "OnnxToHipUtils.h"
#include "ReduceConversionUtils.h"

#include <cmath>

namespace mlir::hip {
namespace {

Operation *producer(Value value, StringRef name, unsigned arity) {
  Operation *op = onnxProducer(value, name);
  return op && op->getNumResults() == 1 && op->getNumOperands() == arity
             ? op
             : nullptr;
}

std::optional<float> scalarF32(Value v) {
  auto dense = getConstantDense(v);
  if (!dense || dense.getType().getRank() != 0 ||
      !dense.getElementType().isF32() || v.getType() != dense.getType())
    return std::nullopt;
  return dense.getSplatValue<float>();
}

// A constant positive Reshape entry fixes this extent even if value_info
// still spells it '?'. Do not infer the width from the outer gain: a width
// of 1 would broadcast to any gain length.
int64_t rowWidth(Value x, RankedTensorType type) {
  int64_t rank = type.getRank(), axis = rank - 1;
  if (!type.isDynamicDim(axis))
    return type.getDimSize(axis);
  if (Operation *transpose = producer(x, "onnx.Transpose", 1)) {
    auto perm = transpose->getAttrOfType<ArrayAttr>("perm");
    if (!perm || static_cast<int64_t>(perm.size()) != rank)
      return 0;
    auto dim = dyn_cast<IntegerAttr>(perm[axis]);
    if (!dim || dim.getInt() < 0 || dim.getInt() >= rank)
      return 0;
    axis = dim.getInt();
    x = transpose->getOperand(0);
    auto src = dyn_cast<RankedTensorType>(x.getType());
    if (!src || src.getRank() != rank)
      return 0;
    if (!src.isDynamicDim(axis))
      return src.getDimSize(axis);
  }
  Operation *reshape = producer(x, "onnx.Reshape", 2);
  if (!reshape)
    return 0;
  auto shape = getConstantDense(reshape->getOperand(1));
  if (!shape || shape.getType().getRank() != 1 ||
      !shape.getElementType().isInteger(64) || shape.getNumElements() != rank)
    return 0;
  return shape.getValues<APInt>()[axis].getSExtValue();
}

bool reducesLastAxis(Operation *mean, int64_t rank, PatternRewriter &rewriter) {
  if (failed(checkReductionAttributes(mean, rewriter, "ReduceMean")))
    return false;
  if (auto keep = mean->getAttrOfType<IntegerAttr>("keepdims"))
    if (keep.getInt() != 1)
      return false;
  int64_t axis;
  auto axes = mean->getAttrOfType<ArrayAttr>("axes");
  if (mean->getNumOperands() == 2 &&
      !isa<NoneType>(mean->getOperand(1).getType())) {
    auto dense = getConstantDense(mean->getOperand(1));
    if (axes || !dense || dense.getType().getRank() != 1 ||
        !dense.getElementType().isInteger(64) || dense.getNumElements() != 1)
      return false;
    axis = dense.getSplatValue<APInt>().getSExtValue();
  } else {
    if (!axes || axes.size() != 1 || !isa<IntegerAttr>(axes[0]))
      return false;
    axis = cast<IntegerAttr>(axes[0]).getInt();
  }
  return axis == -1 || axis == rank - 1;
}

struct RoundedRmsNormFusion : RewritePattern {
  explicit RoundedRmsNormFusion(MLIRContext *ctx)
      : RewritePattern("onnx.Cast", /*benefit=*/1, ctx) {}

  LogicalResult matchAndRewrite(Operation *round,
                                PatternRewriter &rewriter) const override {
    if (round->getNumOperands() != 1 || round->getNumResults() != 1)
      return failure();
    auto out = dyn_cast<RankedTensorType>(round->getResult(0).getType());
    if (!out || out.getRank() < 1 || !out.getElementType().isF16())
      return failure();
    Operation *norm = producer(round->getOperand(0), "onnx.Mul", 2);
    if (!norm)
      return failure();
    auto fp32 = RankedTensorType::get(out.getShape(), rewriter.getF32Type());
    auto widened = [&](Value v) -> Operation * {
      Operation *op = producer(v, "onnx.Cast", 1);
      return op && v.getType() == fp32 && op->getOperand(0).getType() == out
                 ? op
                 : nullptr;
    };
    for (unsigned i : {0u, 1u}) {
      Operation *numerator = widened(norm->getOperand(i));
      Operation *div = producer(norm->getOperand(1 - i), "onnx.Div", 2);
      if (!numerator || !div || scalarF32(div->getOperand(0)) != 1.0f)
        continue;
      Operation *sqrt = producer(div->getOperand(1), "onnx.Sqrt", 1);
      Operation *add =
          sqrt ? producer(sqrt->getOperand(0), "onnx.Add", 2) : nullptr;
      if (!add)
        continue;
      unsigned e = onnxProducer(add->getOperand(0), "onnx.ReduceMean") ? 1 : 0;
      auto eps = scalarF32(add->getOperand(e));
      Operation *mean = onnxProducer(add->getOperand(1 - e), "onnx.ReduceMean");
      if (!eps || !std::isnormal(*eps) || *eps < 0 || !mean ||
          mean->getNumOperands() < 1 || mean->getNumOperands() > 2 ||
          mean->getNumResults() != 1 ||
          !reducesLastAxis(mean, out.getRank(), rewriter))
        continue;
      Value sq = mean->getOperand(0);
      Operation *square = producer(sq, "onnx.Pow", 2);
      if (square) {
        if (scalarF32(square->getOperand(1)) != 2.0f)
          continue;
      } else {
        square = producer(sq, "onnx.Mul", 2);
        if (!square || square->getOperand(0) != square->getOperand(1))
          continue;
      }
      Operation *base = widened(square->getOperand(0));
      Value x = numerator->getOperand(0);
      if (!base || base->getOperand(0) != x || sq.getType() != fp32 ||
          norm->getResult(0).getType() != fp32)
        continue;
      SmallVector<int64_t> reduced(out.getShape());
      reduced.back() = 1;
      Operation *rowOps[] = {mean, add, sqrt, div};
      if (!llvm::all_of(rowOps, [&](Operation *op) {
            auto t = dyn_cast<RankedTensorType>(op->getResult(0).getType());
            return t && t.getElementType().isF32() &&
                   isResultTypeCompatibleWithInferredShape(t, reduced);
          }))
        continue;
      // Do not duplicate a live partial reduction. A shared widening cast
      // may feed both legs, and a square Mul reads it twice.
      Operation *privateOps[] = {norm, div, sqrt, add, mean, square};
      if (!llvm::all_of(privateOps,
                        [](Operation *op) { return op->hasOneUse(); }) ||
          !llvm::all_of(base->getUsers(),
                        [&](Operation *user) {
                          return user == square ||
                                 (base == numerator && user == norm);
                        }) ||
          (base != numerator && !numerator->hasOneUse()))
        continue;
      int64_t width = rowWidth(x, out);
      auto ctx = getContextArg(round, rewriter);
      if (width <= 0 || failed(ctx))
        continue;
      auto loc = round->getLoc();
      auto vector = RankedTensorType::get({width}, out.getElementType());
      auto ones = hip::ConstantOp::create(
          rewriter, loc, vector,
          DenseElementsAttr::get(
              vector, rewriter.getFloatAttr(out.getElementType(), 1)));
      Value init = createEmptyTensor(rewriter, loc, out, x);
      auto rms = hip::RmsNormOp::create(
          rewriter, loc, *ctx, x, ones.getResult(), init,
          rewriter.getI64IntegerAttr(-1), rewriter.getF32FloatAttr(*eps),
          rewriter.getI64IntegerAttr(1));
      rewriter.replaceOp(round, rms->getResult(0));
      for (Operation *op : privateOps)
        rewriter.eraseOp(op);
      if (base != numerator)
        rewriter.eraseOp(numerator);
      rewriter.eraseOp(base);
      return success();
    }
    return failure();
  }
};

} // namespace

void populateRoundedRmsNormPatterns(RewritePatternSet &patterns,
                                    MLIRContext *ctx) {
  patterns.add<RoundedRmsNormFusion>(ctx);
}
} // namespace mlir::hip
