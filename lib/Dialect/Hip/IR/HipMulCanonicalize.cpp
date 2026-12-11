/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===----------------------------------------------------------------------===//
// Recognize a mean written as ReduceSum(x) * (1 / N).
//
// Exporters write a mean over N elements as a sum followed by a multiply with
// the constant 1/N when the framework folded the division by the element
// count:
//
//   %s = hip.reduce_sum(%ctx) ins(%x, %axes : tensor<8x256x7x7xf16>,
//                                 tensor<2xi64>)
//                             outs(%e0 : tensor<8x256x1x1xf16>)
//        {reduced_axes = array<i64: 2, 3>}
//   %c = hip.constant {value = dense<0.0204081628> : tensor<f16>}   // 1 / 49
//   %y = hip.mul(%ctx) ins(%s, %c : tensor<8x256x1x1xf16>, tensor<f16>)
//                      outs(%e1 : tensor<8x256x1x1xf16>)
//
// That is two kernels. hip.reduce_mean computes the same value in one:
//
//   %y = hip.reduce_mean(%ctx) ins(%x, %axes : tensor<8x256x7x7xf16>,
//                                  tensor<2xi64>)
//                              outs(%e1 : tensor<8x256x1x1xf16>)
//        {reduced_axes = array<i64: 2, 3>}
//
// The pattern runs in the tensor domain, on the canonicalizer
// CompilerDriver.cpp schedules before the rocMLIR fusion, while the factor is
// still an inline constant. Once hip-externalize-constants has moved the factor
// out of the IR its value is not visible and the ops are left as they are.
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::hip;

namespace {

/// An inline constant: an `arith.constant`, or a `hip.constant` that still
/// holds its payload. The carrier has no folder, so m_Constant does not match
/// it.
DenseElementsAttr getInlineConstant(Value value) {
  DenseElementsAttr dense;
  if (matchPattern(value, m_Constant(&dense)))
    return dense;
  if (auto carrier = value.getDefiningOp<ConstantOp>())
    return dyn_cast_if_present<DenseElementsAttr>(carrier.getValueAttr());
  return {};
}

/// The one value every element of the constant float `value` has, or nullopt.
std::optional<APFloat> getUniformFloat(Value value) {
  DenseElementsAttr dense = getInlineConstant(value);
  if (!dense || dense.getNumElements() == 0 ||
      !isa<FloatType>(dense.getElementType()))
    return std::nullopt;
  if (dense.isSplat())
    return dense.getSplatValue<APFloat>();
  auto values = dense.getValues<APFloat>();
  APFloat first = *values.begin();
  if (!llvm::all_of(values, [&](const APFloat &element) {
        return element.bitwiseIsEqual(first);
      }))
    return std::nullopt;
  return first;
}

/// The number of elements `sum` adds into each output element, or nullopt when
/// the reduced axes or one of their extents is not known at compile time.
std::optional<int64_t> getReducedElementCount(ReduceSumOp sum) {
  auto dataType = dyn_cast<RankedTensorType>(sum.getData().getType());
  DenseI64ArrayAttr reducedAxes = sum.getReducedAxesAttr();
  // An empty `reduced_axes` reduces every axis or none, depending on
  // `noop_with_empty_axes`; neither form is handled here.
  if (!dataType || !reducedAxes || reducedAxes.empty())
    return std::nullopt;
  int64_t count = 1;
  for (int64_t axis : reducedAxes.asArrayRef()) {
    if (axis < 0 || axis >= dataType.getRank() || dataType.isDynamicDim(axis))
      return std::nullopt;
    count *= dataType.getDimSize(axis);
  }
  return count;
}

struct ScaledSumToReduceMean : public OpRewritePattern<MulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(MulOp mul,
                                PatternRewriter &rewriter) const override {
    if (mul->getNumResults() != 1)
      return rewriter.notifyMatchFailure(mul, "not in tensor form");
    // The multiply commutes: the sum is either operand.
    for (auto [sumValue, factor] : {std::pair(mul.getLhs(), mul.getRhs()),
                                    std::pair(mul.getRhs(), mul.getLhs())}) {
      auto sum = sumValue.getDefiningOp<ReduceSumOp>();
      if (!sum || !sumValue.hasOneUse() || sum.getCtx() != mul.getCtx())
        continue;
      // The factor broadcasts onto the sum, and hip.reduce_mean has an f16
      // and an f32 kernel.
      auto sumType = cast<RankedTensorType>(sumValue.getType());
      Type elementType = sumType.getElementType();
      if (mul->getResult(0).getType() != sumType ||
          !(elementType.isF16() || elementType.isF32()))
        continue;
      std::optional<int64_t> count = getReducedElementCount(sum);
      std::optional<APFloat> scale = getUniformFloat(factor);
      if (!count || *count <= 0 || !scale)
        continue;
      // 1 / N, rounded once to the element type, is what an exporter stores.
      APFloat reciprocal(1.0 / static_cast<double>(*count));
      bool losesInfo = false;
      reciprocal.convert(scale->getSemantics(), APFloat::rmNearestTiesToEven,
                         &losesInfo);
      if (!scale->bitwiseIsEqual(reciprocal))
        continue;

      rewriter.replaceOpWithNewOp<ReduceMeanOp>(
          mul, TypeRange{sumType}, mul.getCtx(), sum.getData(), sum.getAxes(),
          mul.getOutput(), sum.getKeepdimsAttr(),
          sum.getNoopWithEmptyAxesAttr(), sum.getReducedAxesAttr());
      return success();
    }
    return rewriter.notifyMatchFailure(mul, "not a sum scaled by 1 / N");
  }
};

} // namespace

void MulOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                        MLIRContext *context) {
  patterns.add<ScaledSumToReduceMean>(context);
}
