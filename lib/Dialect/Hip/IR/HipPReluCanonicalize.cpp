/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===----------------------------------------------------------------------===//
// Turn a PRelu with one slope for every element into a LeakyRelu.
//
// PRelu multiplies the negative elements by a slope tensor, LeakyRelu by a
// scalar attribute. When every element of a constant slope is the same value,
// the two compute the same result:
//
//   %slope = hip.constant {value = dense<2.500000e-01> : tensor<1x64x1x1xf32>}
//   %y = hip.prelu(%ctx) ins(%x, %slope : tensor<1x64x56x56xf32>,
//                            tensor<1x64x1x1xf32>)
//                        outs(%e : tensor<1x64x56x56xf32>)
//
// becomes
//
//   %y = hip.leaky_relu(%ctx) ins(%x : tensor<1x64x56x56xf32>)
//                             outs(%e : tensor<1x64x56x56xf32>)
//        {alpha = 2.500000e-01 : f64}
//
// hip.leaky_relu takes no slope operand, so it reads one tensor less, and it
// is a pointwise op of one input, which the rocMLIR fusion can take into the
// kernel of the convolution that produces %x; hip.prelu is not on that list.
// Exporters emit the uniform slope when a PReLU module is created with a
// single parameter and broadcast per channel, or was never trained per
// channel.
//
// A PRelu behind a convolution that the rocMLIR tuning can run with split-K
// stays a PRelu: as a LeakyRelu it would become the epilogue of that kernel,
// which then cannot use split-K (see isProducedBySplitKConv).
//
// The pattern runs in the tensor domain, on the canonicalizer
// CompilerDriver.cpp schedules before the rocMLIR fusion, while the slope is
// still an inline constant. Once hip-externalize-constants has moved the slope
// out of the IR its values are not visible and the op is left as it is.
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

/// The one value every element of the constant float `slope` has, or nullopt.
std::optional<APFloat> getUniformSlope(Value slope) {
  DenseElementsAttr dense = getInlineConstant(slope);
  if (!dense || dense.getNumElements() == 0 ||
      !isa<FloatType>(dense.getElementType()))
    return std::nullopt;
  if (dense.isSplat())
    return dense.getSplatValue<APFloat>();
  auto values = dense.getValues<APFloat>();
  APFloat first = *values.begin();
  if (!llvm::all_of(values, [&](const APFloat &value) {
        return value.bitwiseIsEqual(first);
      }))
    return std::nullopt;
  return first;
}

/// Whether `value` is the result of a convolution that the rocMLIR tuning can
/// run with split-K: each filter reads at least 256 inputs and the result has
/// at most 256 elements per input read. Split-K needs a linear epilogue, so
/// such a convolution is faster with the activation left out of its kernel
/// (f32 3x3 256 -> 256 at 14x14 on gfx1151: 0.090 ms with the activation as
/// its own kernel, 0.117 ms with a LeakyRelu epilogue). A PRelu stays out of
/// the kernel; a LeakyRelu would be taken into it. The limits are those of
/// keepsPReluOutOfEpilogue in the rocMLIR fusion (RocMlirFusionPredicates.h).
bool isProducedBySplitKConv(Value value) {
  auto conv = value.getDefiningOp<ConvOp>();
  if (!conv)
    return false;
  auto weights = dyn_cast<ShapedType>(conv.getWeights().getType());
  auto result = dyn_cast<ShapedType>(value.getType());
  if (!weights || !weights.hasStaticShape() || weights.getRank() < 3 ||
      !result || !result.hasStaticShape())
    return false;
  int64_t depth = 1;
  for (int64_t extent : weights.getShape().drop_front())
    depth *= extent;
  int64_t group = std::max<int64_t>(static_cast<int64_t>(conv.getGroup()), 1);
  return depth >= 256 && result.getNumElements() / group <= 256 * depth;
}

struct UniformSlopePReluToLeakyRelu : public OpRewritePattern<PReluOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(PReluOp prelu,
                                PatternRewriter &rewriter) const override {
    auto inputType = dyn_cast<RankedTensorType>(prelu.getX().getType());
    auto slopeType = dyn_cast<RankedTensorType>(prelu.getSlope().getType());
    // The slope broadcasts onto x, so the result has the type of x. The slope
    // is stored in the element type of x, which makes `alpha` exact: the
    // LeakyRelu kernel converts the f64 attribute back to that type.
    if (!inputType || !slopeType || prelu->getNumResults() != 1 ||
        prelu->getResult(0).getType() != inputType ||
        slopeType.getElementType() != inputType.getElementType())
      return rewriter.notifyMatchFailure(prelu, "not a tensor-form PRelu");
    // The element types the LeakyRelu kernel has; PRelu also runs on bf16.
    Type elementType = inputType.getElementType();
    if (!elementType.isF16() && !elementType.isF32() && !elementType.isF64())
      return rewriter.notifyMatchFailure(prelu, "no LeakyRelu kernel");
    if (isProducedBySplitKConv(prelu.getX()))
      return rewriter.notifyMatchFailure(
          prelu, "behind a convolution that can use split-K");
    std::optional<APFloat> slope = getUniformSlope(prelu.getSlope());
    if (!slope)
      return rewriter.notifyMatchFailure(prelu, "slope is not one constant");
    // The rocMLIR flow lowers LeakyRelu as max(x, alpha * x) for alpha in
    // [0, 1] and as select(x > 0, x, alpha * x) otherwise. Both give PRelu's
    // x >= 0 ? x : slope * x for every x only with a finite, nonzero slope:
    // a slope of 0 would turn -inf into -inf instead of NaN, and an infinite
    // one 0 into NaN instead of 0.
    if (!slope->isFiniteNonZero())
      return rewriter.notifyMatchFailure(prelu,
                                         "slope is zero, infinite or NaN");

    bool losesInfo = false;
    slope->convert(APFloat::IEEEdouble(), APFloat::rmNearestTiesToEven,
                   &losesInfo);
    if (losesInfo)
      return rewriter.notifyMatchFailure(prelu, "slope does not fit in f64");
    rewriter.replaceOpWithNewOp<LeakyReluOp>(
        prelu, TypeRange{inputType}, prelu.getCtx(), prelu.getX(),
        prelu.getOutput(), rewriter.getF64FloatAttr(slope->convertToDouble()));
    return success();
  }
};

} // namespace

void PReluOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                          MLIRContext *context) {
  patterns.add<UniformSlopePReluToLeakyRelu>(context);
}
