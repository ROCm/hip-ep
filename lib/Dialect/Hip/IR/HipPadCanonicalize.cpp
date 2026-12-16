/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===----------------------------------------------------------------------===//
// Forward the input of a Pad that pads nothing.
//
// A Pad whose amounts are all zero copies its input element for element. The
// op verifies, and it launches a kernel that reads and writes the whole
// tensor:
//
//   %e = tensor.empty() : tensor<1x64x56x56xf16>
//   %y = hip.pad(%ctx) ins(%x, %pads : tensor<1x64x56x56xf16>, tensor<8xi64>)
//                      outs(%e : tensor<1x64x56x56xf16>)
//        {mode = "constant", static_lower_pads = array<i64: 0, 0, 0, 0>}
//
// %y is %x. Exporters emit such a Pad when the padding is a model parameter
// that happens to be zero.
//
// The pattern runs in the tensor domain, on the canonicalizer Pipelines.cpp
// schedules before bufferization and CompilerDriver.cpp schedules before the
// rocMLIR fusion. In memref form a Pad has no result, so it fails closed.
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/IR/HipShapeUtils.h"

#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::hip;

namespace {

/// The integers of a constant vector: an `arith.constant`, or a `hip.constant`
/// that still holds its payload inline. The carrier has no folder, so
/// m_Constant does not match it.
bool matchConstantInts(Value value, SmallVectorImpl<int64_t> &out) {
  if (matchConstantIntTensor(value, out))
    return true;
  auto carrier = value.getDefiningOp<ConstantOp>();
  return carrier &&
         parseDenseIntElements(
             dyn_cast_if_present<DenseElementsAttr>(carrier.getValueAttr()),
             out);
}

bool allZero(ArrayRef<int64_t> values) {
  return llvm::all_of(values, [](int64_t value) { return value == 0; });
}

/// Whether every pad amount of `pad` is zero.
///
/// A result of the input's type does not make a Pad a copy: a begin pad of 1
/// with an end pad of -1 keeps the extent and shifts the data. The amounts
/// come from a constant `pads`, or from `static_lower_pads` when the shape is
/// static: a begin pad of 0 and an unchanged extent leave an end pad of 0.
bool padsNothing(PadOp pad) {
  auto dataType = dyn_cast<RankedTensorType>(pad.getData().getType());
  if (!dataType || pad->getNumResults() != 1 ||
      pad->getResult(0).getType() != dataType)
    return false;
  SmallVector<int64_t> pads;
  if (matchConstantInts(pad.getPads(), pads))
    return allZero(pads);
  DenseI64ArrayAttr lowerPads = pad.getStaticLowerPadsAttr();
  return lowerPads && dataType.hasStaticShape() &&
         allZero(lowerPads.asArrayRef());
}

struct ForwardUnpaddedInput : public OpRewritePattern<PadOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(PadOp pad,
                                PatternRewriter &rewriter) const override {
    if (!padsNothing(pad))
      return rewriter.notifyMatchFailure(pad, "may pad its input");
    rewriter.replaceOp(pad, pad.getData());
    return success();
  }
};

} // namespace

void PadOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                        MLIRContext *context) {
  patterns.add<ForwardUnpaddedInput>(context);
}
