/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===----------------------------------------------------------------------===//
// Forward the input of a Resize to the input's own extents.
//
// With equal input and output extents the scale the kernel samples with is 1.
// Every coordinate transform then maps an output index to the same input
// index, where nearest and linear both return the input element. The op
// verifies, and it launches a kernel that reads and writes the whole tensor:
//
//   %e = tensor.empty() : tensor<1x64x56x56xf16>
//   %y = hip.resize(%ctx) ins(%x : tensor<1x64x56x56xf16>)
//                         outs(%e : tensor<1x64x56x56xf16>)
//        {mode = 1 : i64, coord_transform = 0 : i64, nearest_mode = 0 : i64}
//
// %y is %x. Exporters emit such a Resize when the upsampling factor is a model
// parameter that happens to be 1.
//
// The pattern runs in the tensor domain, on the canonicalizer Pipelines.cpp
// schedules before bufferization and CompilerDriver.cpp schedules before the
// rocMLIR fusion. In memref form a Resize has no result, so it fails closed.
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::hip;

namespace {

// hip.resize `coord_transform` value of align_corners, which samples by the
// extents alone and does not read `scales`.
constexpr uint64_t kAlignCorners = 2;

/// Whether `resize` samples every input element at its own index.
///
/// The extents must be static: equal dynamic types do not give equal extents.
/// A supplied scale replaces the extent ratio (floor(3 * 1.2) is 3, and the
/// samples still move), so each `scales` entry must be 1 unless align_corners
/// ignores it, and a runtime scale is not known to be 1.
bool keepsEveryElement(ResizeOp resize) {
  auto inputType = dyn_cast<RankedTensorType>(resize.getInput().getType());
  if (!inputType || !inputType.hasStaticShape() ||
      resize->getNumResults() != 1 ||
      resize->getResult(0).getType() != inputType ||
      !resize.getRuntimeScales().empty())
    return false;
  ArrayAttr scales = resize.getScalesAttr();
  if (!scales || resize.getCoordTransform() == kAlignCorners)
    return true;
  return llvm::all_of(scales, [](Attribute scale) {
    auto value = dyn_cast<FloatAttr>(scale);
    return value && value.getValueAsDouble() == 1.0;
  });
}

struct ForwardUnscaledInput : public OpRewritePattern<ResizeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ResizeOp resize,
                                PatternRewriter &rewriter) const override {
    if (!keepsEveryElement(resize))
      return rewriter.notifyMatchFailure(resize, "may resample its input");
    rewriter.replaceOp(resize, resize.getInput());
    return success();
  }
};

} // namespace

void ResizeOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                           MLIRContext *context) {
  patterns.add<ForwardUnscaledInput>(context);
}
