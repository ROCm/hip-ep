/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- conv1x1_channels_last_input.cpp - 1x1 conv of a channels-last input ===//
//
// A 1x1 convolution contracts the channel axis at every spatial position, so
// it can read its input in any layout the runtime knows. When the input is a
// channels-last tensor transposed to channels-first for the convolution alone
// (SD 1.5's transformer proj_out), the convolution reads the channels-last
// tensor and the transpose is dropped:
//
//   Before:
//     %t = hip.transpose(%ctx) ins(%x : tensor<2x64x64x320xf16>)
//            outs(...) {perm = [0, 3, 1, 2]} : tensor<2x320x64x64xf16>
//     %y = hip.conv(%ctx) ins(%t, %w, %b : tensor<2x320x64x64xf16>,
//            tensor<320x320x1x1xf16>, tensor<320xf16>) outs(...)
//            {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
//             dilations = [1, 1], group = 1}
//   After:
//     %y = hip.conv(%ctx) ins(%x, %w, %b : tensor<2x64x64x320xf16>,
//            tensor<320x320x1x1xf16>, tensor<320xf16>) outs(...)
//            {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
//             dilations = [1, 1], group = 1, input_channels_last}
//
// Only fp16 is rewritten: that is where the runtime has a channels-last GEMM
// (wrap_conv_channels_last_input); other element types would only move the
// transpose into the runtime.
//===----------------------------------------------------------------------===//

#include "conv1x1_channels_last_input.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"

#include <cstdint>

namespace hip {
namespace fusion_transform {
namespace {

bool allEqual(mlir::ArrayAttr attr, int64_t value) {
  return attr && llvm::all_of(attr, [&](mlir::Attribute a) {
           auto i = mlir::dyn_cast<mlir::IntegerAttr>(a);
           return i && i.getInt() == value;
         });
}

/// [0, rank-1, 1, ..., rank-2]: channels-last to channels-first.
bool isToChannelsFirst(mlir::ArrayAttr perm, int64_t rank) {
  if (!perm || static_cast<int64_t>(perm.size()) != rank)
    return false;
  auto at = [&](int64_t i) {
    auto a = mlir::dyn_cast<mlir::IntegerAttr>(perm[i]);
    return a ? a.getInt() : -1;
  };
  if (at(0) != 0 || at(1) != rank - 1)
    return false;
  for (int64_t i : llvm::seq<int64_t>(2, rank))
    if (at(i) != i - 1)
      return false;
  return true;
}

struct Conv1x1ChannelsLastInput
    : public mlir::OpRewritePattern<mlir::hip::ConvOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::ConvOp conv,
                  mlir::PatternRewriter &rewriter) const override {
    // Runs pre-bufferization, where a HIP DPS op carries its result as a
    // tensor.
    if (conv->getNumResults() != 1)
      return rewriter.notifyMatchFailure(conv, "conv.no_tensor_result");
    if (conv.getInputChannelsLast())
      return rewriter.notifyMatchFailure(conv, "conv.already_channels_last");

    auto transpose = conv.getInput().getDefiningOp<mlir::hip::TransposeOp>();
    if (!transpose || transpose->getNumResults() != 1)
      return rewriter.notifyMatchFailure(conv, "conv.input_not_transpose");
    // Another reader still needs the channels-first tensor.
    if (!transpose->getResult(0).hasOneUse())
      return rewriter.notifyMatchFailure(transpose, "transpose.multiple_uses");

    mlir::Value source = transpose.getInput();
    auto sourceType = mlir::dyn_cast<mlir::RankedTensorType>(source.getType());
    auto inputType =
        mlir::dyn_cast<mlir::RankedTensorType>(conv.getInput().getType());
    auto weightType =
        mlir::dyn_cast<mlir::RankedTensorType>(conv.getWeights().getType());
    if (!sourceType || !inputType || !weightType)
      return rewriter.notifyMatchFailure(conv, "conv.not_ranked");
    const int64_t rank = inputType.getRank();
    if (rank < 3 || rank > 5 || sourceType.getRank() != rank ||
        weightType.getRank() != rank)
      return rewriter.notifyMatchFailure(conv, "conv.rank");
    if (!isToChannelsFirst(transpose.getPerm(), rank))
      return rewriter.notifyMatchFailure(transpose, "transpose.perm");

    if (!inputType.getElementType().isF16() ||
        !weightType.getElementType().isF16())
      return rewriter.notifyMatchFailure(conv, "conv.element_type");
    if (conv.getGroup() != 1 || !allEqual(conv.getKernelShape(), 1) ||
        !allEqual(conv.getStrides(), 1) || !allEqual(conv.getPads(), 0) ||
        !allEqual(conv.getDilations(), 1))
      return rewriter.notifyMatchFailure(conv, "conv.not_plain_1x1");

    rewriter.modifyOpInPlace(conv, [&] {
      conv.getInputMutable().assign(source);
      conv.setInputChannelsLast(true);
    });
    rewriter.eraseOp(transpose);
    return mlir::success();
  }
};

} // namespace

void populateConv1x1ChannelsLastInputPattern(mlir::RewritePatternSet &patterns,
                                             mlir::PatternBenefit benefit) {
  patterns.add<Conv1x1ChannelsLastInput>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip
