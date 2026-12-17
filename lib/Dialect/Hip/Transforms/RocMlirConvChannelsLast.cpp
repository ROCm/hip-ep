/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Gives a wide-reduction convolution a channels-last input:
//
//   %y = hip.conv(%ctx) ins(%x, %w, ...)        %x : tensor<NxCxHxW>
//
// becomes
//
//   %t = hip.transpose(%ctx) ins(%x) {perm = [0, 2, 3, 1]}
//   %v = hip.transpose(%ctx) ins(%t) {perm = [0, 3, 1, 2]}
//   %y = hip.conv(%ctx) ins(%v, %w, ...)
//
// The pair is an identity, so nothing changes until the fusion splits it:
// hip-fuse-rocmlir-elementwise keeps %v out of any module (R9), and the
// producer of %x takes %t into its epilogue, so it stores NHWC. The anchor
// pass claims %v as the convolution's input view, and rocMLIR folds it into
// the convolution's input layout.
//
// Constant weights that only this convolution reads are stored K x kh x kw x
// C as well, and read back through a transpose to K x C x kh x kw that the
// anchor pass claims the same way. The convolution then reduces over kh, kw
// and C with the channels contiguous in both operands, rather than one
// element per H * W stride of the input or per kh * kw stride of the weights,
// which is what bounds a large-C convolution on a small image.
//
// The pass runs right before hip-fuse-rocmlir-elementwise: a canonicalization
// in between would fold the pair away.

#include "hip/Dialect/Hip/IR/HipConstantData.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/PatternMatch.h>

#include <cstring>
#include <vector>

namespace mlir::hip {
#define GEN_PASS_DEF_ROCMLIRCONVCHANNELSLASTPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

// The thresholds (min-reduction, max-output-pixels) come from timings of fp16
// 3x3 convolutions with cold weights: at C = 512 on a 7x7 image the NCHW
// operands cost about 1.6x the channels-last ones, while at C <= 256 on 14x14
// and larger images the two are within noise.
bool wantsChannelsLastInput(ConvOp conv, int64_t minReduction,
                            int64_t maxOutputPixels) {
  if (conv.getNumResults() != 1 || conv.getGroup() != 1)
    return false;
  auto input = dyn_cast<RankedTensorType>(conv.getInput().getType());
  auto weights = dyn_cast<RankedTensorType>(conv.getWeights().getType());
  auto result = dyn_cast<RankedTensorType>(conv.getResult(0).getType());
  if (!input || !weights || !result || input.getRank() != 4 ||
      !input.hasStaticShape() || !weights.hasStaticShape() ||
      !result.hasStaticShape() || !input.getElementType().isF16())
    return false;
  // The producer must be an op that a kernel can store through the
  // transpose, and the input read by this convolution alone: another reader
  // would keep the NCHW store as well.
  Operation *producer = conv.getInput().getDefiningOp();
  if (!producer || !conv.getInput().hasOneUse() ||
      isa<tensor::EmptyOp, ConstantOp>(producer))
    return false;
  int64_t reduction =
      weights.getDimSize(1) * weights.getDimSize(2) * weights.getDimSize(3);
  int64_t outputPixels = result.getDimSize(2) * result.getDimSize(3);
  return weights.getDimSize(2) * weights.getDimSize(3) > 1 &&
         reduction >= minReduction && outputPixels <= maxOutputPixels;
}

Value transpose(RewriterBase &rewriter, Location loc, Value ctx, Value input,
                ArrayRef<int64_t> perm) {
  auto type = cast<RankedTensorType>(input.getType());
  SmallVector<int64_t> shape;
  for (int64_t p : perm)
    shape.push_back(type.getDimSize(p));
  Value init =
      tensor::EmptyOp::create(rewriter, loc, shape, type.getElementType());
  return TransposeOp::create(rewriter, loc, ctx, input, init,
                             rewriter.getI64ArrayAttr(perm))
      ->getResult(0);
}

// The weights of `conv` as a K x kh x kw x C constant read through a
// transpose back to K x C x kh x kw, or a null value when they are not a
// readable constant that only `conv` reads.
Value channelsLastWeights(RewriterBase &rewriter, ConvOp conv) {
  Value weights = conv.getWeights();
  auto constant = weights.getDefiningOp<ConstantOp>();
  auto type = cast<RankedTensorType>(weights.getType());
  if (!constant || !weights.hasOneUse())
    return {};
  FailureOr<DenseElementsAttr> data = readConstantData(constant, type);
  if (failed(data) || data->isSplat())
    return {};
  ArrayRef<char> raw = data->getRawData();
  int64_t k = type.getDimSize(0), c = type.getDimSize(1),
          taps = type.getDimSize(2) * type.getDimSize(3);
  size_t bytes = type.getElementTypeBitWidth() / 8;
  if (raw.size() != static_cast<size_t>(k * c * taps) * bytes)
    return {};
  std::vector<char> permuted(raw.size());
  for (int64_t o = 0; o < k; ++o)
    for (int64_t i = 0; i < c; ++i)
      for (int64_t t = 0; t < taps; ++t)
        std::memcpy(&permuted[((o * taps + t) * c + i) * bytes],
                    &raw[((o * c + i) * taps + t) * bytes], bytes);
  auto kyxcType = RankedTensorType::get(
      {k, type.getDimSize(2), type.getDimSize(3), c}, type.getElementType());
  Location loc = constant.getLoc();
  Value kyxc =
      ConstantOp::create(rewriter, loc, kyxcType,
                         DenseElementsAttr::getFromRawBuffer(kyxcType,
                                                             permuted))
          .getResult();
  return transpose(rewriter, loc, conv.getCtx(), kyxc, {0, 3, 1, 2});
}

struct RocMlirConvChannelsLastPass
    : public impl::RocMlirConvChannelsLastPassBase<
          RocMlirConvChannelsLastPass> {
  using impl::RocMlirConvChannelsLastPassBase<
      RocMlirConvChannelsLastPass>::RocMlirConvChannelsLastPassBase;

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    if (funcOp.getSymName() != "main_graph" || funcOp.isExternal())
      return;
    IRRewriter rewriter(&getContext());
    for (auto conv : llvm::make_early_inc_range(
             funcOp.getBody().front().getOps<ConvOp>())) {
      if (!wantsChannelsLastInput(conv, minReduction, maxOutputPixels))
        continue;
      rewriter.setInsertionPoint(conv);
      Location loc = conv.getLoc();
      Value nhwc = transpose(rewriter, loc, conv.getCtx(), conv.getInput(),
                             {0, 2, 3, 1});
      Value nchw = transpose(rewriter, loc, conv.getCtx(), nhwc, {0, 3, 1, 2});
      Operation *oldWeights = conv.getWeights().getDefiningOp();
      Value weights = channelsLastWeights(rewriter, conv);
      rewriter.modifyOpInPlace(conv, [&] {
        conv.getInputMutable().assign(nchw);
        if (weights)
          conv.getWeightsMutable().assign(weights);
      });
      if (weights && oldWeights->use_empty())
        rewriter.eraseOp(oldWeights);
    }
  }
};

} // namespace
} // namespace mlir::hip
