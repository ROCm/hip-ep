/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Dialect/Hip/IR/HipConstantData.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Support/LLVM.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

#include <cstring>
#include <optional>

namespace mlir::hip {
#define GEN_PASS_DEF_FOLDSLICEINTOCONVPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

/// A slice of a convolution result only needs the sliced outputs, so the
/// convolution computes those instead of all of them:
///
/// - Output channels [a, a + n*t) step t: the filter rows and bias entries of
///   those channels, sliced at compile time.
/// - A batch slice: the same slice of the input's batch.
/// - A spatial crop at offset a, n positions, step t of an axis with input
///   extent H, kernel k, stride s and pads (pb, pe): output a + j*t reads
///   input from (a + j*t)*s - pb, so the convolution of the input crop
///   [max(w0, 0), min(wl, H - 1)] with stride t*s and pads
///   (max(0, -w0), max(0, wl - (H - 1))) gives it, where w0 = a*s - pb and
///   wl = (a + (n - 1)*t)*s - pb + k - 1.
///
///   %y = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x16x32x32xf32>,
///                           tensor<64x16x3x3xf32>, tensor<64xf32>)
///          {strides = [1, 1], pads = [1, 1, 1, 1], ...}
///   %s = tensor.extract_slice %y[0, 0, 0, 0] [1, 32, 32, 32] [1, 1, 1, 1]
///   ->
///   %y = hip.conv(%ctx) ins(%x, %w2, %b2 : tensor<1x16x32x32xf32>,
///                           tensor<32x16x3x3xf32>, tensor<32xf32>) ...
///
/// The convolution result must be read by the slice only. A crop of the
/// input is a copy, so a spatial crop is taken only when it keeps at most
/// half of the output positions; the channel and batch parts always are.
SmallVector<int64_t> getI64s(ArrayAttr attr) {
  SmallVector<int64_t> out;
  for (Attribute a : attr)
    out.push_back(cast<IntegerAttr>(a).getInt());
  return out;
}

/// `value` (a readable constant) with axis 0 restricted to rows a, a + t,
/// ..., n of them.
FailureOr<DenseElementsAttr> sliceRows(Value value, int64_t a, int64_t n,
                                       int64_t t) {
  auto constant = value.getDefiningOp<ConstantOp>();
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!constant || !type || !type.hasStaticShape() ||
      !type.getElementType().isIntOrFloat() ||
      type.getElementType().getIntOrFloatBitWidth() % 8 != 0)
    return failure();
  FailureOr<DenseElementsAttr> data = readConstantData(constant, type);
  if (failed(data))
    return failure();
  SmallVector<int64_t> shape(type.getShape());
  shape[0] = n;
  auto newType = RankedTensorType::get(shape, type.getElementType());
  if (data->isSplat())
    return data->resizeSplat(newType);
  int64_t rowBytes = type.getNumElements() / type.getDimSize(0) *
                     (type.getElementType().getIntOrFloatBitWidth() / 8);
  ArrayRef<char> raw = data->getRawData();
  SmallVector<char> out(n * rowBytes);
  for (int64_t j = 0; j < n; ++j)
    std::memcpy(out.data() + j * rowBytes, raw.data() + (a + j * t) * rowBytes,
                rowBytes);
  return DenseElementsAttr::getFromRawBuffer(newType, out);
}

struct FoldSliceIntoConv : public OpRewritePattern<tensor::ExtractSliceOp> {
  FoldSliceIntoConv(MLIRContext *context, bool foldSteps)
      : OpRewritePattern(context), foldSteps(foldSteps) {}

  LogicalResult matchAndRewrite(tensor::ExtractSliceOp slice,
                                PatternRewriter &rewriter) const override {
    auto conv = slice.getSource().getDefiningOp<ConvOp>();
    if (!conv || conv->getNumResults() != 1 || !slice.getSource().hasOneUse())
      return rewriter.notifyMatchFailure(slice, "not the only slice of a conv");
    auto inputType = dyn_cast<RankedTensorType>(conv.getInput().getType());
    auto resultType = cast<RankedTensorType>(conv->getResult(0).getType());
    auto sliceType = slice.getResultType();
    if (!inputType || !inputType.hasStaticShape() || inputType.getRank() != 4 ||
        !resultType.hasStaticShape() || sliceType.getRank() != 4 ||
        conv.getGroup() != 1)
      return rewriter.notifyMatchFailure(slice, "not a static 2-D conv");
    SmallVector<int64_t> offsets, sizes, steps;
    for (auto [o, s, t] :
         llvm::zip(slice.getMixedOffsets(), slice.getMixedSizes(),
                   slice.getMixedStrides())) {
      std::optional<int64_t> ov = getConstantIntValue(o);
      std::optional<int64_t> sv = getConstantIntValue(s);
      std::optional<int64_t> tv = getConstantIntValue(t);
      if (!ov || !sv || !tv || *tv < 1)
        return rewriter.notifyMatchFailure(slice, "dynamic slice");
      offsets.push_back(*ov);
      sizes.push_back(*sv);
      steps.push_back(*tv);
    }
    SmallVector<int64_t> kernel = getI64s(conv.getKernelShape());
    SmallVector<int64_t> strides = getI64s(conv.getStrides());
    SmallVector<int64_t> pads = getI64s(conv.getPads());
    SmallVector<int64_t> dilations = getI64s(conv.getDilations());
    if (kernel.size() != 2 || strides.size() != 2 || pads.size() != 4 ||
        llvm::any_of(dilations, [](int64_t d) { return d != 1; }))
      return rewriter.notifyMatchFailure(slice, "dilated or not 2-D");

    auto full = [&](int64_t d) {
      return offsets[d] == 0 && steps[d] == 1 &&
             sizes[d] == resultType.getDimSize(d);
    };
    if (!foldSteps && (steps[2] != 1 || steps[3] != 1))
      return rewriter.notifyMatchFailure(slice, "spatial step not folded");
    bool spatial = !full(2) || !full(3);
    if (spatial && 2 * sizes[2] * sizes[3] >
                       resultType.getDimSize(2) * resultType.getDimSize(3))
      return rewriter.notifyMatchFailure(slice, "crop keeps most outputs");
    if (!spatial && full(0) && full(1))
      return rewriter.notifyMatchFailure(slice, "slice is the whole result");

    // The input window of each spatial axis.
    SmallVector<int64_t> inOffsets = {offsets[0], 0, 0, 0};
    SmallVector<int64_t> inSizes = {sizes[0], inputType.getDimSize(1), 0, 0};
    SmallVector<int64_t> inSteps = {steps[0], 1, 1, 1};
    SmallVector<int64_t> newStrides(2), newPads(4);
    for (int64_t i = 0; i < 2; ++i) {
      int64_t d = 2 + i, extent = inputType.getDimSize(d);
      int64_t s = strides[i], pb = pads[i];
      int64_t w0 = offsets[d] * s - pb;
      int64_t wl =
          (offsets[d] + (sizes[d] - 1) * steps[d]) * s - pb + kernel[i] - 1;
      int64_t lo = std::max<int64_t>(w0, 0);
      int64_t hi = std::min<int64_t>(wl, extent - 1);
      if (lo > hi)
        return rewriter.notifyMatchFailure(slice, "crop reads only padding");
      inOffsets[d] = lo;
      inSizes[d] = hi - lo + 1;
      newStrides[i] = s * steps[d];
      newPads[i] = lo - w0;
      newPads[2 + i] = wl - hi;
    }

    // The sliced filter and bias, before any IR changes.
    std::optional<DenseElementsAttr> weightAttr, biasAttr;
    if (!full(1)) {
      FailureOr<DenseElementsAttr> w =
          sliceRows(conv.getWeights(), offsets[1], sizes[1], steps[1]);
      if (failed(w))
        return rewriter.notifyMatchFailure(slice, "filter is not readable");
      weightAttr = *w;
      if (Value bias = conv.getBias()) {
        FailureOr<DenseElementsAttr> b =
            sliceRows(bias, offsets[1], sizes[1], steps[1]);
        if (failed(b))
          return rewriter.notifyMatchFailure(slice, "bias is not readable");
        biasAttr = *b;
      }
    }

    Location loc = conv.getLoc();
    rewriter.setInsertionPoint(conv);
    Value weights = conv.getWeights();
    Value bias = conv.getBias();
    if (weightAttr) {
      weights = ConstantOp::create(
                    rewriter, loc,
                    cast<RankedTensorType>(weightAttr->getType()), *weightAttr)
                    .getResult();
      if (biasAttr)
        bias = ConstantOp::create(rewriter, loc,
                                  cast<RankedTensorType>(biasAttr->getType()),
                                  *biasAttr)
                   .getResult();
    }
    Value input = conv.getInput();
    if (ArrayRef<int64_t>(inSizes) != inputType.getShape() ||
        llvm::any_of(inOffsets, [](int64_t o) { return o != 0; }) ||
        steps[0] != 1) {
      SmallVector<OpFoldResult> o, s, t;
      for (int64_t d = 0; d < 4; ++d) {
        o.push_back(rewriter.getIndexAttr(inOffsets[d]));
        s.push_back(rewriter.getIndexAttr(inSizes[d]));
        t.push_back(rewriter.getIndexAttr(inSteps[d]));
      }
      input = tensor::ExtractSliceOp::create(
          rewriter, loc,
          RankedTensorType::get(inSizes, inputType.getElementType()), input, o,
          s, t);
    }
    Value init = tensor::EmptyOp::create(rewriter, loc, sliceType.getShape(),
                                         sliceType.getElementType());
    SmallVector<Value> operands = {conv.getCtx(), input, weights};
    if (bias)
      operands.push_back(bias);
    operands.push_back(init);
    SmallVector<NamedAttribute> attrs(conv->getAttrs());
    for (NamedAttribute &attr : attrs) {
      if (attr.getName() == "strides")
        attr.setValue(rewriter.getI64ArrayAttr(newStrides));
      else if (attr.getName() == "pads")
        attr.setValue(rewriter.getI64ArrayAttr(newPads));
    }
    auto folded =
        ConvOp::create(rewriter, loc, TypeRange{sliceType}, operands, attrs);
    rewriter.replaceOp(slice, folded->getResults());
    rewriter.eraseOp(conv);
    return success();
  }

private:
  bool foldSteps;
};

struct FoldSliceIntoConvPass
    : public impl::FoldSliceIntoConvPassBase<FoldSliceIntoConvPass> {
  using Base::Base;
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<FoldSliceIntoConv>(&getContext(), foldSteps);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::hip
