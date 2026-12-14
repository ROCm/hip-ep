/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Dialect/Hip/IR/HipConstantData.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Support/LLVM.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

#include <llvm/ADT/APFloat.h>

#include <optional>
#include <vector>

namespace mlir::hip {
#define GEN_PASS_DEF_FOLDPOINTWISECONVPAIRPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

/// Two convolutions with nothing between them, one of them 1x1, are one
/// convolution: a 1x1 convolution is a matrix over the channels, which
/// multiplies into the other filter.
///
/// - KxK, then 1x1 (stride 1, no padding): filter
///   w[o, i, kh, kw] = sum_m w2[o, m] * w1[m, i, kh, kw], bias W2 b1 + b2,
///   with the attributes of the KxK convolution.
/// - 1x1 (stride 1, no padding), then KxK: filter
///   w[o, i, kh, kw] = sum_m w2[o, m, kh, kw] * w1[m, i], bias
///   b2 + sum_{m, kh, kw} w2[o, m, kh, kw] * b1[m], with the attributes of the
///   KxK convolution. The KxK convolution pads the 1x1 result with zeros,
///   where the merged one would see b1, so a padded KxK takes a 1x1 with a
///   bias of zeros only.
///
///   %t = hip.conv(%ctx) ins(%x, %w1, %b1 : tensor<1x64x56x56xf32>,
///                           tensor<16x64x3x3xf32>, tensor<16xf32>) ...
///   %y = hip.conv(%ctx) ins(%t, %w2, %b2 : tensor<1x16x56x56xf32>,
///                           tensor<8x16x1x1xf32>, tensor<8xf32>) ...
///   ->
///   %y = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x64x56x56xf32>,
///                           tensor<8x64x3x3xf32>, tensor<8xf32>) ...
///
/// The merged filter can be larger than the two (a 1x1 that widens the
/// channels), so the pair is merged only when the merged convolution does no
/// more multiply-adds than the two.
SmallVector<int64_t> getI64s(ArrayAttr attr) {
  SmallVector<int64_t> out;
  for (Attribute a : attr)
    out.push_back(cast<IntegerAttr>(a).getInt());
  return out;
}

/// The plain 2-D convolutions this pass merges: tensor form, one group, no
/// dilation, static float shapes and a readable constant filter.
struct ConvData {
  ConvOp op;
  RankedTensorType weightType;
  std::vector<double> weights;
  std::optional<std::vector<double>> bias;
};

std::optional<std::vector<double>> readFloats(Value value,
                                              RankedTensorType type) {
  auto constant = value.getDefiningOp<ConstantOp>();
  if (!constant)
    return std::nullopt;
  FailureOr<DenseElementsAttr> data = readConstantData(constant, type);
  if (failed(data))
    return std::nullopt;
  std::vector<double> out;
  out.reserve(type.getNumElements());
  for (const APFloat &v : data->getValues<APFloat>())
    out.push_back(v.convertToDouble());
  return out;
}

std::optional<ConvData> readConv(ConvOp op) {
  auto inputType = dyn_cast<RankedTensorType>(op.getInput().getType());
  auto weightType = dyn_cast<RankedTensorType>(op.getWeights().getType());
  if (op->getNumResults() != 1 || op.getGroup() != 1 || !inputType ||
      !inputType.hasStaticShape() || inputType.getRank() != 4 || !weightType ||
      !weightType.hasStaticShape() || weightType.getRank() != 4 ||
      !isa<FloatType>(weightType.getElementType()) ||
      llvm::any_of(getI64s(op.getDilations()),
                   [](int64_t d) { return d != 1; }))
    return std::nullopt;
  ConvData data{op, weightType, {}, std::nullopt};
  std::optional<std::vector<double>> weights =
      readFloats(op.getWeights(), weightType);
  if (!weights)
    return std::nullopt;
  data.weights = std::move(*weights);
  if (Value bias = op.getBias()) {
    auto biasType = dyn_cast<RankedTensorType>(bias.getType());
    if (!biasType || !biasType.hasStaticShape() || biasType.getRank() != 1)
      return std::nullopt;
    data.bias = readFloats(bias, biasType);
    if (!data.bias)
      return std::nullopt;
  }
  return data;
}

bool isPointwise(ConvOp op, RankedTensorType weightType) {
  return weightType.getDimSize(2) == 1 && weightType.getDimSize(3) == 1 &&
         llvm::all_of(getI64s(op.getStrides()),
                      [](int64_t s) { return s == 1; }) &&
         llvm::all_of(getI64s(op.getPads()), [](int64_t p) { return p == 0; });
}

/// `values` rounded to the element type of `type`, or null when one of them
/// is not finite there: a product of two coefficients can leave the range of
/// the element type although every result of the two convolutions is in it.
DenseElementsAttr buildAttr(RankedTensorType type, ArrayRef<double> values) {
  const llvm::fltSemantics &semantics =
      cast<FloatType>(type.getElementType()).getFloatSemantics();
  SmallVector<APFloat> rounded;
  rounded.reserve(values.size());
  for (double v : values) {
    APFloat f(v);
    bool losesInfo = false;
    f.convert(semantics, APFloat::rmNearestTiesToEven, &losesInfo);
    if (!f.isFinite())
      return {};
    rounded.push_back(f);
  }
  return DenseElementsAttr::get(type, rounded);
}

int64_t spatialCount(Value value) {
  auto shape = cast<RankedTensorType>(value.getType()).getShape();
  return shape[0] * shape[2] * shape[3];
}

struct FoldPointwiseConvPair : public OpRewritePattern<ConvOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ConvOp second,
                                PatternRewriter &rewriter) const override {
    auto first = second.getInput().getDefiningOp<ConvOp>();
    if (!first || !first->getResult(0).hasOneUse())
      return rewriter.notifyMatchFailure(second, "input is not a conv");
    std::optional<ConvData> c1 = readConv(first);
    std::optional<ConvData> c2 = readConv(second);
    if (!c1 || !c2 ||
        c1->weightType.getElementType() != c2->weightType.getElementType())
      return rewriter.notifyMatchFailure(second, "not two plain convs with "
                                                 "readable filters");
    ArrayRef<int64_t> w1 = c1->weightType.getShape();
    ArrayRef<int64_t> w2 = c2->weightType.getShape();
    int64_t cin = w1[1], cmid = w1[0], cout = w2[0];
    if (w2[1] != cmid)
      return rewriter.notifyMatchFailure(second, "channel mismatch");

    // The convolution whose geometry the merged one keeps, and its window.
    bool secondIsPointwise = isPointwise(second, c2->weightType);
    bool firstIsPointwise = isPointwise(first, c1->weightType);
    if (!secondIsPointwise && !firstIsPointwise)
      return rewriter.notifyMatchFailure(second, "neither conv is 1x1");
    ConvOp geometry = secondIsPointwise ? first : second;
    if (!secondIsPointwise &&
        llvm::any_of(getI64s(second.getPads()), [](int64_t p) { return p; }) &&
        c1->bias && llvm::any_of(*c1->bias, [](double b) { return b != 0.0; }))
      return rewriter.notifyMatchFailure(
          second, "padded conv after a 1x1 conv with a bias");
    ArrayRef<int64_t> window =
        secondIsPointwise ? w1.drop_front(2) : w2.drop_front(2);
    int64_t taps = window[0] * window[1];

    // Multiply-adds of the two and of the merged convolution.
    int64_t p1 = spatialCount(first->getResult(0));
    int64_t p2 = spatialCount(second->getResult(0));
    double original =
        static_cast<double>(p1) * cmid * cin * (secondIsPointwise ? taps : 1) +
        static_cast<double>(p2) * cout * cmid * (secondIsPointwise ? 1 : taps);
    double merged = static_cast<double>(p2) * cout * cin * taps;
    if (merged > original)
      return rewriter.notifyMatchFailure(second, "merged conv does more work");

    std::vector<double> weights(cout * cin * taps, 0.0);
    std::vector<double> bias(cout, 0.0);
    for (int64_t o = 0; o < cout; ++o) {
      for (int64_t m = 0; m < cmid; ++m) {
        for (int64_t i = 0; i < cin; ++i) {
          for (int64_t t = 0; t < taps; ++t) {
            double a = secondIsPointwise
                           ? c2->weights[o * cmid + m] *
                                 c1->weights[(m * cin + i) * taps + t]
                           : c2->weights[(o * cmid + m) * taps + t] *
                                 c1->weights[m * cin + i];
            weights[(o * cin + i) * taps + t] += a;
          }
        }
        if (c1->bias) {
          double w = 0.0;
          if (secondIsPointwise)
            w = c2->weights[o * cmid + m];
          else
            for (int64_t t = 0; t < taps; ++t)
              w += c2->weights[(o * cmid + m) * taps + t];
          bias[o] += w * (*c1->bias)[m];
        }
      }
      if (c2->bias)
        bias[o] += (*c2->bias)[o];
    }

    Type elementType = c2->weightType.getElementType();
    auto weightType =
        RankedTensorType::get({cout, cin, window[0], window[1]}, elementType);
    auto biasType = RankedTensorType::get({cout}, elementType);
    bool hasBias = c1->bias || c2->bias;
    DenseElementsAttr weightAttr = buildAttr(weightType, weights);
    DenseElementsAttr biasAttr =
        hasBias ? buildAttr(biasType, bias) : DenseElementsAttr();
    if (!weightAttr || (hasBias && !biasAttr))
      return rewriter.notifyMatchFailure(
          second, "a merged coefficient is not finite in the element type");

    rewriter.setInsertionPoint(second);
    Location loc = second.getLoc();
    SmallVector<Value> operands = {
        second.getCtx(), first.getInput(),
        ConstantOp::create(rewriter, loc, weightType, weightAttr).getResult()};
    if (hasBias)
      operands.push_back(
          ConstantOp::create(rewriter, loc, biasType, biasAttr).getResult());
    operands.push_back(second.getOutput());
    auto mergedConv =
        ConvOp::create(rewriter, loc, TypeRange{second->getResult(0).getType()},
                       operands, geometry->getAttrs());
    rewriter.replaceOp(second, mergedConv->getResults());
    return success();
  }
};

struct FoldPointwiseConvPairPass
    : public impl::FoldPointwiseConvPairPassBase<FoldPointwiseConvPairPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<FoldPointwiseConvPair>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::hip
