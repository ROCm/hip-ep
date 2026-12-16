/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Dialect/Hip/IR/HipConstantData.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/IR/HipShapeUtils.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/Matchers.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Interfaces/DestinationStyleOpInterface.h>
#include <mlir/Support/LLVM.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

#include <llvm/ADT/APFloat.h>
#include <llvm/ADT/STLFunctionalExtras.h>

#include <cmath>
#include <optional>
#include <utility>

namespace mlir::hip {
#define GEN_PASS_DEF_FOLDINTOCONVPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

/// The per-channel affine map y[n, c, ...] = scale[c] * x[n, c, ...] +
/// shift[c] that a consumer applies to a convolution's output.
struct ChannelAffine {
  SmallVector<double> scale;
  SmallVector<double> shift;
};

bool isFoldableFloat(Type type) {
  return type.isF16() || type.isBF16() || type.isF32() || type.isF64();
}

std::optional<SmallVector<double>> readFloats(ConstantOp constant,
                                              RankedTensorType type) {
  FailureOr<DenseElementsAttr> data = readConstantData(constant, type);
  if (failed(data))
    return std::nullopt;
  SmallVector<double> values;
  values.reserve(type.getNumElements());
  for (const APFloat &v : data->getValues<APFloat>())
    values.push_back(v.convertToDouble());
  return values;
}

/// Per-channel values of a 1-D constant of length `channels`.
std::optional<SmallVector<double>> readVector(Value value, int64_t channels) {
  auto constant = value.getDefiningOp<ConstantOp>();
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!constant || !type || !type.hasStaticShape() || type.getRank() != 1 ||
      type.getDimSize(0) != channels || !isFoldableFloat(type.getElementType()))
    return std::nullopt;
  return readFloats(constant, type);
}

/// Per-channel values of a constant that broadcasts against `resultType`
/// ([N, C, ...]) along the channel axis only: its rank is at most the result's
/// and, right-aligned, every dim is 1 except the one on the channel axis,
/// which is 1 or C. So [C, 1, 1], [1, C, 1, 1], [1] and a scalar qualify, and
/// broadcasting it never changes the result shape.
std::optional<SmallVector<double>>
readChannelBroadcast(Value value, RankedTensorType resultType) {
  auto constant = value.getDefiningOp<ConstantOp>();
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!constant || !type || !type.hasStaticShape() ||
      type.getRank() > resultType.getRank() ||
      type.getElementType() != resultType.getElementType())
    return std::nullopt;
  const int64_t channels = resultType.getDimSize(1);
  // Axis of `type` that lines up with the result's channel axis; negative
  // when the constant's rank does not reach it.
  const int64_t channelAxis = 1 - (resultType.getRank() - type.getRank());
  for (int64_t axis : llvm::seq<int64_t>(type.getRank())) {
    const int64_t size = type.getDimSize(axis);
    if (size != 1 && !(axis == channelAxis && size == channels))
      return std::nullopt;
  }
  std::optional<SmallVector<double>> values = readFloats(constant, type);
  if (values && values->size() == 1)
    values->assign(channels, values->front());
  return values;
}

/// Precision contract of the fold.
///
/// The unfolded graph computes the conv output y = sum_k w[c, k] * x_k + b[c]
/// and then s[c] * y + t[c]. The folded conv computes
/// sum_k w'[c, k] * x_k + b'[c] from the folded constants w' = round(s * w)
/// and b' = round(s * b + t), rounded once to the element type. That rounding
/// is a perturbation the unfolded graph does not make. The fold bounds it as
/// follows and is declined, leaving the IR unfolded, where a check fails:
///
/// - Filter, per output channel: the folded filter equals the exactly folded
///   filter s * w up to a perturbation of at most kRoundingBudget units of
///   roundoff u of the element type (2^-11 for f16, 2^-8 for bf16, 2^-24 for
///   f32, 2^-53 for f64) in L1 norm:
///     sum_k |w'[c, k] - s * w[c, k]| <= 2u * sum_k |s * w[c, k]|.
///   So the folded conv sum differs from the exactly folded one by at most
///   2u * sum_k |s * w[c, k]| * max_k |x_k| per channel. This is a normwise
///   bound, relative to that magnitude, not to the output: it does not protect
///   an output where the conv sum cancels, or where the input excites only
///   taps that are tiny next to the channel's largest ones, which may round to
///   zero within budget. Weights that round to normal numbers are off by at
///   most u each and always pass. A channel whose weights overflow, or
///   underflow to zero or deep into the subnormal range, fails. The error is
///   measured against the exact product s * w (see roundChannel), so this
///   holds for f64 as well, whose products double arithmetic would round or
///   flush to zero before the check sees them.
/// - Bias, per channel that receives a shift t != 0: the shift must still show
///   in the folded bias, b' != round(s * b) (with b = 0 for a conv without a
///   bias). Where the shift is absorbed, a conv sum that cancels s * b would
///   leave round(t) in the unfolded graph but nothing in the folded one. On a
///   conv without a bias this declines only a shift that rounds to zero in the
///   element type. A shift that shows, but rounds, is accepted, and so is any
///   rounding of s * b.
///
/// A folded value that does not round to a finite number fails both checks.
constexpr double kRoundingBudget = 2.0;

class FoldRounding {
public:
  explicit FoldRounding(Type elementType)
      : semantics(cast<FloatType>(elementType).getFloatSemantics()),
        unitRoundoff(std::ldexp(
            1.0, -static_cast<int>(APFloat::semanticsPrecision(semantics)))) {}

  /// `exact` rounded to the element type; std::nullopt if it does not round to
  /// a finite number.
  std::optional<APFloat> round(double exact) const {
    APFloat rounded(exact);
    bool losesInfo = false;
    rounded.convert(semantics, APFloat::rmNearestTiesToEven, &losesInfo);
    if (!rounded.isFinite())
      return std::nullopt;
    return rounded;
  }

  /// The weights `weights` of one output channel times `scale`, rounded to the
  /// element type; std::nullopt if one does not round to a finite number or
  /// the channel breaks the filter check above.
  ///
  /// The check needs the error of each rounded weight against the exact
  /// product. For an element type narrower than double (f16, bf16, f32) the
  /// product taken in double is within 2^-53 of exact and far from double's
  /// underflow range, so that error is accurate far below the budget. For f64
  /// the double product is the folded weight itself and would hide its own
  /// rounding and underflow, so the products and sums are taken in IEEE quad,
  /// whose 113 bits and exponent range hold the product of two doubles
  /// exactly.
  std::optional<SmallVector<APFloat>> roundChannel(ArrayRef<double> weights,
                                                   double scale) const {
    SmallVector<APFloat> rounded;
    rounded.reserve(weights.size());
    if (APFloat::semanticsPrecision(semantics) <
        APFloat::semanticsPrecision(APFloat::IEEEdouble())) {
      double error = 0.0;
      double magnitude = 0.0;
      for (double w : weights) {
        const double exact = scale * w;
        std::optional<APFloat> r = round(exact);
        if (!r)
          return std::nullopt;
        error += std::abs(r->convertToDouble() - exact);
        magnitude += std::abs(exact);
        rounded.push_back(std::move(*r));
      }
      if (!(error <= kRoundingBudget * unitRoundoff * magnitude))
        return std::nullopt;
      return rounded;
    }

    const llvm::fltSemantics &quad = APFloat::IEEEquad();
    const auto toQuad = [&](APFloat value) {
      bool losesInfo = false;
      value.convert(quad, APFloat::rmNearestTiesToEven, &losesInfo);
      return value;
    };
    const APFloat s = toQuad(APFloat(scale));
    APFloat error = APFloat::getZero(quad);
    APFloat magnitude = APFloat::getZero(quad);
    for (double w : weights) {
      APFloat exact = toQuad(APFloat(w));
      exact.multiply(s, APFloat::rmNearestTiesToEven);
      APFloat r = exact;
      bool losesInfo = false;
      r.convert(semantics, APFloat::rmNearestTiesToEven, &losesInfo);
      if (!r.isFinite())
        return std::nullopt;
      APFloat diff = exact;
      diff.subtract(toQuad(r), APFloat::rmNearestTiesToEven);
      error.add(abs(diff), APFloat::rmNearestTiesToEven);
      magnitude.add(abs(exact), APFloat::rmNearestTiesToEven);
      rounded.push_back(std::move(r));
    }
    APFloat budget = toQuad(APFloat(kRoundingBudget * unitRoundoff));
    budget.multiply(magnitude, APFloat::rmNearestTiesToEven);
    if (error.compare(budget) == APFloat::cmpGreaterThan)
      return std::nullopt;
    return rounded;
  }

  /// The bias check above: adding `shift` to `scaledBias` changes the rounded
  /// bias. +0 and -0 compare equal.
  bool showsShift(const APFloat &folded, double scaledBias) const {
    std::optional<APFloat> unshifted = round(scaledBias);
    return !unshifted || folded.compare(*unshifted) != APFloat::cmpEqual;
  }

private:
  const llvm::fltSemantics &semantics;
  double unitRoundoff;
};

/// The filter `weights` (output channel major) scaled by `scale` per output
/// channel and rounded to `type`, or std::nullopt if an output channel breaks
/// the precision contract.
std::optional<DenseElementsAttr> roundFilter(RankedTensorType type,
                                             ArrayRef<double> weights,
                                             ArrayRef<double> scale) {
  const FoldRounding rounding(type.getElementType());
  const size_t perChannel = weights.size() / scale.size();
  SmallVector<APFloat> rounded;
  rounded.reserve(weights.size());
  for (auto [c, s] : llvm::enumerate(scale)) {
    std::optional<SmallVector<APFloat>> channel =
        rounding.roundChannel(weights.slice(c * perChannel, perChannel), s);
    if (!channel)
      return std::nullopt;
    llvm::append_range(rounded, *channel);
  }
  return DenseElementsAttr::get(type, rounded);
}

/// The folded bias scaledBias + shift rounded to `type`, or std::nullopt if a
/// channel breaks the precision contract.
std::optional<DenseElementsAttr> roundBias(RankedTensorType type,
                                           ArrayRef<double> scaledBias,
                                           ArrayRef<double> shift) {
  const FoldRounding rounding(type.getElementType());
  SmallVector<APFloat> rounded;
  rounded.reserve(scaledBias.size());
  for (auto [a, t] : llvm::zip_equal(scaledBias, shift)) {
    std::optional<APFloat> r = rounding.round(a + t);
    if (!r || (t != 0.0 && !rounding.showsShift(*r, a)))
      return std::nullopt;
    rounded.push_back(std::move(*r));
  }
  return DenseElementsAttr::get(type, rounded);
}

/// True if `value` is read only as a DPS input of `user`, apart from
/// tensor.dim ops, which read only the shape that the fold preserves. A use as
/// `user`'s init would keep the original value alive after the rewrite.
bool feedsOnly(Value value, Operation *user) {
  auto dps = dyn_cast<DestinationStyleOpInterface>(user);
  return dps && llvm::all_of(value.getUses(), [&](OpOperand &use) {
           if (isa<tensor::DimOp>(use.getOwner()))
             return true;
           return use.getOwner() == user && !dps.isDpsInit(&use);
         });
}

/// A copy of `conv` reading `input`, `weights` and `bias` (null: none), with
/// `pads` in place of its own when given, inserted before `conv`. It keeps the
/// conv's init and result type, so its result shape is reified as before.
ConvOp createConvLike(PatternRewriter &rewriter, ConvOp conv, Value input,
                      Value weights, Value bias, ArrayAttr pads = {}) {
  rewriter.setInsertionPoint(conv);
  SmallVector<Value> operands{conv.getCtx(), input, weights};
  if (bias)
    operands.push_back(bias);
  operands.push_back(conv.getOutput());
  NamedAttrList attrs(conv->getAttrs());
  if (pads)
    attrs.set(conv.getPadsAttrName(), pads);
  return ConvOp::create(rewriter, conv.getLoc(), conv->getResultTypes(),
                        operands, attrs);
}

/// The new filter and bias payloads of one convolution; a null attribute
/// keeps the conv's current operand.
struct FoldedConv {
  DenseElementsAttr weights;
  DenseElementsAttr bias;
};

/// Output-side fold. A convolution is linear in its weights per output
/// channel, so a per-channel affine map applied to its output moves into the
/// conv: scale[c] multiplies output channel c of the filter and the bias,
/// and shift[c] is added to the bias. Because the map distributes over a sum,
/// the same holds through an add of two convolutions: both filters and biases
/// are scaled and the shift is added once, to one of the two biases.
///
/// `consumer` applies the map to `input`; `readAffine` reads its constant
/// parameters for the consumer's result type, or returns std::nullopt if they
/// are not readable. The patterns below are the sources of such a map. Like
/// any weight fold, a zero scale makes the channel exactly the shift even
/// where the unfolded conv output would have been inf or NaN.
///
/// Before:
///   %a = hip.conv(%ctx) ins(%x, %wa : ..., tensor<128x128x3x3xf32>) ...
///   %b = hip.conv(%ctx) ins(%y, %wb : ..., tensor<128x384x3x3xf32>) ...
///   %s = hip.add(%ctx) ins(%a, %b : ...) ...
///   %n = hip.batch_norm(%ctx) ins(%s, %gamma, %beta, %mean, %var : ...) ...
///   %r = hip.max(%ctx) ins(%n, %zero : ...) ...
/// After:
///   %wa2 = hip.constant {value = dense<scale * wa>} : tensor<128x128x3x3xf32>
///   %t   = hip.constant {value = dense<shift>} : tensor<128xf32>
///   %a = hip.conv(%ctx) ins(%x, %wa2, %t : ...) ...
///   %wb2 = hip.constant {value = dense<scale * wb>} : tensor<128x384x3x3xf32>
///   %b = hip.conv(%ctx) ins(%y, %wb2 : ...) ...
///   %s = hip.add(%ctx) ins(%a, %b : ...) ...
///   %r = hip.max(%ctx) ins(%s, %zero : ...) ...
///
/// Only the channel dim must be static: batch and spatial dims may be dynamic,
/// and each rewritten conv keeps its init and result type. Every intermediate
/// result must feed nothing but the next op on the path to the consumer, since
/// the rescaled convolutions no longer produce the original values. Shape
/// queries (tensor.dim) are the exception: the fold preserves every shape, so
/// they are moved to the rewritten conv.
LogicalResult foldChannelAffineIntoConv(
    PatternRewriter &rewriter, Operation *consumer, Value input,
    function_ref<std::optional<ChannelAffine>(RankedTensorType)> readAffine) {
  if (consumer->getNumResults() != 1)
    return rewriter.notifyMatchFailure(consumer, "expected tensor mode");
  auto resultType =
      dyn_cast<RankedTensorType>(consumer->getResult(0).getType());
  if (!resultType || resultType.getRank() < 3 || resultType.isDynamicDim(1) ||
      input.getType() != resultType ||
      !isFoldableFloat(resultType.getElementType()))
    return rewriter.notifyMatchFailure(
        consumer, "expected float NC... input with a static channel dim, "
                  "of the result type");
  const int64_t channels = resultType.getDimSize(1);

  // Collect the convolutions producing the input, directly or through one add
  // whose operands are both convolutions of the result type.
  SmallVector<ConvOp, 2> convs;
  AddOp add;
  if (!feedsOnly(input, consumer))
    return rewriter.notifyMatchFailure(consumer, "input has other consumers");
  if (auto conv = input.getDefiningOp<ConvOp>()) {
    convs.push_back(conv);
  } else if ((add = input.getDefiningOp<AddOp>())) {
    if (add->getNumResults() != 1)
      return rewriter.notifyMatchFailure(consumer, "expected tensor-mode add");
    for (Value operand : {add.getLhs(), add.getRhs()}) {
      auto conv = operand.getDefiningOp<ConvOp>();
      if (!conv || operand.getType() != resultType || !feedsOnly(operand, add))
        return rewriter.notifyMatchFailure(
            consumer, "add operand is not a single-use conv of the same type");
      convs.push_back(conv);
    }
    if (convs[0] == convs[1])
      return rewriter.notifyMatchFailure(consumer, "add of a conv to itself");
  } else {
    return rewriter.notifyMatchFailure(consumer,
                                       "input is not a conv or an add");
  }

  auto biasType =
      RankedTensorType::get({channels}, resultType.getElementType());
  for (ConvOp conv : convs) {
    if (conv->getNumResults() != 1 ||
        conv->getResult(0).getType() != resultType)
      return rewriter.notifyMatchFailure(consumer,
                                         "conv result does not match");
    auto weightType = dyn_cast<RankedTensorType>(conv.getWeights().getType());
    if (!weightType || !weightType.hasStaticShape() ||
        weightType.getDimSize(0) != channels ||
        weightType.getElementType() != resultType.getElementType())
      return rewriter.notifyMatchFailure(consumer, "unexpected conv filter");
    if (Value bias = conv.getBias(); bias && bias.getType() != biasType)
      return rewriter.notifyMatchFailure(consumer, "unexpected conv bias");
  }

  std::optional<ChannelAffine> affine = readAffine(resultType);
  if (!affine)
    return rewriter.notifyMatchFailure(consumer,
                                       "per-channel parameters not readable");
  const bool scales =
      llvm::any_of(affine->scale, [](double s) { return s != 1.0; });
  const bool shifts =
      llvm::any_of(affine->shift, [](double t) { return t != 0.0; });

  // The shift is added once: through an add, the second conv's output is
  // summed with the first's, so a shift on both would count it twice. It goes
  // to a conv without a bias if there is one, where no bias can absorb it
  // (see FoldRounding).
  const auto *shiftTarget =
      llvm::find_if(convs, [](ConvOp conv) { return !conv.getBias(); });
  const size_t shiftIndex =
      shiftTarget == convs.end() ? 0 : shiftTarget - convs.begin();

  // Compute every new payload before touching the IR, so a filter or bias that
  // is not readable or breaks the precision contract (FoldRounding) leaves the
  // IR unchanged. A filter or bias is read only when it changes.
  SmallVector<FoldedConv, 2> folded;
  for (auto [index, conv] : llvm::enumerate(convs)) {
    FoldedConv &out = folded.emplace_back();
    if (scales) {
      auto weightType = cast<RankedTensorType>(conv.getWeights().getType());
      auto weightConst = conv.getWeights().getDefiningOp<ConstantOp>();
      std::optional<SmallVector<double>> weights =
          weightConst ? readFloats(weightConst, weightType) : std::nullopt;
      if (!weights)
        return rewriter.notifyMatchFailure(consumer,
                                           "conv filter is not readable");
      std::optional<DenseElementsAttr> attr =
          roundFilter(weightType, *weights, affine->scale);
      if (!attr)
        return rewriter.notifyMatchFailure(
            consumer, "folded filter overflows or underflows");
      out.weights = *attr;
    }

    const bool addsShift = shifts && index == shiftIndex;
    if (!addsShift && !(scales && conv.getBias()))
      continue;
    SmallVector<double> scaledBias(channels, 0.0);
    if (Value bias = conv.getBias()) {
      std::optional<SmallVector<double>> oldBias = readVector(bias, channels);
      if (!oldBias)
        return rewriter.notifyMatchFailure(consumer,
                                           "conv bias is not readable");
      for (int64_t c : llvm::seq<int64_t>(channels))
        scaledBias[c] = (*oldBias)[c] * affine->scale[c];
    }
    const SmallVector<double> shift =
        addsShift ? affine->shift : SmallVector<double>(channels, 0.0);
    std::optional<DenseElementsAttr> attr =
        roundBias(biasType, scaledBias, shift);
    if (!attr)
      return rewriter.notifyMatchFailure(
          consumer, "folded bias overflows or absorbs the shift");
    out.bias = *attr;
  }

  SmallVector<Value, 2> replacements;
  for (auto [conv, payload] : llvm::zip_equal(convs, folded)) {
    if (!payload.weights && !payload.bias) {
      replacements.push_back(conv->getResult(0));
      continue;
    }
    rewriter.setInsertionPoint(conv);
    Location loc = conv.getLoc();
    Value weights = conv.getWeights();
    if (payload.weights)
      weights = ConstantOp::create(rewriter, loc,
                                   cast<RankedTensorType>(weights.getType()),
                                   payload.weights)
                    .getResult();
    Value bias = conv.getBias();
    if (payload.bias)
      bias =
          ConstantOp::create(rewriter, loc, biasType, payload.bias).getResult();
    ConvOp rewritten =
        createConvLike(rewriter, conv, conv.getInput(), weights, bias);
    // The remaining tensor.dim users read a shape the rewrite preserves.
    rewriter.replaceAllUsesExcept(conv->getResult(0), rewritten->getResult(0),
                                  add ? add.getOperation() : consumer);
    replacements.push_back(rewritten->getResult(0));
  }

  Value result;
  if (add) {
    rewriter.modifyOpInPlace(add, [&] {
      add.getLhsMutable().assign(replacements[0]);
      add.getRhsMutable().assign(replacements[1]);
    });
    result = add->getResult(0);
  } else {
    result = replacements[0];
  }
  rewriter.replaceOp(consumer, result);
  for (auto [conv, payload] : llvm::zip_equal(convs, folded))
    if (payload.weights || payload.bias)
      rewriter.eraseOp(conv);
  return success();
}

/// Source: an inference hip.batch_norm with constant parameters,
/// scale = gamma / sqrt(var + eps), shift = beta - mean * scale.
struct BatchNormIntoConv : public OpRewritePattern<BatchNormOp> {
  using OpRewritePattern<BatchNormOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(BatchNormOp op,
                                PatternRewriter &rewriter) const override {
    return foldChannelAffineIntoConv(
        rewriter, op, op.getInput(),
        [&](RankedTensorType type) -> std::optional<ChannelAffine> {
          const int64_t channels = type.getDimSize(1);
          std::optional<SmallVector<double>> gamma =
              readVector(op.getScale(), channels);
          std::optional<SmallVector<double>> beta =
              readVector(op.getBias(), channels);
          std::optional<SmallVector<double>> mean =
              readVector(op.getMean(), channels);
          std::optional<SmallVector<double>> var =
              readVector(op.getVariance(), channels);
          if (!gamma || !beta || !mean || !var)
            return std::nullopt;
          const double epsilon = op.getEpsilon().convertToDouble();
          ChannelAffine affine{SmallVector<double>(channels),
                               SmallVector<double>(channels)};
          for (int64_t c : llvm::seq<int64_t>(channels)) {
            affine.scale[c] = (*gamma)[c] / std::sqrt((*var)[c] + epsilon);
            affine.shift[c] = (*beta)[c] - (*mean)[c] * affine.scale[c];
          }
          return affine;
        });
  }
};

/// Source: a hip.mul (`IsScale`: scale = the constant, shift = 0) or a hip.add
/// (scale = 1, shift = the constant) of a conv output and a constant that
/// broadcasts along the channel axis only ([C, 1, 1], [1, C, 1, 1], or a
/// scalar), e.g. a layer scale. A mul followed by an add folds in two steps,
/// since the first fold leaves a conv that feeds the add directly.
template <typename BinaryOp, bool IsScale>
struct ChannelConstantIntoConv : public OpRewritePattern<BinaryOp> {
  using OpRewritePattern<BinaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(BinaryOp op,
                                PatternRewriter &rewriter) const override {
    Value input = op.getLhs();
    Value constant = op.getRhs();
    if (input.getDefiningOp<ConstantOp>())
      std::swap(input, constant);
    if (!constant.getDefiningOp<ConstantOp>())
      return rewriter.notifyMatchFailure(op, "no constant operand");
    return foldChannelAffineIntoConv(
        rewriter, op, input,
        [&](RankedTensorType type) -> std::optional<ChannelAffine> {
          std::optional<SmallVector<double>> values =
              readChannelBroadcast(constant, type);
          if (!values)
            return std::nullopt;
          const int64_t channels = type.getDimSize(1);
          if constexpr (IsScale)
            return ChannelAffine{std::move(*values),
                                 SmallVector<double>(channels, 0.0)};
          return ChannelAffine{SmallVector<double>(channels, 1.0),
                               std::move(*values)};
        });
  }
};

/// The payload of a constant tensor: an inline or file-backed hip.constant,
/// or an arith.constant. Memory-address carriers are not read.
std::optional<DenseElementsAttr> readConstantElements(Value value) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || !type.hasStaticShape())
    return std::nullopt;
  if (auto constant = value.getDefiningOp<ConstantOp>()) {
    FailureOr<DenseElementsAttr> data = readConstantData(constant, type);
    if (failed(data))
      return std::nullopt;
    return *data;
  }
  DenseElementsAttr attr;
  if (matchPattern(value, m_Constant(&attr)))
    return attr;
  return std::nullopt;
}

/// The integers of a constant rank-0 or rank-1 i32 / i64 tensor, read as
/// readConstantElements reads it.
std::optional<SmallVector<int64_t>> readConstantInts(Value value) {
  std::optional<DenseElementsAttr> data = readConstantElements(value);
  SmallVector<int64_t> values;
  if (!data || !parseDenseIntElements(*data, values))
    return std::nullopt;
  return values;
}

/// True if a hip.pad fill operand is absent (the default 0) or a constant
/// zero; -0.0 also counts, since a padded cell only ever multiplies a weight.
bool isZeroFill(Value fill) {
  if (!fill)
    return true;
  std::optional<DenseElementsAttr> data = readConstantElements(fill);
  if (!data || data->getNumElements() != 1)
    return false;
  if (isa<FloatType>(data->getElementType()))
    return (*data->getValues<APFloat>().begin()).isZero();
  if (data->getElementType().isInteger())
    return (*data->getValues<APInt>().begin()).isZero();
  return false;
}

/// Input-side fold. A convolution reads zero at every padded position, so a
/// constant zero hip.pad of only the spatial dims, whose sole consumer is the
/// conv's input, folds into the conv's own pads: each side's amount is added
/// to that side's conv pad. Begin and end pads stay separate, so an
/// asymmetric pad (e.g. end-only, as for "same" padding of a stride-2 conv)
/// folds as well. The conv's output extents are unchanged: the padded input
/// size they derive from is the same.
///
/// Before:
///   %p = hip.pad(%ctx) ins(%x, %pads : tensor<?x32x112x112xf16>,
///                                      tensor<8xi64>)   // [0,0,0,0, 0,0,1,1]
///          cval(%zero : tensor<f16>) outs(%e : tensor<?x32x113x113xf16>)
///   %n = tensor.dim %p, %c0 : tensor<?x32x113x113xf16>
///   %i = tensor.empty(%n) : tensor<?x32x56x56xf16>
///   %y = hip.conv(%ctx) ins(%p, %w : ...) outs(%i : tensor<?x32x56x56xf16>)
///          {pads = [0, 0, 0, 0], strides = [2, 2], ...}
/// After:
///   %n = tensor.dim %x, %c0 : tensor<?x32x112x112xf16>
///   %i = tensor.empty(%n) : tensor<?x32x56x56xf16>
///   %y = hip.conv(%ctx) ins(%x, %w : ...) outs(%i : tensor<?x32x56x56xf16>)
///          {pads = [0, 0, 1, 1], strides = [2, 2], ...}
///
/// The pad amounts, its axes and its fill must be constants, every amount
/// non-negative (a negative one crops), and the batch and channel amounts
/// zero. Batch and spatial dims may be dynamic. tensor.dim users of the pad
/// result move to the pad's input on unpadded dims; on a padded dim they
/// become the static padded size, and a dynamic padded dim with a tensor.dim
/// user is not folded.
struct PadIntoConv : public OpRewritePattern<ConvOp> {
  using OpRewritePattern<ConvOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ConvOp conv,
                                PatternRewriter &rewriter) const override {
    auto pad = conv.getInput().getDefiningOp<PadOp>();
    if (!pad || pad->getNumResults() != 1 || conv->getNumResults() != 1)
      return rewriter.notifyMatchFailure(conv, "input is not a tensor hip.pad");
    Value padded = pad->getResult(0);
    if (!feedsOnly(padded, conv) || conv.getWeights() == padded ||
        conv.getBias() == padded)
      return rewriter.notifyMatchFailure(
          conv, "pad result is read other than as the conv input");
    if (pad.getMode() != "constant" || !isZeroFill(pad.getConstantValue()))
      return rewriter.notifyMatchFailure(conv, "not a constant zero pad");
    auto paddedType = dyn_cast<RankedTensorType>(padded.getType());
    if (!paddedType || paddedType.getRank() < 3)
      return rewriter.notifyMatchFailure(conv, "expected a ranked NC... pad");
    const int64_t rank = paddedType.getRank();
    const int64_t spatialRank = rank - 2;

    // The padded axes: the constant `axes` operand, or every axis when it is
    // absent or empty.
    SmallVector<int64_t> axes;
    if (Value axesOperand = pad.getAxes()) {
      std::optional<SmallVector<int64_t>> values =
          readConstantInts(axesOperand);
      if (!values)
        return rewriter.notifyMatchFailure(conv, "pad axes not constant");
      axes = std::move(*values);
    }
    if (axes.empty())
      llvm::append_range(axes, llvm::seq<int64_t>(rank));
    std::optional<SmallVector<int64_t>> amounts =
        readConstantInts(pad.getPads());
    if (!amounts || amounts->size() != 2 * axes.size())
      return rewriter.notifyMatchFailure(conv, "pad amounts not constant");
    SmallVector<int64_t> begin(rank, 0), end(rank, 0);
    SmallVector<bool> seen(rank, false);
    for (auto [index, axis] : llvm::enumerate(axes)) {
      if (axis < 0)
        axis += rank;
      if (axis < 0 || axis >= rank || seen[axis])
        return rewriter.notifyMatchFailure(conv, "invalid pad axes");
      seen[axis] = true;
      begin[axis] = (*amounts)[index];
      end[axis] = (*amounts)[axes.size() + index];
    }
    if (llvm::any_of(llvm::concat<int64_t>(begin, end),
                     [](int64_t amount) { return amount < 0; }))
      return rewriter.notifyMatchFailure(conv, "pad crops");
    if (begin[0] || end[0] || begin[1] || end[1])
      return rewriter.notifyMatchFailure(conv, "pad on batch or channels");

    ArrayAttr convPads = conv.getPads();
    if (static_cast<int64_t>(convPads.size()) != 2 * spatialRank)
      return rewriter.notifyMatchFailure(conv, "unexpected conv pads");
    auto convPad = [&](int64_t index) {
      return cast<IntegerAttr>(convPads[index]).getInt();
    };
    SmallVector<int64_t> pads;
    for (int64_t i : llvm::seq<int64_t>(spatialRank))
      pads.push_back(convPad(i) + begin[2 + i]);
    for (int64_t i : llvm::seq<int64_t>(spatialRank))
      pads.push_back(convPad(spatialRank + i) + end[2 + i]);

    // Check every shape query before touching the IR.
    SmallVector<std::pair<tensor::DimOp, int64_t>> dims;
    for (Operation *user : padded.getUsers()) {
      auto dim = dyn_cast<tensor::DimOp>(user);
      if (!dim)
        continue;
      std::optional<int64_t> axis = dim.getConstantIndex();
      if (!axis || *axis < 0 || *axis >= rank)
        return rewriter.notifyMatchFailure(conv, "non-constant tensor.dim");
      if ((begin[*axis] || end[*axis]) && paddedType.isDynamicDim(*axis))
        return rewriter.notifyMatchFailure(
            conv, "shape query of a dynamic padded dim");
      dims.emplace_back(dim, *axis);
    }

    Value input = pad.getData();
    for (auto [dim, axis] : dims) {
      if (begin[axis] || end[axis]) {
        rewriter.setInsertionPoint(dim);
        rewriter.replaceOpWithNewOp<arith::ConstantIndexOp>(
            dim, paddedType.getDimSize(axis));
        continue;
      }
      tensor::DimOp query = dim;
      rewriter.modifyOpInPlace(query,
                               [&] { query.getSourceMutable().assign(input); });
    }
    ConvOp rewritten =
        createConvLike(rewriter, conv, input, conv.getWeights(), conv.getBias(),
                       rewriter.getI64ArrayAttr(pads));
    rewriter.replaceOp(conv, rewritten->getResults());
    rewriter.eraseOp(pad);
    return success();
  }
};

struct FoldIntoConvPass : public impl::FoldIntoConvPassBase<FoldIntoConvPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<
        BatchNormIntoConv, ChannelConstantIntoConv<MulOp, /*IsScale=*/true>,
        ChannelConstantIntoConv<AddOp, /*IsScale=*/false>, PadIntoConv>(
        &getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::hip
