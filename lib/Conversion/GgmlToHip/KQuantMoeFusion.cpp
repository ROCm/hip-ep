/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- KQuantMoeFusion.cpp - Packed routed MoE fusions ---------*- C++ -*-===//
//
// A mixture of experts' down projections, each route times its routing
// weight, and the routes added in order, as hip.kquant_mul_mat_id_weighted_
// sum_q8_1: one call instead of a projection, a product and a chain of sums
// over planes of it; the experts' biases joined to their products; a row's
// rescaling by a power of two of its magnitude before its quantization as
// hip.quantize_q8_1_row_scaled; and a shared expert's gated output added where
// the routed sum is written.
//
//===----------------------------------------------------------------------===//

#include "GgmlToHipUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/Sequence.h"

namespace mlir {
namespace hip {
namespace {

constexpr int64_t kMaximumSelectedExperts = 16;

static bool hasOnlySemanticUseBy(Value value, Operation *consumer) {
  bool foundConsumer = false;
  for (OpOperand &use : value.getUses()) {
    if (use.getOwner() == consumer) {
      if (foundConsumer)
        return false;
      foundConsumer = true;
      continue;
    }
    auto dim = dyn_cast<tensor::DimOp>(use.getOwner());
    if (!dim || dim.getSource() != value ||
        !getConstantIntValue(dim.getIndex()))
      return false;
  }
  return foundConsumer;
}

static bool hasSingleNonShapeUse(Value value) {
  unsigned count = 0;
  for (OpOperand &use : value.getUses()) {
    auto dim = dyn_cast<tensor::DimOp>(use.getOwner());
    if (dim && dim.getSource() == value && getConstantIntValue(dim.getIndex()))
      continue;
    ++count;
  }
  return count == 1;
}

static bool hasNonShapeUseCount(Value value, unsigned expected) {
  unsigned count = 0;
  for (OpOperand &use : value.getUses()) {
    auto dim = dyn_cast<tensor::DimOp>(use.getOwner());
    if (dim && dim.getSource() == value && getConstantIntValue(dim.getIndex()))
      continue;
    ++count;
  }
  return count == expected;
}

static void replaceShapeOnlyUses(PatternRewriter &rewriter, Value value,
                                 Value tokenSource) {
  SmallVector<tensor::DimOp> dimensions;
  for (OpOperand &use : value.getUses()) {
    if (auto dim = dyn_cast<tensor::DimOp>(use.getOwner()))
      dimensions.push_back(dim);
  }
  auto type = cast<RankedTensorType>(value.getType());
  for (tensor::DimOp dim : dimensions) {
    const int64_t dimension = *getConstantIntValue(dim.getIndex());
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(dim);
    Value replacement;
    if (type.isDynamicDim(dimension)) {
      replacement = tensor::DimOp::create(rewriter, dim.getLoc(), tokenSource,
                                          /*index=*/1);
    } else {
      replacement = arith::ConstantIndexOp::create(rewriter, dim.getLoc(),
                                                   type.getDimSize(dimension));
    }
    rewriter.replaceOp(dim, replacement);
  }
}

static FailureOr<SmallVector<Value>>
collectOrderedAddLeaves(AddOp root, SmallVectorImpl<AddOp> &adds) {
  SmallVector<Value> reverseTail;
  AddOp current = root;
  while (true) {
    adds.push_back(current);
    auto lhsAdd = current.getLhs().getDefiningOp<AddOp>();
    if (!lhsAdd) {
      SmallVector<Value> leaves{current.getLhs(), current.getRhs()};
      leaves.append(reverseTail.rbegin(), reverseTail.rend());
      return leaves;
    }
    if (!hasOnlySemanticUseBy(lhsAdd.getResultTensors().front(), current))
      return failure();
    reverseTail.push_back(current.getRhs());
    current = lhsAdd;
  }
}

static bool isCanonicalRouteSlice(Value value, Value weighted, int64_t route,
                                  RankedTensorType resultType) {
  auto expand = value.getDefiningOp<tensor::ExpandShapeOp>();
  if (!expand || expand.getResult().getType() != resultType ||
      !hasSingleNonShapeUse(expand.getResult()))
    return false;
  auto slice = expand.getSrc().getDefiningOp<tensor::ExtractSliceOp>();
  if (!slice || slice.getSource() != weighted ||
      !hasOnlySemanticUseBy(slice.getResult(), expand))
    return false;
  // [T, N], or [N] when the token extent is statically one (a decode step
  // compiled for its sizes drops it).
  auto sliceType = dyn_cast<RankedTensorType>(slice.getResult().getType());
  const bool oneToken = sliceType && sliceType.getRank() == 1 &&
                        resultType.getDimSize(2) == 1 &&
                        sliceType.getDimSize(0) == resultType.getDimSize(3);
  if (!sliceType || sliceType.getElementType() != resultType.getElementType() ||
      (!oneToken && (sliceType.getRank() != 2 ||
                     sliceType.getDimSize(0) != resultType.getDimSize(2) ||
                     sliceType.getDimSize(1) != resultType.getDimSize(3))))
    return false;

  ArrayRef<int64_t> offsets = slice.getStaticOffsets();
  ArrayRef<int64_t> sizes = slice.getStaticSizes();
  ArrayRef<int64_t> strides = slice.getStaticStrides();
  if (offsets.size() != 4 || offsets[0] != 0 || offsets[1] != 0 ||
      offsets[2] != route || offsets[3] != 0 || sizes.size() != 4 ||
      sizes[0] != 1 || sizes[2] != 1 || sizes[3] != resultType.getDimSize(3) ||
      strides.size() != 4 ||
      !llvm::all_of(strides, [](int64_t stride) { return stride == 1; })) {
    return false;
  }

  // A dynamic result type alone does not prove that the slice covers every
  // token. Require the dynamic size operand to be the source tensor's token
  // extent; otherwise a proper prefix could be incorrectly fused as a full
  // routed reduction.
  if (!ShapedType::isDynamic(sizes[1]))
    return sizes[1] == cast<RankedTensorType>(weighted.getType()).getDimSize(1);
  ArrayRef<OpFoldResult> mixedSizes = slice.getMixedSizes();
  if (mixedSizes.size() != 4)
    return false;
  Value dynamicTokenSize = llvm::dyn_cast_if_present<Value>(mixedSizes[1]);
  auto tokenDim = dynamicTokenSize
                      ? dynamicTokenSize.getDefiningOp<tensor::DimOp>()
                      : tensor::DimOp{};
  return tokenDim && tokenDim.getSource() == weighted &&
         getConstantIntValue(tokenDim.getIndex()) == 1;
}

/// The routing weights [1, 1, T, S] the product reads as [1, T, S, 1]: the
/// value a reshape-like op made that from, else that value regrouped.
static Value routeWeightsOf(PatternRewriter &rewriter, Value reshaped,
                            RankedTensorType idsType) {
  auto wanted =
      RankedTensorType::get(idsType.getShape(), rewriter.getF32Type());
  Operation *producer = reshaped.getDefiningOp();
  if (producer &&
      isa<tensor::ReshapeOp, tensor::ExpandShapeOp, tensor::CollapseShapeOp>(
          producer) &&
      producer->getOperand(0).getType() == wanted)
    return producer->getOperand(0);
  auto type = cast<RankedTensorType>(reshaped.getType());
  Location loc = reshaped.getLoc();
  // [1, T, S, 1] -> [T, S] -> [1, 1, T, S]: the same elements in order.
  auto flat = RankedTensorType::get({type.getDimSize(1), type.getDimSize(2)},
                                    rewriter.getF32Type());
  Value collapsed = tensor::CollapseShapeOp::create(
      rewriter, loc, flat, reshaped,
      SmallVector<ReassociationIndices>{{0, 1}, {2, 3}});
  SmallVector<OpFoldResult> shape = {rewriter.getIndexAttr(1),
                                     rewriter.getIndexAttr(1)};
  shape.push_back(
      type.isDynamicDim(1)
          ? OpFoldResult(
                tensor::DimOp::create(rewriter, loc, reshaped, 1).getResult())
          : OpFoldResult(rewriter.getIndexAttr(type.getDimSize(1))));
  shape.push_back(rewriter.getIndexAttr(type.getDimSize(2)));
  return tensor::ExpandShapeOp::create(
      rewriter, loc, wanted, collapsed,
      SmallVector<ReassociationIndices>{{0, 1, 2}, {3}}, shape);
}

/// An expert-indexed product, or one scaled by a factor (see
/// FuseKQuantMoeWeightedSum).
static bool isProjection(Value value) {
  if (value.getDefiningOp<KQuantMulMatIdQ8_1Op>())
    return true;
  auto scaling = value.getDefiningOp<MulOp>();
  return scaling && (scaling.getLhs().getDefiningOp<KQuantMulMatIdQ8_1Op>() ||
                     scaling.getRhs().getDefiningOp<KQuantMulMatIdQ8_1Op>());
}

/// Recognize the left-associated reduction over the selected experts emitted
/// by the captured GGML graph. The fused target keeps the same slot ordering;
/// it is not a reassociative reduction.
struct FuseKQuantMoeWeightedSum final : OpRewritePattern<AddOp> {
  explicit FuseKQuantMoeWeightedSum(MLIRContext *context)
      : OpRewritePattern<AddOp>(context, PatternBenefit(2)) {}

  LogicalResult matchAndRewrite(AddOp root,
                                PatternRewriter &rewriter) const override {
    if (root.getResultTensors().size() != 1)
      return failure();
    auto outputType =
        dyn_cast<RankedTensorType>(root.getResultTensors().front().getType());
    if (!outputType || outputType.getRank() != 4 ||
        !outputType.getElementType().isF32() || outputType.getDimSize(0) != 1 ||
        outputType.getDimSize(1) != 1)
      return failure();

    SmallVector<AddOp> adds;
    FailureOr<SmallVector<Value>> leaves = collectOrderedAddLeaves(root, adds);
    if (failed(leaves) || leaves->size() < 2 ||
        static_cast<int64_t>(leaves->size()) > kMaximumSelectedExperts ||
        adds.size() != leaves->size() - 1)
      return failure();
    const int64_t selectedExperts = static_cast<int64_t>(leaves->size());
    for (AddOp add : adds) {
      if (add.getCtx() != root.getCtx() || add.getResultTensors().size() != 1 ||
          add.getResultTensors().front().getType() != outputType)
        return failure();
    }

    auto firstExpand = (*leaves)[0].getDefiningOp<tensor::ExpandShapeOp>();
    auto firstSlice =
        firstExpand
            ? firstExpand.getSrc().getDefiningOp<tensor::ExtractSliceOp>()
            : tensor::ExtractSliceOp{};
    if (!firstSlice)
      return failure();
    Value weighted = firstSlice.getSource();
    auto weightedType = dyn_cast<RankedTensorType>(weighted.getType());
    if (!weightedType || weightedType.getRank() != 4 ||
        !weightedType.getElementType().isF32() ||
        weightedType.getDimSize(0) != 1 ||
        weightedType.getDimSize(1) != outputType.getDimSize(2) ||
        weightedType.getDimSize(2) != selectedExperts ||
        weightedType.getDimSize(3) != outputType.getDimSize(3))
      return failure();
    for (int64_t route : llvm::seq<int64_t>(selectedExperts)) {
      if (!isCanonicalRouteSlice((*leaves)[route], weighted, route, outputType))
        return failure();
    }

    auto multiply = weighted.getDefiningOp<MulOp>();
    if (!multiply || multiply.getCtx() != root.getCtx() ||
        multiply.getResultTensors().size() != 1 ||
        !hasNonShapeUseCount(weighted, selectedExperts))
      return failure();
    // One factor is the experts' projection, the other the routing weights
    // [1, T, S, 1]. The projection may itself be scaled per route first
    // (hip.quantize_q8_1_row_scaled's divisors multiplied back): those scales
    // then join the routing weights.
    Value projected = multiply.getLhs();
    Value reshapedWeights = multiply.getRhs();
    if (!isProjection(projected))
      std::swap(projected, reshapedWeights);
    MulOp scaling;
    Value routeScales;
    if (auto inner = projected.getDefiningOp<MulOp>()) {
      Value product = inner.getLhs();
      Value scales = inner.getRhs();
      if (!product.getDefiningOp<KQuantMulMatIdQ8_1Op>())
        std::swap(product, scales);
      if (inner.getCtx() != root.getCtx() ||
          inner.getResultTensors().size() != 1 ||
          inner.getResultTensors().front().getType() != weightedType ||
          scales.getType() != reshapedWeights.getType() ||
          !hasOnlySemanticUseBy(projected, multiply))
        return failure();
      scaling = inner;
      routeScales = scales;
      projected = product;
    }
    auto down = projected.getDefiningOp<KQuantMulMatIdQ8_1Op>();
    auto reshapedWeightsType =
        dyn_cast<RankedTensorType>(reshapedWeights.getType());
    if (!down || down.getCtx() != root.getCtx() ||
        down.getResultTensors().size() != 1 ||
        down.getResultTensors().front().getType() != weightedType ||
        !hasOnlySemanticUseBy(projected, scaling ? scaling.getOperation()
                                                 : multiply.getOperation()) ||
        !reshapedWeightsType || reshapedWeightsType.getRank() != 4 ||
        !reshapedWeightsType.getElementType().isF32() ||
        reshapedWeightsType.getDimSize(0) != 1 ||
        reshapedWeightsType.getDimSize(1) != outputType.getDimSize(2) ||
        reshapedWeightsType.getDimSize(2) != selectedExperts ||
        reshapedWeightsType.getDimSize(3) != 1)
      return failure();
    if (outputType.getDimSize(3) != static_cast<int64_t>(down.getN()))
      return failure();
    // A row per route: the down projection reads the routes' own activations.
    auto idsType = dyn_cast<RankedTensorType>(down.getExpertIds().getType());
    auto q8Type =
        dyn_cast<RankedTensorType>(down.getQuantizedActivation().getType());
    if (!idsType || !q8Type || q8Type.getRank() != 4 ||
        q8Type.getDimSize(1) != outputType.getDimSize(2) ||
        q8Type.getDimSize(2) != selectedExperts ||
        idsType.getDimSize(3) != selectedExperts)
      return failure();

    Value quantizedActivation = down.getQuantizedActivation();
    if (scaling) {
      // A power of two times a weight is exact, so scaling the weights
      // instead of the products changes no product. The divisors' producer
      // multiplies them when it can read the weights.
      auto divisors = routeScales.getDefiningOp<QuantizeQ8_1RowScaledOp>();
      auto function = root->getParentOfType<func::FuncOp>();
      if (divisors && !divisors.getMultipliers() &&
          routeScales == divisors.getResultTensors()[1] &&
          hasSingleNonShapeUse(routeScales) && function &&
          DominanceInfo(function).properlyDominates(reshapedWeights,
                                                    divisors)) {
        rewriter.modifyOpInPlace(divisors, [&] {
          divisors.getMultipliersMutable().assign(reshapedWeights);
        });
        reshapedWeights = routeScales;
      } else {
        Value init = createGgmlEmptyTensor(
            rewriter, scaling.getLoc(), reshapedWeightsType, reshapedWeights);
        if (!init)
          return failure();
        reshapedWeights =
            MulOp::create(rewriter, scaling.getLoc(), root.getCtx(),
                          routeScales, reshapedWeights, init)
                .getResultTensors()
                .front();
      }
    }
    Value routeWeights = routeWeightsOf(rewriter, reshapedWeights, idsType);
    // The experts' bias, when the projection carries one, goes along: it is
    // added before the routing weights.
    auto fused = KQuantMulMatIdWeightedSumQ8_1Op::create(
        rewriter, root.getLoc(), root.getCtx(), quantizedActivation,
        down.getPackedWeights(), down.getExpertIds(), routeWeights,
        down.getBias(), Value(), Value(), /*shared_activation=*/Value(),
        /*shared_weights=*/Value(), /*expert_scale=*/Value(), root.getOutput(),
        down.getKAttr(), down.getNAttr(), down.getExpertCountAttr(),
        down.getFormatAttr());
    for (NamedAttribute attribute : root->getAttrs()) {
      if (attribute.getName().getValue().starts_with("ggml."))
        fused->setAttr(attribute.getName(), attribute.getValue());
    }
    rewriter.replaceOp(root, fused.getResultTensors());

    // Destination-style operations retain write effects even after their
    // tensor results become dead. The match above proves this complete region,
    // so erase its consumers before its producers instead of relying on DCE.
    for (size_t index : llvm::seq<size_t>(1, adds.size())) {
      replaceShapeOnlyUses(rewriter, adds[index].getResultTensors().front(),
                           quantizedActivation);
      rewriter.eraseOp(adds[index]);
    }
    for (Value leaf : *leaves) {
      auto expand = leaf.getDefiningOp<tensor::ExpandShapeOp>();
      auto slice = expand.getSrc().getDefiningOp<tensor::ExtractSliceOp>();
      replaceShapeOnlyUses(rewriter, expand.getResult(), quantizedActivation);
      rewriter.eraseOp(expand);
      replaceShapeOnlyUses(rewriter, slice.getResult(), quantizedActivation);
      rewriter.eraseOp(slice);
    }
    replaceShapeOnlyUses(rewriter, multiply.getResultTensors().front(),
                         quantizedActivation);
    rewriter.eraseOp(multiply);
    if (scaling) {
      replaceShapeOnlyUses(rewriter, scaling.getResultTensors().front(),
                           quantizedActivation);
      rewriter.eraseOp(scaling);
    }
    replaceShapeOnlyUses(rewriter, down.getResultTensors().front(),
                         quantizedActivation);
    rewriter.eraseOp(down);
    return success();
  }
};

/// The single F32 value of a splat constant.
static std::optional<float> splatValue(Value value) {
  auto constant = value.getDefiningOp<ConstantOp>();
  if (!constant || !constant.getValue())
    return std::nullopt;
  auto elements = dyn_cast<DenseFPElementsAttr>(*constant.getValue());
  if (!elements || !elements.isSplat() || !elements.getElementType().isF32())
    return std::nullopt;
  return elements.getSplatValue<APFloat>().convertToFloat();
}

/// `value` = hip.mul(input, constant) in either order: the input and the
/// constant.
static std::optional<std::pair<Value, float>> scaledBy(Value value) {
  auto multiply = value.getDefiningOp<MulOp>();
  if (!multiply || multiply.getResultTensors().size() != 1 ||
      !hasSingleNonShapeUse(multiply.getResultTensors().front()))
    return std::nullopt;
  if (std::optional<float> factor = splatValue(multiply.getRhs()))
    return std::make_pair(multiply.getLhs(), *factor);
  if (std::optional<float> factor = splatValue(multiply.getLhs()))
    return std::make_pair(multiply.getRhs(), *factor);
  return std::nullopt;
}

/// llama.cpp's rescaling of an activation by a power of two of each row's
/// largest magnitude (build_amax_src1_f16), divided before the quantization:
///
///   %e = exp(c5 * max(min(ceil(c2 * log(c1 * reduce_max(abs(%h)))), c3), c4))
///   %q = hip.quantize_q8_1(hip.div(%h, %e))
///
/// as one hip.quantize_q8_1_row_scaled(%h) -> (%q, %e): the row's magnitude,
/// its divisor and its Q8_1 blocks in one kernel. What else reads %e (the
/// product multiplied back) reads the divisors.
struct FuseRowScaledQuantize final : OpRewritePattern<QuantizeQ8_1Op> {
  explicit FuseRowScaledQuantize(MLIRContext *context)
      : OpRewritePattern<QuantizeQ8_1Op>(context, PatternBenefit(3)) {}

  LogicalResult matchAndRewrite(QuantizeQ8_1Op quantize,
                                PatternRewriter &rewriter) const override {
    if (quantize.getResultTensors().size() != 1)
      return failure();
    auto division = quantize.getActivation().getDefiningOp<DivOp>();
    if (!division || division.getResultTensors().size() != 1 ||
        !hasSingleNonShapeUse(division.getResultTensors().front()))
      return failure();
    Value rows = division.getLhs();
    Value divisors = division.getRhs();
    auto rowsType = dyn_cast<RankedTensorType>(rows.getType());
    auto divisorsType = dyn_cast<RankedTensorType>(divisors.getType());
    if (!rowsType || !divisorsType || rowsType.getRank() < 2 ||
        divisorsType.getRank() != rowsType.getRank() ||
        !rowsType.getElementType().isF32() ||
        divisors.getType() !=
            RankedTensorType::get(
                [&] {
                  SmallVector<int64_t> shape(rowsType.getShape());
                  shape.back() = 1;
                  return shape;
                }(),
                rowsType.getElementType()) ||
        division.getResultTensors().front().getType() != rowsType)
      return failure();
    // Shape-only reads of what is erased are rebuilt from the tokens, the
    // one extent that may vary.
    for (int64_t dimension : llvm::seq<int64_t>(rowsType.getRank()))
      if (dimension != 1 && rowsType.isDynamicDim(dimension))
        return failure();

    // %e = exp(c5 * clamp(ceil(c2 * log(c1 * amax)), c4, c3))
    auto exp = divisors.getDefiningOp<ExpOp>();
    if (!exp || exp.getResultTensors().size() != 1)
      return failure();
    auto exponent = scaledBy(exp.getX());
    if (!exponent)
      return failure();
    auto lower = exponent->first.getDefiningOp<MaxOp>();
    if (!lower || !hasSingleNonShapeUse(lower.getResultTensors().front()))
      return failure();
    std::optional<float> exponentMin = splatValue(lower.getRhs());
    auto upper = lower.getLhs().getDefiningOp<MinOp>();
    if (!exponentMin || !upper ||
        !hasSingleNonShapeUse(upper.getResultTensors().front()))
      return failure();
    std::optional<float> exponentMax = splatValue(upper.getRhs());
    auto ceil = upper.getLhs().getDefiningOp<CeilOp>();
    if (!exponentMax || !ceil ||
        !hasSingleNonShapeUse(ceil.getResultTensors().front()) ||
        *exponentMin > *exponentMax)
      return failure();
    auto logarithm = scaledBy(ceil.getX());
    if (!logarithm)
      return failure();
    auto log = logarithm->first.getDefiningOp<LogOp>();
    if (!log || !hasSingleNonShapeUse(log.getResultTensors().front()))
      return failure();
    auto magnitude = scaledBy(log.getX());
    if (!magnitude)
      return failure();
    auto maximum = magnitude->first.getDefiningOp<ReduceMaxOp>();
    if (!maximum || !hasSingleNonShapeUse(maximum.getResultTensors().front()) ||
        maximum.getKeepdims() != 0)
      return failure();
    // The maximum over each row: abs(%h) [..., K] expanded to [..., 1, K],
    // reduced over its last axis.
    auto expand = maximum.getData().getDefiningOp<tensor::ExpandShapeOp>();
    DenseIntElementsAttr axes;
    if (!expand || !hasSingleNonShapeUse(expand.getResult()) ||
        !matchPattern(maximum.getAxes(), m_Constant(&axes)) ||
        axes.getNumElements() != 1)
      return failure();
    const int64_t expandedRank = expand.getResultType().getRank();
    const int64_t axis = (*axes.getValues<APInt>().begin()).getSExtValue();
    if (expandedRank != rowsType.getRank() + 1 ||
        (axis != expandedRank - 1 && axis != -1) ||
        expand.getResultType().getDimSize(expandedRank - 2) != 1 ||
        expand.getResultType().getDimSize(expandedRank - 1) !=
            rowsType.getShape().back() ||
        maximum.getResultTensors().front().getType() != divisorsType)
      return failure();
    auto abs = expand.getSrc().getDefiningOp<AbsOp>();
    if (!abs || abs.getX() != rows ||
        !hasSingleNonShapeUse(abs.getResultTensors().front()))
      return failure();
    for (Operation *op :
         {exp.getOperation(), lower.getOperation(), upper.getOperation(),
          ceil.getOperation(), log.getOperation(), maximum.getOperation(),
          abs.getOperation()})
      if (op->getOperand(0) != quantize.getCtx())
        return failure();

    auto fused = QuantizeQ8_1RowScaledOp::create(
        rewriter, quantize.getLoc(),
        TypeRange{quantize.getResultTensors().front().getType(), divisorsType},
        quantize.getCtx(), rows, /*multipliers=*/Value(),
        ValueRange{quantize.getOutput(), exp.getY()}, quantize.getKAttr(),
        rewriter.getF32FloatAttr(magnitude->second),
        rewriter.getF32FloatAttr(logarithm->second),
        rewriter.getF32FloatAttr(*exponentMin),
        rewriter.getF32FloatAttr(*exponentMax),
        rewriter.getF32FloatAttr(exponent->second));
    for (NamedAttribute attribute : quantize->getAttrs())
      if (attribute.getName().getValue().starts_with("ggml."))
        fused->setAttr(attribute.getName(), attribute.getValue());
    rewriter.replaceOp(quantize, fused.getResultTensors()[0]);
    rewriter.replaceAllUsesWith(exp.getResultTensors().front(),
                                fused.getResultTensors()[1]);
    // Destination-style operations keep their write effects when their
    // results are dead: erase the chain, users first.
    Operation *exponentScale = exp.getX().getDefiningOp();
    Operation *logScale = ceil.getX().getDefiningOp();
    Operation *magnitudeScale = log.getX().getDefiningOp();
    for (Operation *op :
         {division.getOperation(), exp.getOperation(), exponentScale,
          lower.getOperation(), upper.getOperation(), ceil.getOperation(),
          logScale, log.getOperation(), magnitudeScale, maximum.getOperation(),
          expand.getOperation(), abs.getOperation()}) {
      for (Value result : op->getResults())
        replaceShapeOnlyUses(rewriter, result, rows);
      rewriter.eraseOp(op);
    }
    return success();
  }
};

/// An experts' bias (GGML's ADD_ID, as converted: the rows the expert ids
/// gather from it, added) on an expert-indexed product by the same ids joins
/// the product, whose kernels add it; the fusions above carry it along.
///
/// Before: %p = hip.kquant_mul_mat_id_q8_1(%q, %w, %ids)
///         %r = hip.add(%p, reshape(hip.gather(%bias, collapse(%ids))))
/// After:  %r = hip.kquant_mul_mat_id_q8_1(%q, %w, %ids) bias(%bias)
struct FoldKQuantExpertBias final : OpRewritePattern<AddOp> {
  explicit FoldKQuantExpertBias(MLIRContext *context)
      : OpRewritePattern<AddOp>(context, PatternBenefit(3)) {}

  LogicalResult matchAndRewrite(AddOp add,
                                PatternRewriter &rewriter) const override {
    if (add.getResultTensors().size() != 1)
      return failure();
    auto product = add.getLhs().getDefiningOp<KQuantMulMatIdQ8_1Op>();
    if (!product || product.getBias() ||
        product.getResultTensors().size() != 1 ||
        !hasOnlySemanticUseBy(product.getResultTensors().front(), add) ||
        add.getResultTensors().front().getType() !=
            product.getResultTensors().front().getType())
      return failure();
    auto reshape = add.getRhs().getDefiningOp<tensor::ReshapeOp>();
    auto gather =
        reshape ? reshape.getSource().getDefiningOp<GatherOp>() : GatherOp{};
    auto collapse =
        gather ? gather.getIndices().getDefiningOp<tensor::CollapseShapeOp>()
               : tensor::CollapseShapeOp{};
    if (!collapse || gather.getAxis() != 2 ||
        collapse.getSrc() != product.getExpertIds() ||
        !reshape.getResult().hasOneUse() ||
        gather.getResultTensors().size() != 1 ||
        !gather.getResultTensors().front().hasOneUse())
      return failure();
    Value bias = gather.getData();
    auto biasType = dyn_cast<RankedTensorType>(bias.getType());
    if (!biasType || !biasType.getElementType().isF32() ||
        !biasType.hasStaticShape() ||
        biasType.getNumElements() !=
            static_cast<int64_t>(product.getExpertCount()) *
                static_cast<int64_t>(product.getN()))
      return failure();

    rewriter.modifyOpInPlace(product,
                             [&] { product.getBiasMutable().assign(bias); });
    rewriter.replaceOp(add, product.getResultTensors().front());
    // A destination-style gather keeps its write effect when its result is
    // dead: erase it with what feeds it.
    rewriter.eraseOp(reshape);
    rewriter.eraseOp(gather);
    if (collapse->use_empty())
      rewriter.eraseOp(collapse);
    return success();
  }
};

/// A value added to the routed experts' weighted sum - a shared expert's
/// output, times the sigmoid of its gate when it has one - as the sum's
/// addend: added where the sum is written instead of by two or three more
/// calls.
///
/// Before: %m = hip.kquant_mul_mat_id_weighted_sum_q8_1(...)
///         %r = hip.add(%m, hip.mul(%shared, hip.sigmoid(%g)))
/// After:  %r = hip.kquant_mul_mat_id_weighted_sum_q8_1(...)
///              addend(%shared) addend_gate(%g)
struct FoldMoeSharedExpert final : OpRewritePattern<AddOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(AddOp add,
                                PatternRewriter &rewriter) const override {
    if (add.getResultTensors().size() != 1)
      return failure();
    Value result = add.getResultTensors().front();
    auto resultType = dyn_cast<RankedTensorType>(result.getType());
    if (!resultType || resultType.getRank() != 4)
      return failure();
    for (bool swapped : {false, true}) {
      Value sumValue = swapped ? add.getRhs() : add.getLhs();
      Value other = swapped ? add.getLhs() : add.getRhs();
      auto sum = sumValue.getDefiningOp<KQuantMulMatIdWeightedSumQ8_1Op>();
      if (!sum || sum.getAddend() || sum.getResultTensors().size() != 1 ||
          sumValue.getType() != resultType ||
          !hasOnlySemanticUseBy(sumValue, add) || other == sumValue)
        continue;
      Value addend = other;
      Value gate;
      auto multiply = other.getDefiningOp<MulOp>();
      SigmoidOp sigmoid;
      if (multiply && multiply.getResultTensors().size() == 1 &&
          hasOnlySemanticUseBy(other, add)) {
        for (bool factorsSwapped : {false, true}) {
          Value values = factorsSwapped ? multiply.getRhs() : multiply.getLhs();
          Value factor = factorsSwapped ? multiply.getLhs() : multiply.getRhs();
          auto candidate = factor.getDefiningOp<SigmoidOp>();
          if (!candidate || candidate.getResultTensors().size() != 1 ||
              values.getType() != resultType ||
              !hasOnlySemanticUseBy(factor, multiply))
            continue;
          auto gateType =
              dyn_cast<RankedTensorType>(candidate.getX().getType());
          if (!gateType || !gateType.getElementType().isF32() ||
              gateType.getRank() != 4 || gateType.getDimSize(3) != 1 ||
              failed(mlir::verifyCompatibleShape(
                  gateType.getShape().drop_back(),
                  resultType.getShape().drop_back())))
            continue;
          sigmoid = candidate;
          addend = values;
          gate = candidate.getX();
          break;
        }
      }
      if (!sigmoid) {
        multiply = {};
        if (addend.getType() != resultType)
          continue;
      }
      auto fused = KQuantMulMatIdWeightedSumQ8_1Op::create(
          rewriter, add.getLoc(), sum.getCtx(), sum.getQuantizedActivation(),
          sum.getPackedWeights(), sum.getExpertIds(), sum.getRouteWeights(),
          sum.getBias(), addend, gate, /*shared_activation=*/Value(),
          /*shared_weights=*/Value(), sum.getExpertScale(), sum.getOutput(),
          sum.getKAttr(), sum.getNAttr(), sum.getExpertCountAttr(),
          sum.getFormatAttr());
      for (NamedAttribute attribute : add->getAttrs())
        if (attribute.getName().getValue().starts_with("ggml."))
          fused->setAttr(attribute.getName(), attribute.getValue());
      rewriter.replaceOp(add, fused.getResultTensors());
      // Destination-style operations keep their write effects when their
      // results are dead: erase the sum and the gating explicitly.
      Value tokens = sum.getQuantizedActivation();
      replaceShapeOnlyUses(rewriter, sumValue, tokens);
      rewriter.eraseOp(sum);
      if (multiply) {
        replaceShapeOnlyUses(rewriter, multiply.getResultTensors().front(),
                             tokens);
        rewriter.eraseOp(multiply);
        replaceShapeOnlyUses(rewriter, sigmoid.getResultTensors().front(),
                             tokens);
        rewriter.eraseOp(sigmoid);
      }
      return success();
    }
    return failure();
  }
};

/// `value` through reshapes, which keep its values in order.
static Value throughValueReshapes(Value value) {
  while (Operation *definer = value.getDefiningOp()) {
    if (!isa<tensor::ReshapeOp, tensor::ExpandShapeOp, tensor::CollapseShapeOp>(
            definer))
      break;
    value = definer->getOperand(0);
  }
  return value;
}

/// A weighted sum whose route weights are an expert scale gathered by the
/// routes' experts times the weights (GGML's MUL of GET_ROWS of a per-expert
/// scale): the scale applied by the sum.
struct FoldExpertScale final
    : OpRewritePattern<KQuantMulMatIdWeightedSumQ8_1Op> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(KQuantMulMatIdWeightedSumQ8_1Op sum,
                                PatternRewriter &rewriter) const override {
    if (sum.getExpertScale() || sum->getNumResults() != 1)
      return failure();
    auto mul =
        throughValueReshapes(sum.getRouteWeights()).getDefiningOp<MulOp>();
    if (!mul || mul->getNumResults() != 1 ||
        mul.getLhs().getType() != mul.getRhs().getType())
      return failure();
    Value ids = throughValueReshapes(sum.getExpertIds());
    auto weightsType = cast<RankedTensorType>(sum.getRouteWeights().getType());
    for (auto [gathered, weights] : {std::pair{mul.getLhs(), mul.getRhs()},
                                     std::pair{mul.getRhs(), mul.getLhs()}}) {
      auto gather = gathered.getDefiningOp<GatherElementsOp>();
      auto dataType =
          gather ? dyn_cast<RankedTensorType>(gather.getData().getType())
                 : RankedTensorType{};
      if (!gather || throughValueReshapes(gather.getIndices()) != ids ||
          !dataType || gather.getAxis() < 0 ||
          gather.getAxis() >= dataType.getRank() ||
          dataType.getDimSize(gather.getAxis()) != sum.getExpertCount() ||
          gather.getIndices().getType() !=
              RankedTensorType::get(
                  cast<RankedTensorType>(gathered.getType()).getShape(),
                  rewriter.getI32Type()))
        continue;
      // The scale: E values broadcast along the tokens (hip.expand of them).
      Value table = gather.getData();
      if (auto expand = table.getDefiningOp<ExpandOp>())
        table = expand.getInput();
      table = throughValueReshapes(table);
      auto tableType = dyn_cast<RankedTensorType>(table.getType());
      Value plain = throughValueReshapes(weights);
      if (!tableType || !tableType.hasStaticShape() ||
          !tableType.getElementType().isF32() ||
          tableType.getNumElements() != sum.getExpertCount() ||
          plain.getType() != weightsType)
        continue;
      Value scale =
          reshapeTensor(rewriter, sum.getLoc(), table,
                        RankedTensorType::get({tableType.getNumElements()},
                                              rewriter.getF32Type()),
                        {rewriter.getIndexAttr(tableType.getNumElements())});
      rewriter.modifyOpInPlace(sum, [&] {
        sum.getRouteWeightsMutable().assign(plain);
        sum.getExpertScaleMutable().assign(scale);
      });
      return success();
    }
    return failure();
  }
};

} // namespace

void populateHipKQuantMoeFusionPatterns(RewritePatternSet &patterns) {
  patterns.add<FoldExpertScale>(patterns.getContext());
  patterns
      .add<FoldKQuantExpertBias, FuseKQuantMoeWeightedSum, FoldMoeSharedExpert>(
          patterns.getContext());
}

void populateHipRowScaledQuantizeFusionPatterns(RewritePatternSet &patterns) {
  patterns.add<FuseRowScaledQuantize>(patterns.getContext());
}

} // namespace hip
} // namespace mlir
