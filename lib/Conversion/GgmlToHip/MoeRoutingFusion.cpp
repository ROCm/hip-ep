/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- MoeRoutingFusion.cpp - GGML MoE routing fusion ---------------------===//
//
// A mixture of experts' routing, as llama.cpp builds it from a softmax, a
// sort, a gather and a normalization, as one hip.moe_route.
//
//===----------------------------------------------------------------------===//

#include "GgmlToHipUtils.h"
#include "hip/moe_route_abi.h"

#include "llvm/ADT/Sequence.h"
#include <iterator>

namespace mlir {
namespace hip {
namespace {

constexpr int64_t kMaximumSelectedExperts = HIP_MOE_ROUTE_MAX_SELECTED;
constexpr int64_t kMaximumExperts = HIP_MOE_ROUTE_MAX_EXPERTS;

static bool hasUseCount(Value value, unsigned expected) {
  return static_cast<unsigned>(
             std::distance(value.use_begin(), value.use_end())) == expected;
}

static bool hasStaticExtent(RankedTensorType type, int64_t dimension,
                            int64_t expected) {
  return !type.isDynamicDim(dimension) &&
         type.getDimSize(dimension) == expected;
}

/// [1, 1, T, extent] with the given element type.
static bool hasRouteShape(Value value, int64_t extent, Type elementType) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  return type && type.getRank() == 4 && type.getElementType() == elementType &&
         hasStaticExtent(type, 0, 1) && hasStaticExtent(type, 1, 1) &&
         hasStaticExtent(type, 3, extent);
}

/// [1, T, extent, 1] F32: the row layout get_rows gathers over.
static bool hasGatherShape(Value value, int64_t extent) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  return type && type.getRank() == 4 && type.getElementType().isF32() &&
         hasStaticExtent(type, 0, 1) && hasStaticExtent(type, 2, extent) &&
         hasStaticExtent(type, 3, 1);
}

/// What one matched routing subgraph computes, and the operations it
/// replaces.
struct RouteMatch {
  Value logits;
  Value bias; // the sigmoid gate's selection bias
  int64_t gate = HIP_MOE_ROUTE_GATE_SOFTMAX;
  float floor = 0.0F;
  bool additiveFloor = false; // sum + floor, not max(sum, floor)
  bool delayedSoftmax = false;
  float scale = 1.0F;
  int64_t k = 0;
  ggml::ViewOp prefix;
  Value weights;                   // the routed weights the graph consumes
  SmallVector<Operation *> erased; // in an order that erases users first
};

/// The selection core shared by every routing form:
///
///   sorted   = argsort(keys, descending)
///   ids      = view(sorted)[..., :k]                 offset 0, same strides
///   selected = reshape(get_rows(reshape(gates), ids)) : [1, 1, T, k]
///
/// and how keys and gates come from the logits: softmax(logits) for both;
/// sigmoid(logits) with keys = gates + bias (a value an expert); or the
/// logits themselves.
static LogicalResult matchSelection(ggml::ReshapeOp selected,
                                    RouteMatch &match) {
  auto gather = selected.getInput().getDefiningOp<ggml::GetRowsOp>();
  if (!gather || !gather->hasOneUse())
    return failure();
  auto gates = gather.getData().getDefiningOp<ggml::ReshapeOp>();
  auto prefix = gather.getIndices().getDefiningOp<ggml::ViewOp>();
  if (!gates || !prefix || !gates->hasOneUse())
    return failure();
  auto argsort = prefix.getInput().getDefiningOp<ggml::ArgsortOp>();
  if (!argsort || !argsort->hasOneUse() ||
      argsort.getOrder() != ggml::SortOrder::Descending)
    return failure();

  Value gateValues = gates.getInput();
  Value keys = argsort.getInput();
  auto sigmoid = gateValues.getDefiningOp<ggml::UnaryOp>();
  if (sigmoid && sigmoid.getUnaryKind() != ggml::UnaryKind::Sigmoid)
    sigmoid = {};
  if (auto softmax = gateValues.getDefiningOp<ggml::SoftMaxOp>()) {
    if (keys != gateValues || !hasUseCount(gateValues, 2) ||
        softmax.getMask() || softmax.getSinks() ||
        softmax.getScale().convertToDouble() != 1.0 ||
        softmax.getMaxBias().convertToDouble() != 0.0)
      return failure();
    match.logits = softmax.getInput();
    match.gate = HIP_MOE_ROUTE_GATE_SOFTMAX;
    match.erased.push_back(softmax);
  } else if (sigmoid && keys != gateValues) {
    // keys = sigmoid(logits) + bias, one bias value an expert
    auto biased = keys.getDefiningOp<ggml::AddOp>();
    if (!biased || !biased->hasOneUse() || biased.getLhs() != gateValues ||
        !hasUseCount(gateValues, 2) || !hasDenseOutputEvidence(biased) ||
        !hasDenseOutputEvidence(sigmoid))
      return failure();
    auto biasType = dyn_cast<RankedTensorType>(biased.getRhs().getType());
    auto gateType = dyn_cast<RankedTensorType>(gateValues.getType());
    if (!biasType || !gateType || !biasType.getElementType().isF32() ||
        !biasType.hasStaticShape() || gateType.getRank() != 4 ||
        gateType.isDynamicDim(3) ||
        biasType.getNumElements() != gateType.getDimSize(3) ||
        biasType.getRank() != 4 ||
        biasType.getDimSize(3) != gateType.getDimSize(3) ||
        !hasDenseInputEvidence(biased.getRhs()))
      return failure();
    match.logits = sigmoid.getInput();
    match.bias = biased.getRhs();
    match.gate = HIP_MOE_ROUTE_GATE_SIGMOID;
    match.erased.append({biased.getOperation(), sigmoid.getOperation()});
  } else {
    if (keys != gateValues || !hasUseCount(gateValues, 2))
      return failure();
    match.logits = gateValues;
    match.gate = HIP_MOE_ROUTE_GATE_NONE;
  }

  auto logitsType = dyn_cast<RankedTensorType>(match.logits.getType());
  if (!logitsType || logitsType.getRank() != 4 ||
      !logitsType.getElementType().isF32() ||
      !hasStaticExtent(logitsType, 0, 1) || !hasStaticExtent(logitsType, 1, 1))
    return failure();
  const int64_t experts = logitsType.getDimSize(3);
  auto prefixType = dyn_cast<RankedTensorType>(prefix.getResult().getType());
  if (ShapedType::isDynamic(experts) || experts > kMaximumExperts ||
      !prefixType || prefixType.getRank() != 4 || prefixType.isDynamicDim(3))
    return failure();
  match.k = prefixType.getDimSize(3);
  if (match.k <= 0 || match.k > kMaximumSelectedExperts || match.k >= experts)
    return failure();
  if (!hasRouteShape(argsort.getInput(), experts,
                     logitsType.getElementType()) ||
      !hasRouteShape(prefix.getResult(), match.k,
                     IntegerType::get(selected.getContext(), 32)) ||
      !hasGatherShape(gates.getResult(), experts) ||
      !hasGatherShape(gather.getResult(), match.k) ||
      !hasRouteShape(selected.getResult(), match.k,
                     Float32Type::get(selected.getContext())))
    return failure();
  if (!haveEquivalentGgmlDimensionExtent(match.logits, 2, prefix.getResult(),
                                         2) ||
      !haveEquivalentGgmlDimensionExtent(gates.getResult(), 1,
                                         gather.getResult(), 1) ||
      !haveEquivalentGgmlDimensionExtent(gather.getResult(), 1,
                                         selected.getResult(), 2))
    return failure();
  // The prefix starts at the sorted row and steps like it.
  Attribute offset = getConvertedGgmlOffset(prefix.getResult());
  if (!offset)
    offset = prefix.getByteOffsetAttr();
  auto byteOffset = dyn_cast_or_null<IntegerAttr>(offset);
  ArrayRef<Attribute> prefixByteStrides =
      getConvertedGgmlStrides(prefix.getResult());
  if (prefixByteStrides.empty() && prefix.getByteStrides())
    prefixByteStrides = prefix.getByteStrides()->getValue();
  const ArrayRef<Attribute> sortedByteStrides =
      getConvertedGgmlStrides(argsort.getResult());
  if (!byteOffset || byteOffset.getInt() != 0 || sortedByteStrides.empty() ||
      sortedByteStrides != prefixByteStrides ||
      !hasDenseInputEvidence(match.logits) ||
      !hasDenseOutputEvidence(argsort) || !hasDenseOutputEvidence(gates) ||
      !hasDenseOutputEvidence(gather) || !hasDenseOutputEvidence(selected))
    return failure();
  for (int64_t dimension : llvm::seq<int64_t>(3))
    if (!haveEquivalentGgmlDimensionExtent(argsort.getResult(), dimension,
                                           prefix.getResult(), dimension))
      return failure();

  match.prefix = prefix;
  // Users before producers.
  match.erased.insert(match.erased.begin(),
                      {selected.getOperation(), gather.getOperation(),
                       gates.getOperation(), argsort.getOperation()});
  return success();
}

/// Recognize llama.cpp's MoE routing subgraphs (build_moe_ffn) and replace
/// each with one hip.moe_route:
///
///   softmax or sigmoid gate, normalized, possibly scaled
///     weights = selected / clamp(sum_rows(selected), floor, +inf)
///     (or / scale_bias(sum_rows(selected), 1, floor): sum + floor)
///   raw logits, softmax over the selection
///     weights = soft_max(selected)
///
/// The dense router matmul stays outside, so multi-token prefill keeps using
/// hipBLASLt for it.
struct FuseMoeRouting final : OpRewritePattern<ggml::ReshapeOp> {
  explicit FuseMoeRouting(MLIRContext *context)
      : OpRewritePattern<ggml::ReshapeOp>(context, PatternBenefit(2)) {}

  LogicalResult matchAndRewrite(ggml::ReshapeOp selected,
                                PatternRewriter &rewriter) const override {
    if (!selected.getInput().getDefiningOp<ggml::GetRowsOp>())
      return failure();
    RouteMatch match;
    SmallVector<Operation *> tail; // users first
    Value replaced;                // the value the route weights stand for
    Operation *scaleOp = nullptr;  // folded scale, rewired to its input

    if (hasUseCount(selected.getResult(), 1)) {
      // softmax over the selection
      auto softmax =
          dyn_cast<ggml::SoftMaxOp>(*selected.getResult().getUsers().begin());
      if (!softmax || softmax.getInput() != selected.getResult() ||
          softmax.getMask() || softmax.getSinks() ||
          softmax.getScale().convertToDouble() != 1.0 ||
          softmax.getMaxBias().convertToDouble() != 0.0 ||
          !hasDenseOutputEvidence(softmax))
        return rewriter.notifyMatchFailure(selected,
                                           "requires a selection softmax");
      if (failed(matchSelection(selected, match)) ||
          match.gate != HIP_MOE_ROUTE_GATE_NONE)
        return rewriter.notifyMatchFailure(
            selected, "requires raw-logit selection before the softmax");
      match.delayedSoftmax = true;
      replaced = softmax.getResult();
      tail.push_back(softmax);
    } else if (hasUseCount(selected.getResult(), 2)) {
      // normalization by the clamped sum
      ggml::SumRowsOp sum;
      ggml::DivOp division;
      for (Operation *user : selected.getResult().getUsers()) {
        if (auto candidate = dyn_cast<ggml::SumRowsOp>(user))
          sum = candidate;
        else if (auto candidate = dyn_cast<ggml::DivOp>(user))
          division = candidate;
      }
      if (!sum || !division || !sum->hasOneUse() ||
          division.getLhs() != selected.getResult())
        return rewriter.notifyMatchFailure(selected,
                                           "requires a sum-normalization");
      // The floor: clamp(sum, floor, +inf), or llama.cpp's later
      // scale_bias(sum, 1, floor), which adds it.
      Operation *floorOp = division.getRhs().getDefiningOp();
      llvm::APFloat floor(0.0f);
      if (auto clamp = dyn_cast_or_null<ggml::ClampOp>(floorOp)) {
        const llvm::APFloat &maximum = clamp.getMaximumAttr().getValue();
        if (clamp.getInput() != sum.getResult() || !maximum.isInfinity() ||
            maximum.isNegative())
          return rewriter.notifyMatchFailure(selected, "requires no ceiling");
        floor = clamp.getMinimumAttr().getValue();
      } else if (auto added = dyn_cast_or_null<ggml::ScaleOp>(floorOp)) {
        if (added.getInput() != sum.getResult() ||
            added.getScaleAttr().getValue().convertToDouble() != 1.0)
          return rewriter.notifyMatchFailure(selected, "requires sum + floor");
        floor = added.getBiasAttr().getValue();
        match.additiveFloor = true;
      } else {
        return rewriter.notifyMatchFailure(selected, "requires a floored sum");
      }
      if (!floorOp->hasOneUse() || !floor.isFiniteNonZero() ||
          floor.isNegative())
        return rewriter.notifyMatchFailure(selected,
                                           "requires a positive floor");
      auto sumType = dyn_cast<RankedTensorType>(sum.getResult().getType());
      if (!sumType || floorOp->getResult(0).getType() != sumType ||
          division.getResult().getType() != selected.getResult().getType() ||
          !hasRouteShape(sum.getResult(), 1,
                         Float32Type::get(selected.getContext())) ||
          !haveEquivalentGgmlDimensionExtent(selected.getResult(), 2,
                                             sum.getResult(), 2) ||
          !hasDenseOutputEvidence(sum) || !hasDenseOutputEvidence(floorOp) ||
          !hasDenseOutputEvidence(division))
        return rewriter.notifyMatchFailure(selected,
                                           "requires row-sum geometry");
      if (failed(matchSelection(selected, match)) ||
          match.gate == HIP_MOE_ROUTE_GATE_NONE)
        return rewriter.notifyMatchFailure(
            selected, "requires a softmax gate before the sum");
      match.floor = floor.convertToFloat();
      replaced = division.getResult();
      tail.append({division.getOperation(), floorOp, sum.getOperation()});

      // An unbiased scale of the normalized weights folds into the route.
      if (division->hasOneUse())
        if (auto reshape = dyn_cast<ggml::ReshapeOp>(
                *division.getResult().getUsers().begin()))
          if (reshape->hasOneUse())
            if (auto scale = dyn_cast<ggml::ScaleOp>(
                    *reshape.getResult().getUsers().begin()))
              if (scale.getBias().convertToDouble() == 0.0 &&
                  scale.getScale().isFinite() &&
                  scale.getResult().getType() ==
                      reshape.getResult().getType() &&
                  hasDenseOutputEvidence(scale)) {
                match.scale = scale.getScale().convertToFloat();
                scaleOp = scale;
              }
    } else {
      return rewriter.notifyMatchFailure(selected, "unrecognized routing tail");
    }

    FailureOr<Value> context = getHipContext(selected, rewriter);
    if (failed(context))
      return failure();
    auto weightsType = cast<RankedTensorType>(replaced.getType());
    auto idsType = cast<RankedTensorType>(match.prefix.getResult().getType());
    Value weightsInit = createGgmlEmptyTensor(rewriter, selected.getLoc(),
                                              weightsType, match.logits);
    Value idsInit = createGgmlEmptyTensor(rewriter, selected.getLoc(), idsType,
                                          match.logits);
    if (!weightsInit || !idsInit)
      return failure();

    auto route = MoeRouteOp::create(
        rewriter, selected.getLoc(), TypeRange{weightsType, idsType}, *context,
        match.logits, match.bias, ValueRange{weightsInit, idsInit},
        rewriter.getI64IntegerAttr(match.k),
        rewriter.getStringAttr(
            match.gate == HIP_MOE_ROUTE_GATE_SOFTMAX   ? "softmax"
            : match.gate == HIP_MOE_ROUTE_GATE_SIGMOID ? "sigmoid"
                                                       : "none"),
        rewriter.getF32FloatAttr(match.floor),
        rewriter.getBoolAttr(match.delayedSoftmax),
        rewriter.getF32FloatAttr(match.scale),
        rewriter.getBoolAttr(match.additiveFloor));
    Operation *provenance = replaced.getDefiningOp();
    for (StringRef name : {"ggml.ne"})
      if (Attribute attribute = provenance->getAttr(name))
        route->setAttr(name, attribute);
    route->setAttr("ggml.contiguous", rewriter.getBoolAttr(true));

    if (scaleOp) {
      // The route already scaled; the reshape of its weights now stands for
      // the scaled values.
      rewriter.replaceOp(scaleOp, scaleOp->getOperand(0));
    }
    rewriter.replaceAllUsesWith(match.prefix.getResult(),
                                route.getResultTensors()[1]);
    rewriter.replaceAllUsesWith(replaced, route.getResultTensors()[0]);
    for (Operation *op : tail)
      rewriter.eraseOp(op);
    rewriter.eraseOp(match.prefix);
    for (Operation *op : match.erased)
      rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateGgmlMoeRoutingFusionPatterns(RewritePatternSet &patterns) {
  patterns.add<FuseMoeRouting>(patterns.getContext());
}

} // namespace hip
} // namespace mlir
