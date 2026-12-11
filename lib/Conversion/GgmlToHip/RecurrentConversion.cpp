/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- RecurrentConversion.cpp - Lower GGML recurrent operations ----------===//
//
// A state-space model's convolution (SSM_CONV) becomes hip-ep's causal
// convolution with state, and the gated delta rule (GATED_DELTA_NET) its
// GGML form, hip.gated_delta_net_ggml. Selecting the carried states and
// publishing the new ones stay the explicit operations around them, but for
// the gated delta rule's states copied whole into a cache's slots: the rule
// writes them there itself (hip.gated_delta_net_ggml_cache), the copy of a
// step's states, as large as the rest of the layer's traffic, not made.
//
//===----------------------------------------------------------------------===//

#include "GgmlToHipUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

namespace mlir::hip {
namespace {

/// GGML's SSM_CONV over [1, B, C, K - 1 + T] (the carried columns, then the
/// step's): the carried columns the convolution's past state, the step's its
/// input, channels first; its [B, C, T] output transposed to GGML's
/// [1, B, T, C]. The new state it computes is unused: GGML publishes it as a
/// view of the input.
struct SsmConvToHip final : OpRewritePattern<ggml::SsmConvOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::SsmConvOp op,
                                PatternRewriter &rewriter) const override {
    auto inputType = cast<RankedTensorType>(op.getInput().getType());
    auto kernelType = cast<RankedTensorType>(op.getKernel().getType());
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    const int64_t kernelSize = kernelType.getDimSize(3);
    if (ShapedType::isDynamic(kernelSize) || kernelSize <= 0)
      return op.emitOpError("HIP lowering requires a positive static kernel");
    if (!haveGgmlDimensionExtentWithOffset(op.getResult(), /*inputDim=*/2,
                                           op.getInput(), /*resultDim=*/3,
                                           kernelSize - 1))
      return op.emitOpError(
          "cannot prove the input as long as the result's tokens + K - 1");
    const int64_t batch = inputType.getDimSize(1);
    const int64_t channels = inputType.getDimSize(2);
    Type element = inputType.getElementType();
    if (inputType.getDimSize(0) != 1 || ShapedType::isDynamic(channels) ||
        !element.isF32() || kernelType.getDimSize(2) != channels ||
        resultType.getDimSize(3) != channels ||
        !haveEquivalentGgmlDimensionExtent(op.getInput(), 1, op.getResult(), 1))
      return op.emitOpError("HIP lowering takes an f32 [1, B, C, T + K - 1] "
                            "input of static C");
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    const Location loc = op.getLoc();
    const auto index = [&](int64_t value) {
      return OpFoldResult(rewriter.getIndexAttr(value));
    };
    Value input = tensor::CollapseShapeOp::create(
        rewriter, loc,
        RankedTensorType::get({batch, channels, inputType.getDimSize(3)},
                              element),
        op.getInput(), SmallVector<ReassociationIndices>{{0, 1}, {2}, {3}});
    Value length = tensor::DimOp::create(rewriter, loc, input, 2);
    Value tokens = arith::SubIOp::create(
        rewriter, loc, length,
        arith::ConstantIndexOp::create(rewriter, loc, kernelSize - 1));
    const bool dynamicBatch = ShapedType::isDynamic(batch);
    Value sequences =
        dynamicBatch
            ? tensor::DimOp::create(rewriter, loc, input, 0).getResult()
            : Value();
    const OpFoldResult batchSize =
        dynamicBatch ? OpFoldResult(sequences) : index(batch);
    const int64_t staticTokens = resultType.getDimSize(2);
    auto pastType =
        RankedTensorType::get({batch, channels, kernelSize - 1}, element);
    auto currentType =
        RankedTensorType::get({batch, channels, staticTokens}, element);
    Value past = tensor::ExtractSliceOp::create(
        rewriter, loc, pastType, input,
        SmallVector<OpFoldResult>{index(0), index(0), index(0)},
        SmallVector<OpFoldResult>{batchSize, index(channels),
                                  index(kernelSize - 1)},
        SmallVector<OpFoldResult>{index(1), index(1), index(1)});
    Value current = tensor::ExtractSliceOp::create(
        rewriter, loc, input,
        SmallVector<OpFoldResult>{index(0), index(0), index(kernelSize - 1)},
        SmallVector<OpFoldResult>{batchSize, index(channels),
                                  ShapedType::isDynamic(staticTokens)
                                      ? OpFoldResult(tokens)
                                      : index(staticTokens)},
        SmallVector<OpFoldResult>{index(1), index(1), index(1)});
    Value weight = tensor::ExpandShapeOp::create(
        rewriter, loc,
        RankedTensorType::get({channels, 1, kernelSize}, element),
        tensor::CollapseShapeOp::create(
            rewriter, loc,
            RankedTensorType::get({channels, kernelSize}, element),
            op.getKernel(), SmallVector<ReassociationIndices>{{0, 1, 2}, {3}}),
        SmallVector<ReassociationIndices>{{0}, {1, 2}});
    SmallVector<Value> dynamicSizes, dynamicBatchOnly;
    if (dynamicBatch) {
      dynamicSizes.push_back(sequences);
      dynamicBatchOnly.push_back(sequences);
    }
    if (ShapedType::isDynamic(staticTokens))
      dynamicSizes.push_back(tokens);
    Value outputInit = tensor::EmptyOp::create(
        rewriter, loc, currentType.getShape(), element, dynamicSizes);
    Value stateInit = tensor::EmptyOp::create(
        rewriter, loc, pastType.getShape(), element, dynamicBatchOnly);
    auto conv = hip::CausalConvWithStateOp::create(
        rewriter, loc, TypeRange{currentType, pastType}, *context, current,
        weight, Value(), past, outputInit, stateInit, /*activation=*/"none",
        /*ndim=*/1, /*channelsLast=*/false);
    auto transposedType =
        RankedTensorType::get({batch, staticTokens, channels}, element);
    Value transposedInit = tensor::EmptyOp::create(
        rewriter, loc, transposedType.getShape(), element, dynamicSizes);
    Value transposed =
        hip::TransposeOp::create(rewriter, loc, TypeRange{transposedType},
                                 *context, conv->getResult(0), transposedInit,
                                 rewriter.getI64ArrayAttr({0, 2, 1}))
            .getResultTensors()
            .front();
    Value result = tensor::ExpandShapeOp::create(
        rewriter, loc, resultType, transposed,
        SmallVector<ReassociationIndices>{{0, 1}, {2}, {3}});
    copyGgmlResultProvenanceAttrs(op, result.getDefiningOp());
    result.getDefiningOp()->setAttr("ggml.contiguous",
                                    rewriter.getBoolAttr(true));
    rewriter.replaceOp(op, result);
    return success();
  }
};

/// GGML's GATED_DELTA_NET, as hip.gated_delta_net_ggml: the packed result's
/// rows, B * T attention rows and K * D * B state rows, from the value's
/// sequences and tokens.
struct GatedDeltaNetToHip final : OpRewritePattern<ggml::GatedDeltaNetOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::GatedDeltaNetOp op,
                                PatternRewriter &rewriter) const override {
    auto valueType = cast<RankedTensorType>(op.getValue().getType());
    auto decayType = cast<RankedTensorType>(op.getDecay().getType());
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    const int64_t width = valueType.getDimSize(3);
    const int64_t snapshots = op.getStateSnapshotCount();
    if (ShapedType::isDynamic(width) || decayType.getDimSize(3) != 1)
      return op.emitOpError("HIP lowering takes a static head width and one "
                            "gate per value head");
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    const Location loc = op.getLoc();
    SmallVector<Value> dynamicSizes;
    if (resultType.isDynamicDim(2)) {
      const auto extent = [&](int64_t dimension) -> Value {
        if (!valueType.isDynamicDim(dimension))
          return arith::ConstantIndexOp::create(
              rewriter, loc, valueType.getDimSize(dimension));
        return tensor::DimOp::create(rewriter, loc, op.getValue(), dimension);
      };
      Value sequences = extent(0);
      Value attention =
          arith::MulIOp::create(rewriter, loc, sequences, extent(1));
      Value states = arith::MulIOp::create(
          rewriter, loc, sequences,
          arith::ConstantIndexOp::create(rewriter, loc, snapshots * width));
      dynamicSizes.push_back(
          arith::AddIOp::create(rewriter, loc, attention, states));
    }
    Value init =
        tensor::EmptyOp::create(rewriter, loc, resultType.getShape(),
                                resultType.getElementType(), dynamicSizes);
    auto lowered = hip::GatedDeltaNetGgmlOp::create(
        rewriter, loc, TypeRange{resultType}, *context, op.getQuery(),
        op.getKey(), op.getValue(), op.getDecay(), op.getBeta(), op.getState(),
        init, rewriter.getI64IntegerAttr(snapshots));
    copyGgmlResultProvenanceAttrs(op, lowered);
    lowered->setAttr("ggml.contiguous", rewriter.getBoolAttr(true));
    rewriter.replaceOp(op, lowered.getResultTensors());
    return success();
  }
};

/// GGML's SSM_SCAN with one decay a head and one state snapshot (Mamba-2
/// without speculative decoding's rollback): hip.ssm_scan into the packed
/// row, the outputs and then each sequence's final state.
struct SsmScanToHip final : OpRewritePattern<ggml::SsmScanOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::SsmScanOp op,
                                PatternRewriter &rewriter) const override {
    auto stateType = cast<RankedTensorType>(op.getState().getType());
    auto xType = cast<RankedTensorType>(op.getX().getType());
    auto aType = cast<RankedTensorType>(op.getA().getType());
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    const int64_t heads = xType.getDimSize(2);
    const int64_t width = xType.getDimSize(3);
    const int64_t stateWidth = stateType.getDimSize(3);
    if (aType.getDimSize(3) != 1 || op.getStateSnapshotCount() != 1 ||
        ShapedType::isDynamic(heads) || ShapedType::isDynamic(width) ||
        ShapedType::isDynamic(stateWidth))
      return op.emitOpError("HIP lowering takes one decay a head, one state "
                            "snapshot and static heads and widths");
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    const Location loc = op.getLoc();
    SmallVector<Value> dynamicSizes;
    if (resultType.isDynamicDim(3)) {
      const auto extent = [&](int64_t dimension) -> Value {
        if (!xType.isDynamicDim(dimension))
          return arith::ConstantIndexOp::create(rewriter, loc,
                                                xType.getDimSize(dimension));
        return tensor::DimOp::create(rewriter, loc, op.getX(), dimension);
      };
      // B * T * H * D outputs, then B * H * D * S state values.
      Value sequences = extent(0);
      Value outputs = arith::MulIOp::create(
          rewriter, loc,
          arith::MulIOp::create(rewriter, loc, sequences, extent(1)),
          arith::ConstantIndexOp::create(rewriter, loc, heads * width));
      Value states =
          arith::MulIOp::create(rewriter, loc, sequences,
                                arith::ConstantIndexOp::create(
                                    rewriter, loc, heads * width * stateWidth));
      dynamicSizes.push_back(
          arith::AddIOp::create(rewriter, loc, outputs, states));
    }
    Value init =
        tensor::EmptyOp::create(rewriter, loc, resultType.getShape(),
                                resultType.getElementType(), dynamicSizes);
    auto lowered =
        hip::SsmScanOp::create(rewriter, loc, TypeRange{resultType}, *context,
                               op.getState(), op.getX(), op.getDt(), op.getA(),
                               op.getB(), op.getC(), op.getIds(), init);
    copyGgmlResultProvenanceAttrs(op, lowered);
    lowered->setAttr("ggml.contiguous", rewriter.getBoolAttr(true));
    rewriter.replaceOp(op, lowered.getResultTensors());
    return success();
  }
};

/// Whether `attribute` is the shape expression `scale * of`.
static bool isScaledShapeExpr(Attribute attribute, Attribute of,
                              int64_t scale) {
  std::optional<ggml::ShapeExprView> view = ggml::getShapeExprView(attribute);
  std::optional<ggml::ShapeExprView> base = ggml::getShapeExprView(of);
  if (!view || !base || view->terms.size() != base->terms.size() ||
      view->offset != base->offset * scale)
    return false;
  for (auto [term, baseTerm] : llvm::zip_equal(view->terms, base->terms))
    if (term.first != baseTerm.first || term.second != baseTerm.second * scale)
      return false;
  return true;
}

/// The constant `attribute` spells, if it is one.
static std::optional<int64_t> constantShapeExpr(Attribute attribute) {
  std::optional<ggml::ShapeExprView> view = ggml::getShapeExprView(attribute);
  if (!view || !view->isConstant())
    return std::nullopt;
  return view->offset;
}

/// GGML's GATED_DELTA_NET whose kept states are copied, whole, into slots of
/// a dense f32 cache (llama.cpp's recurrent state for speculative decoding):
///
///   %r = gated_delta_net ...            [attention rows, then K states]
///   %s = view %r                        [E, B, n] at the attention's end
///   %d = view %cache                    [E, B, n], slot stride c
///   %w = cpy %s, %d
///   store %cache, %w  |  reshape %w     (the cache with the slots written)
///
/// as hip.gated_delta_net_ggml_cache writing slot i at the cache's element
/// first + i * c. The rule writes the state i tokens back into slot i for i
/// below min(T, K); the copy reads n slots, never more than K, and those from
/// T on the rule never wrote: so with n slots written of n when n is the
/// step's tokens T, or min(T, n) when n is a constant, the cache gets every
/// state it got from the copy. The result's other readers must read only the
/// attention, the states no longer behind it.
/// The number `count` is the least of `tokens` and, when the module declares
/// it so (`min_of`, `min_cap`: the states a step keeps, one per token up to
/// its slots).
static std::optional<int64_t> leastOfTokens(Operation *op, Attribute count,
                                            Attribute tokens) {
  std::optional<ggml::ShapeExprView> counted = ggml::getShapeExprView(count);
  std::optional<ggml::ShapeExprView> stepped = ggml::getShapeExprView(tokens);
  auto least = counted ? counted->getSingleTerm() : std::nullopt;
  auto of = stepped ? stepped->getSingleTerm() : std::nullopt;
  if (!least || !of || least->second != 1 || of->second != 1 ||
      counted->offset != 0 || stepped->offset != 0)
    return std::nullopt;
  auto module = op->getParentOfType<ModuleOp>();
  std::string reason;
  auto symbols = ggml::readSymbolDeclarations(
      module ? module->getAttr("ggml.symbols") : Attribute{}, reason);
  if (failed(symbols))
    return std::nullopt;
  const ggml::SymbolDeclaration *declared =
      ggml::findSymbolDeclaration(*symbols, least->first);
  auto declaredOf = declared ? declared->attributes.getAs<StringAttr>("min_of")
                             : StringAttr();
  auto cap = declared ? declared->attributes.getAs<IntegerAttr>("min_cap")
                      : IntegerAttr();
  if (!declaredOf || !cap || declaredOf.getValue() != of->first)
    return std::nullopt;
  return cap.getInt();
}

struct GatedDeltaNetIntoCache final : OpRewritePattern<ggml::GatedDeltaNetOp> {
  GatedDeltaNetIntoCache(MLIRContext *context)
      : OpRewritePattern(context, /*benefit=*/2) {}

  LogicalResult matchAndRewrite(ggml::GatedDeltaNetOp op,
                                PatternRewriter &rewriter) const override {
    auto valueType = cast<RankedTensorType>(op.getValue().getType());
    const int64_t sequences = valueType.getDimSize(0);
    const int64_t heads = valueType.getDimSize(2);
    const int64_t width = valueType.getDimSize(3);
    if (ShapedType::isDynamic(sequences) || ShapedType::isDynamic(heads) ||
        ShapedType::isDynamic(width) ||
        cast<RankedTensorType>(op.getDecay().getType()).getDimSize(3) != 1)
      return failure();
    const int64_t stateElements = heads * width * width;
    Attribute tokens = getGgmlDimensionExpression(op.getValue(), 1, 4);
    if (!tokens)
      return failure();

    // The one view of the states, the others of the attention alone.
    ggml::ViewOp states;
    for (Operation *user : op->getUsers()) {
      auto view = dyn_cast<ggml::ViewOp>(user);
      if (!view)
        return failure();
      Attribute offset = getConvertedGgmlOffset(view.getResult());
      if (!offset)
        return failure();
      if (constantShapeExpr(offset) == 0) {
        bool attention = deriveConvertedContiguity(view.getResult()) ==
                         ggml::Contiguity::Dense;
        for (int64_t dimension : llvm::seq<int64_t>(0, 4))
          attention = attention && haveEquivalentGgmlDimensionExtent(
                                       view.getResult(), dimension,
                                       op.getValue(), dimension);
        if (!attention)
          return failure();
        continue;
      }
      if (states ||
          !isScaledShapeExpr(offset, tokens, sequences * heads * width * 4))
        return failure();
      states = view;
    }
    if (!states || !states->hasOneUse())
      return failure();
    auto copy = dyn_cast<ggml::CpyOp>(*states->getUsers().begin());
    if (!copy || copy.getSource() != states.getResult() ||
        copy.getImplicitDestination() || !copy.getDestination() ||
        !copy->hasOneUse())
      return failure();
    auto slots = copy.getDestination().getDefiningOp<ggml::ViewOp>();
    if (!slots || !slots->hasOneUse())
      return failure();

    // Both [E, B, n]; the states' slots B * E apart, as the rule packs them.
    ArrayRef<Attribute> extents = getConvertedGgmlExtents(states.getResult());
    ArrayRef<Attribute> slotExtents =
        getConvertedGgmlExtents(slots.getResult());
    ArrayRef<Attribute> from = getConvertedGgmlStrides(states.getResult());
    ArrayRef<Attribute> to = getConvertedGgmlStrides(slots.getResult());
    if (extents.size() != 4 || slotExtents.size() != 4 || from.size() != 4 ||
        to.size() != 4)
      return failure();
    Attribute count = extents[2];
    if (constantShapeExpr(extents[0]) != stateElements ||
        constantShapeExpr(extents[1]) != sequences ||
        constantShapeExpr(extents[3]) != 1)
      return failure();
    for (int64_t dimension : llvm::seq<int64_t>(0, 4))
      if (!ggml::haveEquivalentShapeExprs(extents[dimension],
                                          slotExtents[dimension]))
        return failure();
    const std::optional<int64_t> constantCount = constantShapeExpr(count);
    const bool oneSlot = constantCount == 1;
    const auto strideIs = [](ArrayRef<Attribute> strides, int64_t dimension,
                             int64_t bytes) {
      return constantShapeExpr(strides[dimension]) == bytes;
    };
    if (!strideIs(from, 0, 4) || !strideIs(to, 0, 4) ||
        (sequences > 1 && (!strideIs(from, 1, stateElements * 4) ||
                           !strideIs(to, 1, stateElements * 4))) ||
        (!oneSlot && !strideIs(from, 2, sequences * stateElements * 4)))
      return failure();
    Attribute slotsOffset = getConvertedGgmlOffset(slots.getResult());
    const std::optional<int64_t> firstByte =
        slotsOffset ? constantShapeExpr(slotsOffset) : std::nullopt;
    const std::optional<int64_t> strideBytes =
        oneSlot ? std::optional<int64_t>(0) : constantShapeExpr(to[2]);
    if (!firstByte || !strideBytes || *firstByte % 4 != 0 ||
        *strideBytes % 4 != 0 || *strideBytes < 0)
      return failure();

    // n slots, all the step's tokens' or a constant few.
    const int64_t kept = op.getStateSnapshotCount();
    int64_t snapshots;
    if (constantCount && *constantCount >= 1 && *constantCount <= kept)
      snapshots = *constantCount;
    else if (!constantCount && ggml::haveEquivalentShapeExprs(count, tokens))
      snapshots = kept;
    else if (std::optional<int64_t> cap = leastOfTokens(op, count, tokens);
             !constantCount && cap && *cap >= 1 && *cap <= kept)
      // The least of the step's tokens and a number: the rule writes as many.
      snapshots = *cap;
    else
      return failure();

    // The cache: dense f32 from its buffer's start, the slots a view of it
    // or of a reshape of it, defined before the rule runs.
    Value cache = slots.getInput();
    while (auto reshape = cache.getDefiningOp<ggml::ReshapeOp>())
      cache = reshape.getInput();
    auto cacheType = dyn_cast<RankedTensorType>(cache.getType());
    Attribute cacheOffset = getConvertedGgmlOffset(cache);
    if (!cacheType || !cacheType.hasStaticShape() ||
        !cacheType.getElementType().isF32() || !cacheOffset ||
        constantShapeExpr(cacheOffset) != 0 ||
        deriveConvertedContiguity(cache) != ggml::Contiguity::Dense)
      return failure();
    if (Operation *producer = cache.getDefiningOp())
      if (producer->getBlock() != op->getBlock() ||
          !producer->isBeforeInBlock(op))
        return failure();
    if (*firstByte / 4 + (snapshots - 1) * (*strideBytes / 4) +
            sequences * stateElements >
        cacheType.getNumElements())
      return failure();

    // What the copy publishes: the cache stored into, or its reshape (the
    // copy wrote all of it).
    Operation *publication = *copy->getUsers().begin();
    auto store = dyn_cast<ggml::StoreOp>(publication);
    if (store) {
      if (store.getStorage() != cache || store.getValue() != copy.getResult())
        return failure();
    } else if (!isa<ggml::ReshapeOp>(publication) ||
               publication->getResult(0).getType() != cacheType) {
      return failure();
    }

    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    const Location loc = op.getLoc();
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    SmallVector<Value> dynamicSizes;
    if (resultType.isDynamicDim(2)) {
      Value attention = arith::MulIOp::create(
          rewriter, loc,
          arith::ConstantIndexOp::create(rewriter, loc, sequences),
          tensor::DimOp::create(rewriter, loc, op.getValue(), 1));
      dynamicSizes.push_back(
          arith::AddIOp::create(rewriter, loc, attention,
                                arith::ConstantIndexOp::create(
                                    rewriter, loc, sequences * kept * width)));
    }
    Value init =
        tensor::EmptyOp::create(rewriter, loc, resultType.getShape(),
                                resultType.getElementType(), dynamicSizes);
    // A cache computed here is updated where it is, the update of the state
    // the code's output is. The input itself is not written, the output
    // being where it is given back: a new one, the input's rows copied into
    // it unless the slots are all of it or it is the input's buffer, as a
    // donated state's is.
    const bool wholeCache =
        constantCount && *firstByte == 0 &&
        (oneSlot || *strideBytes == sequences * stateElements * 4) &&
        *constantCount * sequences * stateElements ==
            cacheType.getNumElements();
    Value copied, cacheInit = cache;
    if (isa<BlockArgument>(cache)) {
      copied = wholeCache ? Value() : cache;
      cacheInit = bufferization::AllocTensorOp::create(rewriter, loc, cacheType,
                                                       ValueRange{});
    }
    auto lowered = hip::GatedDeltaNetGgmlCacheOp::create(
        rewriter, loc, TypeRange{resultType, cacheType}, *context,
        op.getQuery(), op.getKey(), op.getValue(), op.getDecay(), op.getBeta(),
        op.getState(), copied, ValueRange{init, cacheInit},
        rewriter.getI64IntegerAttr(snapshots),
        rewriter.getI64IntegerAttr(*firstByte / 4),
        rewriter.getI64IntegerAttr(*strideBytes / 4));
    copyGgmlResultProvenanceAttrs(op, lowered);
    lowered->setAttr("ggml.contiguous", rewriter.getBoolAttr(true));
    // The cache result is the publication's.
    for (StringRef name :
         {"ggml.storage_byte_length", "ggml.value_id", "ggml.source_name",
          "ggml.ne", "ggml.nb", "ggml.storage_offset", "ggml.contiguous"})
      if (Attribute attribute =
              ggml::getProvenanceAttr(publication->getResult(0), name))
        lowered->setAttr((name + "#1").str(), attribute);
    rewriter.replaceOp(publication, lowered.getResultTensors()[1]);
    rewriter.eraseOp(copy);
    rewriter.eraseOp(states);
    rewriter.eraseOp(slots);
    rewriter.replaceOp(op, lowered.getResultTensors()[0]);
    return success();
  }
};

} // namespace

void populateGgmlRecurrentConversionPatterns(RewritePatternSet &patterns) {
  patterns.add<SsmConvToHip, GatedDeltaNetToHip, GatedDeltaNetIntoCache,
               SsmScanToHip>(patterns.getContext());
}

} // namespace mlir::hip
