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
#include "hip/Dialect/Ggml/IR/GgmlShapeArithmetic.h"

#include <cmath>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

namespace mlir::hip {
namespace {

/// GGML's SSM_CONV over [1, B, C, K - 1 + T] (the carried columns, then the
/// step's): the carried columns the convolution's past state, the step's its
/// input, channels first; its [B, C, T] output transposed to GGML's
/// [1, B, T, C]. The new state it computes is unused: GGML publishes it as a
/// view of the input. An input that is the transposed copy of token-major
/// columns is convolved where it was, channels last, with no transposes.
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
    if (Value rows = tokenMajorSource(op))
      return convolveTokenMajor(op, rewriter, *context, rows, kernelSize);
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

private:
  /// The token-major rows [1, B, K - 1 + T, C] the input is the transposed
  /// copy of (llama.cpp builds a convolution's columns token-major, then
  /// cont(transpose(...)) them): the copy is left to its other readers.
  static Value tokenMajorSource(ggml::SsmConvOp op) {
    auto inputType = cast<RankedTensorType>(op.getInput().getType());
    // Converted already: the transpose of its last two dimensions.
    if (auto transpose = op.getInput().getDefiningOp<hip::TransposeOp>()) {
      SmallVector<int64_t> perm;
      for (Attribute axis : transpose.getPerm())
        perm.push_back(cast<IntegerAttr>(axis).getInt());
      auto rowsType =
          dyn_cast<RankedTensorType>(transpose.getInput().getType());
      if (perm != SmallVector<int64_t>{0, 1, 3, 2} || !rowsType ||
          rowsType.getRank() != 4 || rowsType.getDimSize(0) != 1 ||
          rowsType.getElementType() != inputType.getElementType())
        return {};
      return transpose.getInput();
    }
    auto cont = op.getInput().getDefiningOp<ggml::ContOp>();
    auto permute = cont ? cont.getInput().getDefiningOp<ggml::PermuteOp>()
                        : ggml::PermuteOp{};
    if (!permute)
      return {};
    SmallVector<int64_t> axes;
    for (Attribute axis : permute.getAxes())
      axes.push_back(cast<IntegerAttr>(axis).getInt());
    auto rowsType = dyn_cast<RankedTensorType>(permute.getInput().getType());
    if (axes != SmallVector<int64_t>{1, 0, 2, 3} || !rowsType ||
        rowsType.getRank() != 4 || rowsType.getDimSize(0) != 1 ||
        rowsType.getElementType() != inputType.getElementType())
      return {};
    return permute.getInput();
  }

  /// The convolution over the token-major `rows` [1, B, K - 1 + T, C]
  /// themselves, channels last: their first K - 1 rows its past state (the
  /// state channels last too), the others its input - the two parts
  /// themselves when the rows are their concatenation -, its output
  /// [B, T, C] GGML's result as it is. A SiLU that is the result's one reader
  /// is the convolution's activation.
  static LogicalResult convolveTokenMajor(ggml::SsmConvOp op,
                                          PatternRewriter &rewriter,
                                          Value context, Value rows,
                                          int64_t kernelSize) {
    const Location loc = op.getLoc();
    auto rowsType = cast<RankedTensorType>(rows.getType());
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    Type element = rowsType.getElementType();
    const int64_t batch = rowsType.getDimSize(1);
    const int64_t channels = rowsType.getDimSize(3);
    const auto index = [&](int64_t value) {
      return OpFoldResult(rewriter.getIndexAttr(value));
    };
    Value input = tensor::CollapseShapeOp::create(
        rewriter, loc,
        RankedTensorType::get({batch, rowsType.getDimSize(2), channels},
                              element),
        rows, SmallVector<ReassociationIndices>{{0, 1}, {2}, {3}});
    Value length = tensor::DimOp::create(rewriter, loc, input, 1);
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
        RankedTensorType::get({batch, kernelSize - 1, channels}, element);
    auto currentType =
        RankedTensorType::get({batch, staticTokens, channels}, element);
    Value past, current;
    // Rows that are the window concatenated with the step's tokens: the
    // convolution reads the two where they are.
    Value window, step;
    if (auto concat = rows.getDefiningOp<tensor::ConcatOp>();
        concat && concat.getDim() == 2 && concat.getInputs().size() == 2) {
      window = concat.getInputs()[0];
      step = concat.getInputs()[1];
    } else if (auto concat = rows.getDefiningOp<ggml::ConcatOp>();
               concat && concat.getDimension() == 1) {
      window = concat.getLhs();
      step = concat.getRhs();
    }
    if (window) {
      auto windowType = cast<RankedTensorType>(window.getType());
      auto stepType = cast<RankedTensorType>(step.getType());
      if (windowType.getDimSize(2) == kernelSize - 1 &&
          windowType.getDimSize(1) == batch &&
          stepType.getDimSize(1) == batch) {
        const SmallVector<ReassociationIndices> rowsOf{{0, 1}, {2}, {3}};
        past = tensor::CollapseShapeOp::create(rewriter, loc, pastType, window,
                                               rowsOf);
        current = tensor::CollapseShapeOp::create(
            rewriter, loc,
            RankedTensorType::get({batch, stepType.getDimSize(2), channels},
                                  element),
            step, rowsOf);
        if (cast<RankedTensorType>(current.getType()) != currentType)
          current = tensor::CastOp::create(rewriter, loc, currentType, current);
        // The sizes from the parts, not from their concatenation.
        tokens = tensor::DimOp::create(rewriter, loc, current, 1);
        if (dynamicBatch)
          sequences = tensor::DimOp::create(rewriter, loc, current, 0);
      }
    }
    if (!past) {
      past = tensor::ExtractSliceOp::create(
          rewriter, loc, pastType, input,
          SmallVector<OpFoldResult>{index(0), index(0), index(0)},
          SmallVector<OpFoldResult>{batchSize, index(kernelSize - 1),
                                    index(channels)},
          SmallVector<OpFoldResult>{index(1), index(1), index(1)});
      current = tensor::ExtractSliceOp::create(
          rewriter, loc, input,
          SmallVector<OpFoldResult>{index(0), index(kernelSize - 1), index(0)},
          SmallVector<OpFoldResult>{batchSize,
                                    ShapedType::isDynamic(staticTokens)
                                        ? OpFoldResult(tokens)
                                        : index(staticTokens),
                                    index(channels)},
          SmallVector<OpFoldResult>{index(1), index(1), index(1)});
    }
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
    ggml::UnaryOp silu;
    if (op->hasOneUse())
      if (auto unary = dyn_cast<ggml::UnaryOp>(*op->getUsers().begin());
          unary && unary.getUnaryKind() == ggml::UnaryKind::Silu &&
          unary.getResult().getType() == op.getResult().getType())
        silu = unary;
    auto conv = hip::CausalConvWithStateOp::create(
        rewriter, loc, TypeRange{currentType, pastType}, context, current,
        weight, Value(), past, outputInit, stateInit,
        /*activation=*/silu ? "silu" : "none", /*ndim=*/1,
        /*channelsLast=*/true, /*dilation=*/1, /*stateChannelsLast=*/true);
    Value result = tensor::ExpandShapeOp::create(
        rewriter, loc, resultType, conv->getResult(0),
        SmallVector<ReassociationIndices>{{0, 1}, {2}, {3}});
    Operation *replaced = silu ? silu.getOperation() : op.getOperation();
    copyGgmlResultProvenanceAttrs(replaced, result.getDefiningOp());
    result.getDefiningOp()->setAttr("ggml.contiguous",
                                    rewriter.getBoolAttr(true));
    rewriter.replaceOp(replaced, result);
    if (silu)
      rewriter.eraseOp(op);
    return success();
  }
};

/// keep_replayed, when the rule keeps the state its replay leaves.
static UnitAttr keepReplayed(ggml::GatedDeltaNetOp op,
                             PatternRewriter &rewriter) {
  return op.hasReplay() && op.getKeepReplayed() != 0 ? rewriter.getUnitAttr()
                                                     : UnitAttr();
}

/// GGML's GATED_DELTA_NET, as hip.gated_delta_net_ggml: the packed result's
/// rows, B * T attention rows and K * D * B state rows, from the value's
/// sequences and tokens, a replay's pending tokens run first.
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
        op.getReplay(), init, rewriter.getI64IntegerAttr(snapshots),
        keepReplayed(op, rewriter));
    copyGgmlResultProvenanceAttrs(op, lowered);
    lowered->setAttr("ggml.contiguous", rewriter.getBoolAttr(true));
    rewriter.replaceOp(op, lowered.getResultTensors());
    return success();
  }
};

static bool isScaledShapeExpr(Attribute attribute, Attribute of, int64_t scale);
static std::optional<int64_t> constantShapeExpr(Attribute attribute);
static Value throughReshapes(Value value);
static bool isWholeOf(Value value, Value cache);
static Value singleSlotCacheRead(Value value, int64_t elements);

/// GGML's SSM_SCAN with one decay a head and one state snapshot (Mamba-2
/// without speculative decoding's rollback): hip.ssm_scan into the packed
/// row, the outputs and then each sequence's final state - or, when they are
/// copied over all of a one-row cache the scan reads them from, over the
/// cache directly; with Mamba-2's D x added to the outputs when their one
/// reader adds it; and with dt's bias added on the way when dt is the sum.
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
    ScanFolds folds = scanFolds(op, heads, width, stateWidth);
    Value skip;
    if (folds.skipAdd) {
      Value d = folds.skipAdd.getRhs().getDefiningOp<ggml::MulOp>().getRhs();
      skip =
          reshapeTensor(rewriter, loc, d,
                        RankedTensorType::get({heads}, rewriter.getF32Type()),
                        {rewriter.getIndexAttr(heads)});
    }
    Value dt = op.getDt();
    Value dtBias;
    if (folds.dtAdd) {
      dt = folds.dtAdd.getLhs();
      dtBias =
          reshapeTensor(rewriter, loc, folds.dtAdd.getRhs(),
                        RankedTensorType::get({heads}, rewriter.getF32Type()),
                        {rewriter.getIndexAttr(heads)});
    }
    SmallVector<Value> outputs{init};
    SmallVector<Type> types{resultType};
    if (folds.stateCopy) {
      auto cacheType = cast<RankedTensorType>(folds.cache.getType());
      outputs.push_back(bufferization::AllocTensorOp::create(
          rewriter, loc, cacheType, ValueRange{}));
      types.push_back(cacheType);
    }
    auto lowered = hip::SsmScanOp::create(
        rewriter, loc, types, *context, op.getState(), op.getX(), dt, op.getA(),
        op.getB(), op.getC(), op.getIds(), skip, dtBias, outputs);
    copyGgmlResultProvenanceAttrs(op, lowered);
    lowered->setAttr("ggml.contiguous", rewriter.getBoolAttr(true));
    if (folds.stateCopy) {
      ggml::CpyOp copy = folds.stateCopy;
      for (StringRef name :
           {"ggml.storage_byte_length", "ggml.value_id", "ggml.source_name",
            "ggml.ne", "ggml.nb", "ggml.storage_offset", "ggml.contiguous"})
        if (Attribute attribute =
                ggml::getProvenanceAttr(copy.getResult(), name))
          lowered->setAttr((name + "#1").str(), attribute);
      Value written = lowered.getResultTensors()[1];
      if (written.getType() != copy.getResult().getType()) {
        auto copyType = cast<RankedTensorType>(copy.getResult().getType());
        SmallVector<OpFoldResult> sizes;
        for (int64_t extent : copyType.getShape())
          sizes.push_back(rewriter.getIndexAttr(extent));
        written = reshapeTensor(rewriter, loc, written, copyType, sizes);
      }
      Operation *destination = copy.getDestination().getDefiningOp();
      Operation *states = copy.getSource().getDefiningOp();
      rewriter.replaceOp(copy, written);
      if (destination && destination->use_empty())
        rewriter.eraseOp(destination);
      if (states->use_empty())
        rewriter.eraseOp(states);
    }
    if (folds.skipAdd) {
      // The outputs' view now holds y + D x: the addition reads it as it is.
      Operation *product = folds.skipAdd.getRhs().getDefiningOp();
      rewriter.replaceOp(folds.skipAdd, folds.skipAdd.getLhs());
      if (product->use_empty())
        rewriter.eraseOp(product);
    }
    // The addition, read by nothing now, converts and is left dead.
    rewriter.replaceOp(op, lowered.getResultTensors()[0]);
    return success();
  }

private:
  /// What of the scan's readers the scan does itself: Mamba-2's D, the
  /// outputs' view's one reader adding x times one value a head; and the
  /// final states' copy over all of a one-row cache the states are read from;
  /// and dt as the sum, read only by the scan, of a value and one bias a head.
  struct ScanFolds {
    ggml::AddOp skipAdd;
    ggml::AddOp dtAdd;
    ggml::CpyOp stateCopy;
    Value cache;
  };

  static ScanFolds scanFolds(ggml::SsmScanOp op, int64_t heads, int64_t width,
                             int64_t stateWidth) {
    ScanFolds folds;
    auto xType = cast<RankedTensorType>(op.getX().getType());
    const int64_t stateElements = heads * width * stateWidth;
    if (auto add = op.getDt().getDefiningOp<ggml::AddOp>()) {
      auto biasType = dyn_cast<RankedTensorType>(add.getRhs().getType());
      if (add->hasOneUse() && biasType && biasType.hasStaticShape() &&
          biasType.getElementType().isF32() &&
          biasType.getNumElements() == heads &&
          biasType.getDimSize(3) == heads &&
          add.getLhs().getType() == add.getResult().getType())
        folds.dtAdd = add;
    }
    for (Operation *user : op->getUsers()) {
      auto view = dyn_cast<ggml::ViewOp>(user);
      Attribute offset =
          view ? getConvertedGgmlOffset(view.getResult()) : Attribute();
      if (!offset || !view->hasOneUse())
        continue;
      Operation *reader = *view->getUsers().begin();
      if (constantShapeExpr(offset) == 0) {
        // y + D * x.
        auto add = dyn_cast<ggml::AddOp>(reader);
        auto mul =
            add ? add.getRhs().getDefiningOp<ggml::MulOp>() : ggml::MulOp{};
        auto dType = mul ? dyn_cast<RankedTensorType>(mul.getRhs().getType())
                         : RankedTensorType{};
        if (add && add.getLhs() == view.getResult() && mul &&
            mul->hasOneUse() && mul.getLhs() == op.getX() && dType &&
            dType.hasStaticShape() && dType.getElementType().isF32() &&
            dType.getNumElements() == heads && dType.getDimSize(2) == heads &&
            add.getResult().getType() == view.getResult().getType())
          folds.skipAdd = add;
        continue;
      }
      // The final states, copied over all of a one-row cache.
      auto copy = dyn_cast<ggml::CpyOp>(reader);
      Value cache = throughReshapes(op.getState());
      auto cacheType = dyn_cast<RankedTensorType>(cache.getType());
      auto statesType = dyn_cast<RankedTensorType>(view.getResult().getType());
      // The view is the packed result's last H * D * S values: one
      // sequence's final states (they follow the outputs).
      ArrayRef<Attribute> resultStrides =
          getConvertedGgmlStrides(op.getResult());
      std::optional<ggml::ShapeExprView> start = ggml::getShapeExprView(offset);
      std::optional<ggml::ShapeExprView> end =
          resultStrides.size() == 4 ? ggml::getShapeExprView(resultStrides[1])
                                    : std::nullopt;
      if (!start || !end || !start->hasSameTerms(*end) ||
          end->offset - start->offset != stateElements * 4 ||
          xType.getDimSize(0) != 1 || !copy ||
          copy.getSource() != view.getResult() ||
          copy.getImplicitDestination() || !copy.getDestination() ||
          !isa<BlockArgument>(cache) || !cacheType ||
          !cacheType.hasStaticShape() || !cacheType.getElementType().isF32() ||
          cacheType.getNumElements() != stateElements || !statesType ||
          !statesType.hasStaticShape() ||
          statesType.getNumElements() != stateElements ||
          !isWholeOf(copy.getDestination(), cache) ||
          copy.getResult().getType() != copy.getDestination().getType())
        continue;
      folds.stateCopy = copy;
      folds.cache = cache;
    }
    return folds;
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
        op.getState(), op.getReplay(), copied, ValueRange{init, cacheInit},
        rewriter.getI64IntegerAttr(snapshots),
        rewriter.getI64IntegerAttr(*firstByte / 4),
        rewriter.getI64IntegerAttr(*strideBytes / 4),
        keepReplayed(op, rewriter));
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

/// The value `value` is made from by reshapes alone.
static Value throughReshapes(Value value) {
  while (auto reshape = value.getDefiningOp<ggml::ReshapeOp>())
    value = reshape.getInput();
  return value;
}

/// Whether `value` is all of `cache`'s elements, in order, from its start: the
/// cache itself, reshaped, or a dense view of it at offset zero.
static Value wholeBlockArgument(Value value);

static bool isWholeOf(Value value, Value cache) {
  if (isa<BlockArgument>(cache) && wholeBlockArgument(value) == cache)
    return true;
  auto cacheType = cast<RankedTensorType>(cache.getType());
  while (true) {
    value = throughReshapes(value);
    if (value == cache)
      return true;
    auto view = value.getDefiningOp<ggml::ViewOp>();
    auto type = dyn_cast<RankedTensorType>(value.getType());
    Attribute offset =
        view ? getConvertedGgmlOffset(view.getResult()) : nullptr;
    if (!view || !type || !type.hasStaticShape() ||
        type.getNumElements() != cacheType.getNumElements() || !offset ||
        constantShapeExpr(offset) != 0 ||
        deriveConvertedContiguity(view.getResult()) != ggml::Contiguity::Dense)
      return false;
    value = view.getInput();
  }
}

/// The copy of the state a GATED_DELTA_NET of one sequence makes over all of
/// `cache`: the result read through views alone, of its attention rows (at
/// offset zero) and of the one state after them (`tokens` rows on), which
/// only that copy reads. Sets `states` to the state's view.
static ggml::CpyOp stateCopyOverCache(ggml::GatedDeltaNetOp op, Value cache,
                                      Attribute tokens, ggml::ViewOp &states) {
  auto valueType = cast<RankedTensorType>(op.getValue().getType());
  const int64_t heads = valueType.getDimSize(2);
  const int64_t width = valueType.getDimSize(3);
  states = {};
  for (Operation *user : op->getUsers()) {
    auto view = dyn_cast<ggml::ViewOp>(user);
    if (!view)
      return {};
    Attribute offset = getConvertedGgmlOffset(view.getResult());
    if (!offset)
      return {};
    if (constantShapeExpr(offset) == 0) {
      // The attention's rows alone.
      bool attention = deriveConvertedContiguity(view.getResult()) ==
                       ggml::Contiguity::Dense;
      for (int64_t dimension : llvm::seq<int64_t>(0, 4))
        attention = attention &&
                    haveEquivalentGgmlDimensionExtent(
                        view.getResult(), dimension, op.getValue(), dimension);
      if (!attention)
        return {};
      continue;
    }
    if (states || !isScaledShapeExpr(offset, tokens, heads * width * 4))
      return {};
    states = view;
  }
  auto statesType =
      states ? dyn_cast<RankedTensorType>(states.getResult().getType())
             : RankedTensorType{};
  if (!statesType || !statesType.hasStaticShape() ||
      statesType.getNumElements() != heads * width * width ||
      deriveConvertedContiguity(states.getResult()) !=
          ggml::Contiguity::Dense ||
      !states->hasOneUse())
    return {};
  auto copy = dyn_cast<ggml::CpyOp>(*states->getUsers().begin());
  if (!copy || copy.getSource() != states.getResult() ||
      copy.getImplicitDestination() || !copy.getDestination() ||
      !isWholeOf(copy.getDestination(), cache) ||
      copy.getResult().getType() != copy.getDestination().getType())
    return {};
  return copy;
}

/// GGML's GATED_DELTA_NET of one sequence whose recurrent state lives in a
/// cache of that one slot (llama.cpp's recurrent memory of a single
/// sequence), read through GET_ROWS (or whole) and written back by a copy:
///
///   %s = reshape(view(get_rows(%cache, %ids)))   the slot (%ids can only be 0)
///   %r = gated_delta_net ..., %s
///   %w = cpy(view %r [the state after the step], view %cache [all of it])
///
/// as hip.gated_delta_net_ggml_cache reading the state from the cache and
/// writing the new one over it: no gathered copy of the state, no copy back.
/// Each thread of the rule reads its part of the state before it writes it.
/// A replay of pending tokens (speculative decoding's) runs in the same rule;
/// kept, the state it leaves is the one written.
struct GatedDeltaNetStateInPlace final
    : OpRewritePattern<ggml::GatedDeltaNetOp> {
  GatedDeltaNetStateInPlace(MLIRContext *context)
      : OpRewritePattern(context, /*benefit=*/3) {}

  LogicalResult matchAndRewrite(ggml::GatedDeltaNetOp op,
                                PatternRewriter &rewriter) const override {
    auto valueType = cast<RankedTensorType>(op.getValue().getType());
    const int64_t sequences = valueType.getDimSize(0);
    const int64_t heads = valueType.getDimSize(2);
    const int64_t width = valueType.getDimSize(3);
    if (sequences != 1 || ShapedType::isDynamic(heads) ||
        ShapedType::isDynamic(width) || op.getStateSnapshotCount() != 1 ||
        cast<RankedTensorType>(op.getDecay().getType()).getDimSize(3) != 1)
      return failure();
    const int64_t stateElements = heads * width * width;
    Attribute tokens = getGgmlDimensionExpression(op.getValue(), 1, 4);
    if (!tokens)
      return failure();

    // The state read: the first row GET_ROWS takes of a one-row cache, or
    // the cache read whole.
    Value cache = singleSlotCacheRead(op.getState(), stateElements);
    if (!cache)
      return failure();
    auto cacheType = cast<RankedTensorType>(cache.getType());

    // The state written: the views of the result are the attention's and the
    // state's, copied over all of the cache.
    ggml::ViewOp states;
    ggml::CpyOp copy = stateCopyOverCache(op, cache, tokens, states);
    if (!copy)
      return failure();

    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    const Location loc = op.getLoc();
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    SmallVector<Value> dynamicSizes;
    if (resultType.isDynamicDim(2)) {
      Value attention = tensor::DimOp::create(rewriter, loc, op.getValue(), 1);
      dynamicSizes.push_back(arith::AddIOp::create(
          rewriter, loc, attention,
          arith::ConstantIndexOp::create(rewriter, loc, width)));
    }
    Value init =
        tensor::EmptyOp::create(rewriter, loc, resultType.getShape(),
                                resultType.getElementType(), dynamicSizes);
    auto stateType = cast<RankedTensorType>(op.getState().getType());
    SmallVector<OpFoldResult> stateSizes;
    for (int64_t extent : stateType.getShape())
      stateSizes.push_back(rewriter.getIndexAttr(extent));
    Value state = reshapeTensor(rewriter, loc, cache, stateType, stateSizes);
    // The output the copy is, written over the cache's buffer (the state
    // output's storage); no copy of the cache, the slot being all of it.
    Value cacheInit = bufferization::AllocTensorOp::create(
        rewriter, loc, cacheType, ValueRange{});
    auto lowered = hip::GatedDeltaNetGgmlCacheOp::create(
        rewriter, loc, TypeRange{resultType, cacheType}, *context,
        op.getQuery(), op.getKey(), op.getValue(), op.getDecay(), op.getBeta(),
        state, op.getReplay(), /*cache=*/Value(), ValueRange{init, cacheInit},
        rewriter.getI64IntegerAttr(1), rewriter.getI64IntegerAttr(0),
        rewriter.getI64IntegerAttr(0), keepReplayed(op, rewriter));
    copyGgmlResultProvenanceAttrs(op, lowered);
    lowered->setAttr("ggml.contiguous", rewriter.getBoolAttr(true));
    for (StringRef name :
         {"ggml.storage_byte_length", "ggml.value_id", "ggml.source_name",
          "ggml.ne", "ggml.nb", "ggml.storage_offset", "ggml.contiguous"})
      if (Attribute attribute = ggml::getProvenanceAttr(copy.getResult(), name))
        lowered->setAttr((name + "#1").str(), attribute);
    Value written = lowered.getResultTensors()[1];
    if (written.getType() != copy.getResult().getType()) {
      auto copyType = cast<RankedTensorType>(copy.getResult().getType());
      SmallVector<OpFoldResult> sizes;
      for (int64_t extent : copyType.getShape())
        sizes.push_back(rewriter.getIndexAttr(extent));
      written = reshapeTensor(rewriter, loc, written, copyType, sizes);
    }
    Operation *destination = copy.getDestination().getDefiningOp();
    rewriter.replaceOp(copy, written);
    if (destination && destination->use_empty())
      rewriter.eraseOp(destination);
    rewriter.eraseOp(states);
    rewriter.replaceOp(op, lowered.getResultTensors()[0]);
    // The gathered state, read no more.
    Operation *reader = op.getState().getDefiningOp();
    while (reader && reader->use_empty() &&
           isa<ggml::ReshapeOp, ggml::ViewOp, ggml::GetRowsOp>(reader)) {
      Operation *next = reader->getOperand(0).getDefiningOp();
      rewriter.eraseOp(reader);
      reader = next;
    }
    return success();
  }
};

static bool isSingleRowSelfMove(ggml::CpyOp copy);

/// The block argument `value` is all of, through reshapes, dense views of all
/// of it at offset zero, and moves of its one row onto itself.
static Value wholeBlockArgument(Value value) {
  while (true) {
    value = throughReshapes(value);
    if (isa<BlockArgument>(value))
      return value;
    if (auto copy = value.getDefiningOp<ggml::CpyOp>();
        copy && isSingleRowSelfMove(copy)) {
      value = copy.getDestination();
      continue;
    }
    auto view = value.getDefiningOp<ggml::ViewOp>();
    if (!view)
      return {};
    auto type = dyn_cast<RankedTensorType>(value.getType());
    auto inputType = dyn_cast<RankedTensorType>(view.getInput().getType());
    Attribute offset = getConvertedGgmlOffset(view.getResult());
    if (!type || !inputType || !type.hasStaticShape() ||
        !inputType.hasStaticShape() ||
        type.getNumElements() != inputType.getNumElements() || !offset ||
        constantShapeExpr(offset) != 0 ||
        deriveConvertedContiguity(view.getResult()) != ggml::Contiguity::Dense)
      return {};
    value = view.getInput();
  }
}

/// Whether `cache` is a dense f32 block argument of `elements` values from its
/// buffer's start.
static bool isSingleSlotCache(Value cache, int64_t elements) {
  auto cacheType = dyn_cast<RankedTensorType>(cache.getType());
  Attribute cacheOffset = getConvertedGgmlOffset(cache);
  return isa<BlockArgument>(cache) && cacheType && cacheType.hasStaticShape() &&
         cacheType.getElementType().isF32() &&
         cacheType.getNumElements() == elements && cacheOffset &&
         constantShapeExpr(cacheOffset) == 0 &&
         deriveConvertedContiguity(cache) == ggml::Contiguity::Dense;
}

/// The cache block argument a one-row GET_ROWS of it is read from, through
/// reshapes and a view of its first row: llama.cpp's read of a recurrent
/// state of one sequence (the only row, so whatever the ids, row 0). Or the
/// cache read whole, where the state was moved into it first (see
/// SingleRowCacheSelfMove).
static Value singleSlotCacheRead(Value value, int64_t elements) {
  if (Value cache = wholeBlockArgument(value))
    return isSingleSlotCache(cache, elements) ? cache : Value();
  auto view = throughReshapes(value).getDefiningOp<ggml::ViewOp>();
  auto rows = view ? view.getInput().getDefiningOp<ggml::GetRowsOp>()
                   : ggml::GetRowsOp{};
  if (!rows || !rows->hasOneUse() || !view->hasOneUse())
    return {};
  Value cache = throughReshapes(rows.getData());
  auto cacheType = dyn_cast<RankedTensorType>(cache.getType());
  Attribute viewOffset = getConvertedGgmlOffset(view.getResult());
  Attribute cacheOffset = getConvertedGgmlOffset(cache);
  if (!isa<BlockArgument>(cache) || !cacheType || !cacheType.hasStaticShape() ||
      !cacheType.getElementType().isF32() ||
      cacheType.getNumElements() != elements || !viewOffset ||
      constantShapeExpr(viewOffset) != 0 || !cacheOffset ||
      constantShapeExpr(cacheOffset) != 0 ||
      deriveConvertedContiguity(cache) != ggml::Contiguity::Dense)
    return {};
  return cache;
}

/// Whether `copy` is llama.cpp's move of a gathered recurrent state into its
/// cell, when the cache has one row:
///
///   %g = get_rows(%cache, %ids)          (%ids can only be 0)
///   %w = cpy(view %g [its first row], view %cache [all of it])
///
/// It copies the cache onto itself: %w is the cache as it was.
static bool isSingleRowSelfMove(ggml::CpyOp copy) {
  if (copy.getImplicitDestination() || !copy.getDestination() ||
      copy.getResult().getType() != copy.getDestination().getType())
    return false;
  auto view = copy.getSource().getDefiningOp<ggml::ViewOp>();
  auto rows = view ? view.getInput().getDefiningOp<ggml::GetRowsOp>()
                   : ggml::GetRowsOp{};
  if (!rows)
    return false;
  auto viewType = dyn_cast<RankedTensorType>(view.getResult().getType());
  auto dataType = dyn_cast<RankedTensorType>(rows.getData().getType());
  Attribute viewOffset = getConvertedGgmlOffset(view.getResult());
  if (!viewType || !viewType.hasStaticShape() || !dataType ||
      !dataType.hasStaticShape() ||
      dataType.getNumElements() != dataType.getShape().back() ||
      viewType.getNumElements() != dataType.getNumElements() || !viewOffset ||
      constantShapeExpr(viewOffset) != 0 ||
      deriveConvertedContiguity(view.getResult()) != ggml::Contiguity::Dense)
    return false;
  Value cache = wholeBlockArgument(rows.getData());
  return cache && isSingleSlotCache(cache, dataType.getNumElements()) &&
         wholeBlockArgument(copy.getDestination()) == cache;
}

/// Drops the move isSingleRowSelfMove describes: its readers read the cache.
struct SingleRowCacheSelfMove final : OpRewritePattern<ggml::CpyOp> {
  SingleRowCacheSelfMove(MLIRContext *context)
      : OpRewritePattern(context, /*benefit=*/5) {}

  LogicalResult matchAndRewrite(ggml::CpyOp copy,
                                PatternRewriter &rewriter) const override {
    if (!isSingleRowSelfMove(copy))
      return failure();
    rewriter.replaceOp(copy, copy.getDestination());
    return success();
  }
};

/// The first row of a GET_ROWS of a tensor of one row: that row, whatever the
/// ids (each valid id is 0) - llama.cpp's read of a speculative step's pending
/// inputs of a single sequence. The view reads the tensor itself; no gather.
struct SingleRowGetRowsView final : OpRewritePattern<ggml::ViewOp> {
  SingleRowGetRowsView(MLIRContext *context)
      : OpRewritePattern(context, /*benefit=*/5) {}

  LogicalResult matchAndRewrite(ggml::ViewOp view,
                                PatternRewriter &rewriter) const override {
    auto rows = view.getInput().getDefiningOp<ggml::GetRowsOp>();
    if (!rows)
      return failure();
    auto viewType = dyn_cast<RankedTensorType>(view.getResult().getType());
    auto dataType = dyn_cast<RankedTensorType>(rows.getData().getType());
    Attribute viewOffset = getConvertedGgmlOffset(view.getResult());
    if (!viewType || !viewType.hasStaticShape() || !dataType ||
        !dataType.hasStaticShape() ||
        dataType.getNumElements() != dataType.getShape().back() ||
        viewType.getElementType() != dataType.getElementType() ||
        viewType.getNumElements() != dataType.getNumElements() || !viewOffset ||
        constantShapeExpr(viewOffset) != 0 ||
        deriveConvertedContiguity(view.getResult()) !=
            ggml::Contiguity::Dense ||
        deriveConvertedContiguity(rows.getData()) != ggml::Contiguity::Dense)
      return failure();
    if (viewType == dataType) {
      rewriter.replaceOp(view, rows.getData());
    } else {
      SmallVector<OpFoldResult> sizes;
      for (int64_t extent : viewType.getShape())
        sizes.push_back(rewriter.getIndexAttr(extent));
      rewriter.replaceOp(view, reshapeTensor(rewriter, view.getLoc(),
                                             rows.getData(), viewType, sizes));
    }
    if (rows->use_empty())
      rewriter.eraseOp(rows);
    return success();
  }
};

/// Erases `op` and what made its input, while nothing else reads them.
static void eraseUnusedChain(PatternRewriter &rewriter, Operation *op) {
  while (op && op->use_empty() &&
         isa<ggml::ReshapeOp, ggml::ViewOp, ggml::GetRowsOp, ggml::PermuteOp>(
             op)) {
    Operation *next = op->getOperand(0).getDefiningOp();
    rewriter.eraseOp(op);
    op = next;
  }
}

/// GGML's SSM_CONV of one sequence whose carried columns live in a cache of
/// that one slot (llama.cpp's recurrent memory of a single sequence):
///
///   %s   = reshape(view(get_rows(%cache, %ids)))         [1, 1, C, K - 1]
///   %cat = concat(%s, permute(%x), 0)                    [1, 1, C, K-1+T]
///   %y   = ssm_conv(%cat, %w)   [, silu(%y)]             [1, 1, T, C]
///   cpy(view %cat [its last K - 1 columns], view %cache [all of it])
///
/// as hip.ssm_conv_ggml_cache over the token-major %x [1, 1, T, C], reading
/// the columns from the cache and writing the new ones over them: no
/// gathered state, no concatenation, transposes or copy back.
struct SsmConvStateInPlace final : OpRewritePattern<ggml::SsmConvOp> {
  SsmConvStateInPlace(MLIRContext *context)
      : OpRewritePattern(context, /*benefit=*/3) {}

  LogicalResult matchAndRewrite(ggml::SsmConvOp op,
                                PatternRewriter &rewriter) const override {
    auto kernelType = cast<RankedTensorType>(op.getKernel().getType());
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    if (!kernelType.hasStaticShape() || kernelType.getRank() != 4 ||
        !kernelType.getElementType().isF32() || resultType.getRank() != 4 ||
        resultType.getDimSize(0) != 1 || resultType.getDimSize(1) != 1)
      return failure();
    const int64_t kernel = kernelType.getDimSize(3);
    const int64_t channels = kernelType.getDimSize(2);
    if (kernel < 2 || kernel > 4 || resultType.getDimSize(3) != channels)
      return failure();
    auto concat = op.getInput().getDefiningOp<ggml::ConcatOp>();
    if (!concat || concat.getDimension() != 0)
      return failure();
    Value cache = singleSlotCacheRead(concat.getLhs(), channels * (kernel - 1));
    auto permute = concat.getRhs().getDefiningOp<ggml::PermuteOp>();
    if (!cache || !permute || !permute->hasOneUse())
      return failure();
    SmallVector<int64_t> axes;
    for (Attribute axis : permute.getAxes())
      axes.push_back(cast<IntegerAttr>(axis).getInt());
    Value x = throughReshapes(permute.getInput());
    auto xType = dyn_cast<RankedTensorType>(x.getType());
    // %x may be a view - a column range of a projection's rows (Mamba-2's
    // xBC of its in_proj): the operation reads it as a value, made dense
    // where it is not (a projection read in ranges makes each its own).
    if (axes != SmallVector<int64_t>{1, 0, 2, 3} || !xType ||
        xType.getShape() != resultType.getShape() ||
        !xType.getElementType().isF32() ||
        !haveEquivalentGgmlDimensionExtent(x, 2, op.getResult(), 2))
      return failure();
    Attribute tokens = getGgmlDimensionExpression(x, 2, 4);
    if (!tokens)
      return failure();

    // The concatenation's readers: the convolution, and the view of its new
    // columns copied over the cache.
    ggml::ViewOp columns;
    for (Operation *user : concat->getUsers()) {
      if (user == op.getOperation())
        continue;
      auto view = dyn_cast<ggml::ViewOp>(user);
      if (!view || columns)
        return failure();
      columns = view;
    }
    auto columnsType =
        columns ? dyn_cast<RankedTensorType>(columns.getResult().getType())
                : RankedTensorType{};
    Attribute columnsOffset =
        columns ? getConvertedGgmlOffset(columns.getResult()) : nullptr;
    if (!columnsType ||
        columnsType.getShape() !=
            ArrayRef<int64_t>{1, 1, channels, kernel - 1} ||
        !columnsOffset || !isScaledShapeExpr(columnsOffset, tokens, 4) ||
        !columns->hasOneUse())
      return failure();
    auto copy = dyn_cast<ggml::CpyOp>(*columns->getUsers().begin());
    if (!copy || copy.getSource() != columns.getResult() ||
        copy.getImplicitDestination() || !copy.getDestination() ||
        !isWholeOf(copy.getDestination(), cache) ||
        copy.getResult().getType() != copy.getDestination().getType())
      return failure();
    // The convolution's bias (an ADD of a row of C values) and SiLU, each when
    // it is the one reader of what comes before it.
    ggml::AddOp biasAdd;
    if (op->hasOneUse())
      if (auto add = dyn_cast<ggml::AddOp>(*op->getUsers().begin());
          add && add.getLhs() == op.getResult() &&
          add.getResult().getType() == op.getResult().getType()) {
        auto biasType = dyn_cast<RankedTensorType>(add.getRhs().getType());
        if (biasType && biasType.hasStaticShape() &&
            biasType.getElementType().isF32() &&
            biasType.getNumElements() == channels &&
            biasType.getShape().back() == channels)
          biasAdd = add;
      }
    Operation *beforeSilu =
        biasAdd ? biasAdd.getOperation() : op.getOperation();
    ggml::UnaryOp silu;
    if (beforeSilu->hasOneUse())
      if (auto unary = dyn_cast<ggml::UnaryOp>(*beforeSilu->getUsers().begin());
          unary && unary.getUnaryKind() == ggml::UnaryKind::Silu &&
          unary.getResult().getType() == op.getResult().getType())
        silu = unary;

    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    const Location loc = op.getLoc();
    Value weights = reshapeTensor(
        rewriter, loc, op.getKernel(),
        RankedTensorType::get({channels, kernel}, rewriter.getF32Type()),
        {rewriter.getIndexAttr(channels), rewriter.getIndexAttr(kernel)});
    Value outputInit = createGgmlEmptyTensor(rewriter, loc, resultType, x);
    auto cacheType = cast<RankedTensorType>(cache.getType());
    Value cacheInit = bufferization::AllocTensorOp::create(
        rewriter, loc, cacheType, ValueRange{});
    if (!outputInit)
      return failure();
    Value bias = biasAdd ? reshapeTensor(rewriter, loc, biasAdd.getRhs(),
                                         RankedTensorType::get(
                                             {channels}, rewriter.getF32Type()),
                                         {rewriter.getIndexAttr(channels)})
                         : Value();
    auto lowered = hip::SsmConvGgmlCacheOp::create(
        rewriter, loc, TypeRange{resultType, cacheType}, *context, x, weights,
        cache, bias, Value(), ValueRange{outputInit, cacheInit},
        rewriter.getI64IntegerAttr(kernel),
        rewriter.getStringAttr(silu ? "silu" : "none"));
    Operation *replaced = silu ? silu.getOperation() : beforeSilu;
    copyGgmlResultProvenanceAttrs(replaced, lowered);
    lowered->setAttr("ggml.contiguous", rewriter.getBoolAttr(true));
    for (StringRef name :
         {"ggml.storage_byte_length", "ggml.value_id", "ggml.source_name",
          "ggml.ne", "ggml.nb", "ggml.storage_offset", "ggml.contiguous"})
      if (Attribute attribute = ggml::getProvenanceAttr(copy.getResult(), name))
        lowered->setAttr((name + "#1").str(), attribute);
    Value written = lowered.getResultTensors()[1];
    if (written.getType() != copy.getResult().getType()) {
      auto copyType = cast<RankedTensorType>(copy.getResult().getType());
      SmallVector<OpFoldResult> sizes;
      for (int64_t extent : copyType.getShape())
        sizes.push_back(rewriter.getIndexAttr(extent));
      written = reshapeTensor(rewriter, loc, written, copyType, sizes);
    }
    Operation *destination = copy.getDestination().getDefiningOp();
    rewriter.replaceOp(copy, written);
    if (destination && destination->use_empty())
      rewriter.eraseOp(destination);
    rewriter.eraseOp(columns);
    Value state = concat.getLhs();
    rewriter.replaceOp(replaced, lowered.getResultTensors()[0]);
    if (silu && biasAdd)
      rewriter.eraseOp(biasAdd);
    if (replaced != op.getOperation())
      rewriter.eraseOp(op);
    rewriter.eraseOp(concat);
    eraseUnusedChain(rewriter, permute);
    eraseUnusedChain(rewriter, state.getDefiningOp());
    return success();
  }
};

/// GGML's SSM_CONV of a speculative step (llama.cpp's recurrent memory
/// keeping a step's columns for a rollback): its window rows picked from a
/// cache of token-major rows, the step's tokens after them, and all of the
/// columns written back over the cache's first rows:
///
///   %w   = get_rows(reshape(%cache) [1, 1, R, C], %ids)   [1, 1, K - 1, C]
///   %cat = concat(%w, %x, 1)                               [1, 1, K-1+T, C]
///   %y   = ssm_conv(cont(permute(%cat)), %k) [, silu(%y)]  [1, 1, T, C]
///   store(%cache, cpy(%cat, view reshape(%cache) [its first K - 1 + T rows]))
///
/// as hip.ssm_conv_ggml_cache with the window: nothing gathered, concatenated
/// or copied apart.
struct SsmConvWindowInPlace final : OpRewritePattern<ggml::SsmConvOp> {
  SsmConvWindowInPlace(MLIRContext *context)
      : OpRewritePattern(context, /*benefit=*/3) {}

  LogicalResult matchAndRewrite(ggml::SsmConvOp op,
                                PatternRewriter &rewriter) const override {
    auto kernelType = cast<RankedTensorType>(op.getKernel().getType());
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    if (!kernelType.hasStaticShape() || kernelType.getRank() != 4 ||
        !kernelType.getElementType().isF32() || resultType.getRank() != 4 ||
        resultType.getDimSize(0) != 1 || resultType.getDimSize(1) != 1)
      return failure();
    const int64_t kernel = kernelType.getDimSize(3);
    const int64_t channels = kernelType.getDimSize(2);
    if (kernel < 2 || kernel > 4 || resultType.getDimSize(3) != channels)
      return failure();
    // The input: the transposed copy of the concatenated rows.
    auto cont = op.getInput().getDefiningOp<ggml::ContOp>();
    auto permute = cont ? cont.getInput().getDefiningOp<ggml::PermuteOp>()
                        : ggml::PermuteOp{};
    if (!permute || !cont->hasOneUse() || !permute->hasOneUse())
      return failure();
    SmallVector<int64_t> axes;
    for (Attribute axis : permute.getAxes())
      axes.push_back(cast<IntegerAttr>(axis).getInt());
    auto concat = permute.getInput().getDefiningOp<ggml::ConcatOp>();
    if (axes != SmallVector<int64_t>{1, 0, 2, 3} || !concat ||
        concat.getDimension() != 1)
      return failure();
    // The window: rows of the cache by index.
    auto window = concat.getLhs().getDefiningOp<ggml::GetRowsOp>();
    auto windowType = dyn_cast<RankedTensorType>(concat.getLhs().getType());
    if (!window || !windowType ||
        windowType.getShape() !=
            ArrayRef<int64_t>{1, 1, kernel - 1, channels} ||
        !windowType.getElementType().isF32())
      return failure();
    auto idsType = dyn_cast<RankedTensorType>(window.getIndices().getType());
    auto rowsType = dyn_cast<RankedTensorType>(window.getData().getType());
    if (!idsType || !idsType.getElementType().isInteger(32) ||
        !idsType.hasStaticShape() || idsType.getNumElements() != kernel - 1 ||
        !rowsType || !rowsType.hasStaticShape() || rowsType.getRank() != 4 ||
        rowsType.getDimSize(0) != 1 || rowsType.getDimSize(1) != 1 ||
        rowsType.getDimSize(3) != channels)
      return failure();
    // The step's tokens, token-major.
    Value x = concat.getRhs();
    auto xType = dyn_cast<RankedTensorType>(x.getType());
    if (!xType || xType.getShape() != resultType.getShape() ||
        !xType.getElementType().isF32() ||
        !haveEquivalentGgmlDimensionExtent(x, 2, op.getResult(), 2))
      return failure();

    // The rows' other reader: their copy (through a whole view of them) over
    // the cache's first rows, stored into the cache.
    Operation *other = nullptr;
    for (Operation *user : concat->getUsers()) {
      if (user == permute.getOperation())
        continue;
      if (other)
        return failure();
      other = user;
    }
    auto whole = dyn_cast_or_null<ggml::ViewOp>(other);
    if (whole && (whole.getResult().getType() != concat.getResult().getType() ||
                  !whole->hasOneUse()))
      return failure();
    Operation *copyUser = whole ? *whole->getUsers().begin() : other;
    auto copy = dyn_cast_or_null<ggml::CpyOp>(copyUser);
    Value rows = whole ? whole.getResult() : concat.getResult();
    if (!copy || copy.getSource() != rows || copy.getImplicitDestination() ||
        !copy.getDestination() || !copy->hasOneUse() ||
        cast<RankedTensorType>(copy.getResult().getType()).getShape() !=
            cast<RankedTensorType>(rows.getType()).getShape())
      return failure();
    auto slots = copy.getDestination().getDefiningOp<ggml::ViewOp>();
    Attribute slotsOffset =
        slots ? getConvertedGgmlOffset(slots.getResult()) : nullptr;
    auto store = dyn_cast<ggml::StoreOp>(*copy->getUsers().begin());
    // The cache: a function's state argument, which the window is read from
    // and the rows are written over, from its first row.
    Value cache = store ? store.getStorage() : Value();
    auto cacheType =
        cache ? dyn_cast<RankedTensorType>(cache.getType()) : nullptr;
    if (!slots || !store || store.getValue() != copy.getResult() ||
        !isa<BlockArgument>(cache) || !cacheType ||
        !cacheType.hasStaticShape() ||
        cacheType.getNumElements() != rowsType.getNumElements() ||
        !isWholeOf(window.getData(), cache) ||
        !isWholeOf(slots.getInput(), cache) || !slotsOffset ||
        constantShapeExpr(slotsOffset) != 0 ||
        deriveConvertedContiguity(slots.getResult()) != ggml::Contiguity::Dense)
      return failure();
    ggml::UnaryOp silu;
    if (op->hasOneUse())
      if (auto unary = dyn_cast<ggml::UnaryOp>(*op->getUsers().begin());
          unary && unary.getUnaryKind() == ggml::UnaryKind::Silu &&
          unary.getResult().getType() == op.getResult().getType())
        silu = unary;

    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    const Location loc = op.getLoc();
    Value weights = reshapeTensor(
        rewriter, loc, op.getKernel(),
        RankedTensorType::get({channels, kernel}, rewriter.getF32Type()),
        {rewriter.getIndexAttr(channels), rewriter.getIndexAttr(kernel)});
    Value ids = reshapeTensor(
        rewriter, loc, window.getIndices(),
        RankedTensorType::get({kernel - 1}, rewriter.getI32Type()),
        {rewriter.getIndexAttr(kernel - 1)});
    Value outputInit = createGgmlEmptyTensor(rewriter, loc, resultType, x);
    if (!outputInit)
      return failure();
    Value cacheInit = bufferization::AllocTensorOp::create(
        rewriter, loc, cacheType, ValueRange{});
    auto lowered = hip::SsmConvGgmlCacheOp::create(
        rewriter, loc, TypeRange{resultType, cacheType}, *context, x, weights,
        cache, Value(), ids, ValueRange{outputInit, cacheInit},
        rewriter.getI64IntegerAttr(kernel),
        rewriter.getStringAttr(silu ? "silu" : "none"));
    Operation *replaced = silu ? silu.getOperation() : op.getOperation();
    copyGgmlResultProvenanceAttrs(replaced, lowered);
    lowered->setAttr("ggml.contiguous", rewriter.getBoolAttr(true));
    for (StringRef name :
         {"ggml.storage_byte_length", "ggml.value_id", "ggml.source_name",
          "ggml.ne", "ggml.nb", "ggml.storage_offset", "ggml.contiguous"})
      if (Attribute attribute =
              ggml::getProvenanceAttr(store.getResult(), name))
        lowered->setAttr((name + "#1").str(), attribute);
    rewriter.replaceOp(store, lowered.getResultTensors()[1]);
    rewriter.eraseOp(copy);
    if (whole)
      rewriter.eraseOp(whole);
    eraseUnusedChain(rewriter, slots);
    rewriter.replaceOp(replaced, lowered.getResultTensors()[0]);
    if (replaced != op.getOperation())
      rewriter.eraseOp(op);
    rewriter.eraseOp(cont);
    rewriter.eraseOp(permute);
    rewriter.eraseOp(concat);
    eraseUnusedChain(rewriter, window);
    return success();
  }
};

/// `value` as view(%rows) [1, T, heads, D] at `byteOffset`: %rows.
static Value viewOfRowsAt(Value value, int64_t byteOffset, int64_t heads,
                          int64_t width) {
  auto view = value.getDefiningOp<ggml::ViewOp>();
  auto type = dyn_cast<RankedTensorType>(value.getType());
  Attribute offset = view ? getConvertedGgmlOffset(view.getResult()) : nullptr;
  if (!view || !type || type.getRank() != 4 || type.getDimSize(0) != 1 ||
      type.getDimSize(2) != heads || type.getDimSize(3) != width || !offset ||
      constantShapeExpr(offset) != byteOffset)
    return {};
  ArrayRef<Attribute> strides = getConvertedGgmlStrides(view.getResult());
  if (strides.size() != 4 || constantShapeExpr(strides[0]) != 4 ||
      constantShapeExpr(strides[1]) != width * 4)
    return {};
  return view.getInput();
}

/// `value` as scale(rms_norm(%x), 1 / sqrt(width)): %x and the norm's
/// epsilon. The scale is the rule's alone unless it may be `readElsewhere`.
static std::optional<std::pair<Value, float>>
l2Normalized(Value value, int64_t width, bool readElsewhere = false) {
  auto scale = value.getDefiningOp<ggml::ScaleOp>();
  auto norm = scale ? scale.getInput().getDefiningOp<ggml::RmsNormOp>()
                    : ggml::RmsNormOp{};
  if (!norm || (!readElsewhere && !scale->hasOneUse()) || !norm->hasOneUse() ||
      scale.getBias().convertToDouble() != 0.0 ||
      scale.getScale().convertToFloat() !=
          1.0f / std::sqrt(static_cast<float>(width)))
    return std::nullopt;
  return std::make_pair(norm.getInput(), norm.getEpsilon().convertToFloat());
}

/// What a GGML value's readers look for of a dense value of `like`'s
/// extents that replaces it: its extents, the strides of its elements in
/// order from the start of its own bytes, and that those are all of them; or
/// nothing when an extent is not affine or two vary.
static std::optional<SmallVector<NamedAttribute>>
denseProvenance(Value like, int64_t elementBytes) {
  namespace shape = ggml::shape_expr;
  ArrayRef<Attribute> extents = getConvertedGgmlExtents(like);
  if (extents.size() != 4)
    return std::nullopt;
  MLIRContext *context = like.getContext();
  shape::Arithmetic arithmetic;
  shape::Expr stride = shape::constant(elementBytes);
  SmallVector<Attribute> strides;
  for (Attribute extent : extents) {
    std::optional<ggml::ShapeExprView> view = ggml::getShapeExprView(extent);
    if (!view)
      return std::nullopt;
    strides.push_back(shape::toAttribute(context, stride));
    if (shape::isConstant(*view))
      stride = arithmetic.scale(stride, view->offset);
    else if (shape::isConstant(stride))
      stride = arithmetic.scale(*view, stride.offset);
    else
      return std::nullopt;
    if (arithmetic.hasFailure())
      return std::nullopt;
  }
  Builder builder(context);
  return SmallVector<NamedAttribute>{
      builder.getNamedAttr("ggml.ne", builder.getArrayAttr(extents)),
      builder.getNamedAttr("ggml.nb", builder.getArrayAttr(strides)),
      builder.getNamedAttr("ggml.storage_offset", builder.getI64IntegerAttr(0)),
      builder.getNamedAttr("ggml.storage_byte_length",
                           shape::toAttribute(context, stride)),
      builder.getNamedAttr("ggml.contiguous", builder.getBoolAttr(true))};
}

/// llama.cpp's gated delta net layer of one sequence (Qwen3-Next's and
/// Qwen3.8's linear attention) around its convolution's packed output %x
/// [1, 1, T, (2 Hk + Hv) D]:
///
///   q = scale(rms_norm(view %x [q heads]), 1/sqrt(D))  (and k alike)
///   v = view %x [v heads]
///   g = mul(softplus(add(%alpha, %dt_bias)), %a)
///   b = sigmoid(%beta)
///   %r = gated_delta_net(q, k, v, g, b, state of a one-slot cache)
///   cpy(view %r [the state], view %cache [all of it])
///
/// as hip.gated_delta_net_ggml_packed: the norms, gate and beta in the
/// kernel, the state read from and written back to the cache.
struct GatedDeltaNetPacked final : OpRewritePattern<ggml::GatedDeltaNetOp> {
  GatedDeltaNetPacked(MLIRContext *context)
      : OpRewritePattern(context, /*benefit=*/4) {}

  LogicalResult matchAndRewrite(ggml::GatedDeltaNetOp op,
                                PatternRewriter &rewriter) const override {
    auto valueType = cast<RankedTensorType>(op.getValue().getType());
    auto queryType = cast<RankedTensorType>(op.getQuery().getType());
    const int64_t heads = valueType.getDimSize(2);
    const int64_t width = valueType.getDimSize(3);
    const int64_t queryHeads = queryType.getDimSize(2);
    if (valueType.getDimSize(0) != 1 || ShapedType::isDynamic(heads) ||
        ShapedType::isDynamic(width) || ShapedType::isDynamic(queryHeads) ||
        heads % queryHeads != 0 || (width != 64 && width != 128) ||
        op.getStateSnapshotCount() != 1)
      return failure();
    const int64_t stateElements = heads * width * width;
    Attribute tokens = getGgmlDimensionExpression(op.getValue(), 1, 4);
    if (!tokens)
      return failure();

    // q, k, v: rows of the one packed tensor.
    std::optional<std::pair<Value, float>> query =
        l2Normalized(op.getQuery(), width);
    // (The normalized keys may be read elsewhere too: the rule writes them
    // out.)
    std::optional<std::pair<Value, float>> key =
        l2Normalized(op.getKey(), width, /*readElsewhere=*/true);
    if (!query || !key || query->second != key->second)
      return failure();
    Value packed = viewOfRowsAt(query->first, 0, queryHeads, width);
    auto packedType =
        packed ? dyn_cast<RankedTensorType>(packed.getType()) : nullptr;
    if (!packed || !packedType || packedType.getRank() != 4 ||
        packedType.getDimSize(0) != 1 || packedType.getDimSize(1) != 1 ||
        packedType.getDimSize(3) != (2 * queryHeads + heads) * width ||
        deriveConvertedContiguity(packed) != ggml::Contiguity::Dense ||
        viewOfRowsAt(key->first, queryHeads * width * 4, queryHeads, width) !=
            packed ||
        viewOfRowsAt(op.getValue(), 2 * queryHeads * width * 4, heads, width) !=
            packed)
      return failure();

    // The gate's and beta's raw values.
    Value decay = op.getDecay();
    while (auto reshape = decay.getDefiningOp<ggml::ReshapeOp>())
      decay = reshape.getInput();
    auto gateMul = decay.getDefiningOp<ggml::MulOp>();
    auto softplus = gateMul ? gateMul.getLhs().getDefiningOp<ggml::UnaryOp>()
                            : ggml::UnaryOp{};
    auto biased = softplus ? softplus.getInput().getDefiningOp<ggml::AddOp>()
                           : ggml::AddOp{};
    if (!gateMul || !softplus ||
        softplus.getUnaryKind() != ggml::UnaryKind::Softplus || !biased)
      return failure();
    Value alpha = throughReshapes(biased.getLhs());
    Value dtBias = biased.getRhs();
    Value coefficient = gateMul.getRhs();
    Value beta = op.getBeta();
    while (auto reshape = beta.getDefiningOp<ggml::ReshapeOp>())
      beta = reshape.getInput();
    auto sigmoid = beta.getDefiningOp<ggml::UnaryOp>();
    if (!sigmoid || sigmoid.getUnaryKind() != ggml::UnaryKind::Sigmoid)
      return failure();
    beta = throughReshapes(sigmoid.getInput());
    // A row of heads a token, [1, 1, T, H] or [1, T, H, 1]; a view of a
    // product's columns too (Qwen4's one projection for both): read as its
    // values, the product split into the columns' parts later.
    const auto headsInnermost = [&](Value value) {
      auto type = dyn_cast<RankedTensorType>(value.getType());
      return type && type.getRank() == 4 && type.getDimSize(0) == 1 &&
             type.getDimSize(1) == 1 && type.getDimSize(3) == heads;
    };
    const auto rowsOfHeads = [&](Value value) {
      auto type = dyn_cast<RankedTensorType>(value.getType());
      return type && type.getElementType().isF32() &&
             (headsInnermost(value) ||
              (type.getRank() == 4 && type.getDimSize(0) == 1 &&
               type.getDimSize(2) == heads && type.getDimSize(3) == 1));
    };
    const auto vectorOfHeads = [&](Value value) {
      auto type = dyn_cast<RankedTensorType>(value.getType());
      return type && type.hasStaticShape() && type.getNumElements() == heads &&
             type.getElementType().isF32();
    };
    if (!rowsOfHeads(alpha) || !rowsOfHeads(beta) || !vectorOfHeads(dtBias) ||
        !vectorOfHeads(coefficient))
      return failure();

    // The state, of a one-slot cache, written back over all of it.
    Value cache = singleSlotCacheRead(op.getState(), stateElements);
    if (!cache)
      return failure();
    ggml::ViewOp states;
    SmallVector<ggml::ViewOp> attentionViews;
    for (Operation *user : op->getUsers()) {
      auto view = dyn_cast<ggml::ViewOp>(user);
      Attribute offset =
          view ? getConvertedGgmlOffset(view.getResult()) : nullptr;
      if (!view || !offset)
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
      if (states || !isScaledShapeExpr(offset, tokens, heads * width * 4))
        return failure();
      states = view;
    }
    auto statesType =
        states ? dyn_cast<RankedTensorType>(states.getResult().getType())
               : RankedTensorType{};
    if (!statesType || !statesType.hasStaticShape() ||
        statesType.getNumElements() != stateElements ||
        deriveConvertedContiguity(states.getResult()) !=
            ggml::Contiguity::Dense ||
        !states->hasOneUse())
      return failure();
    auto copy = dyn_cast<ggml::CpyOp>(*states->getUsers().begin());
    if (!copy || copy.getSource() != states.getResult() ||
        copy.getImplicitDestination() || !copy.getDestination() ||
        !isWholeOf(copy.getDestination(), cache) ||
        copy.getResult().getType() != copy.getDestination().getType())
      return failure();

    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    const Location loc = op.getLoc();
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    SmallVector<Value> dynamicSizes;
    if (resultType.isDynamicDim(2))
      dynamicSizes.push_back(arith::AddIOp::create(
          rewriter, loc, tensor::DimOp::create(rewriter, loc, packed, 2),
          arith::ConstantIndexOp::create(rewriter, loc, width)));
    Value init =
        tensor::EmptyOp::create(rewriter, loc, resultType.getShape(),
                                resultType.getElementType(), dynamicSizes);
    auto cacheType = cast<RankedTensorType>(cache.getType());
    Value cacheInit = bufferization::AllocTensorOp::create(
        rewriter, loc, cacheType, ValueRange{});
    const auto flat = [&](Value value) {
      return reshapeTensor(
          rewriter, loc, value,
          RankedTensorType::get({heads}, rewriter.getF32Type()),
          {rewriter.getIndexAttr(heads)});
    };
    // [1, T, H, 1] as the [1, 1, T, H] the op reads.
    const auto rows = [&](Value value) {
      if (headsInnermost(value))
        return value;
      return reshapeTensor(
          rewriter, loc, value,
          RankedTensorType::get({1, 1, ShapedType::kDynamic, heads},
                                rewriter.getF32Type()),
          {rewriter.getIndexAttr(1), rewriter.getIndexAttr(1),
           tensor::getMixedSize(rewriter, loc, value, 1),
           rewriter.getIndexAttr(heads)});
    };
    // The rule's normalized keys, values, gates and betas, where something
    // else reads them too (a speculative step keeping its inputs pending):
    // the rule writes them out as it computes them.
    const SmallVector<Value> stepInputs = {op.getKey(), op.getValue(),
                                           op.getDecay(), op.getBeta()};
    const bool keepsInputs = llvm::any_of(stepInputs, [&](Value input) {
      return llvm::any_of(input.getUsers(),
                          [&](Operation *user) { return user != op; });
    });
    // A whole view of an input (the same layout) reads the rule's dense
    // output in its place; anything else reads the output for the input
    // itself, which must then be dense.
    const auto wholeView = [](Operation *user, Value input) {
      auto view = dyn_cast<ggml::ViewOp>(user);
      return view && view.getResult().getType() == input.getType();
    };
    SmallVector<SmallVector<NamedAttribute>> stepProvenance;
    if (keepsInputs) {
      for (Value input : stepInputs) {
        std::optional<SmallVector<NamedAttribute>> provenance =
            denseProvenance(input, 4);
        const bool dense =
            deriveConvertedContiguity(input) == ggml::Contiguity::Dense;
        if (!provenance || llvm::any_of(input.getUsers(), [&](Operation *user) {
              return user != op && !dense && !wholeView(user, input);
            }))
          return failure();
        stepProvenance.push_back(std::move(*provenance));
      }
    }
    SmallVector<Type> resultTypes = {resultType, cacheType};
    SmallVector<Value> inits = {init, cacheInit};
    Value stepTokens = tensor::DimOp::create(rewriter, loc, packed, 2);
    if (keepsInputs) {
      // Each input's [heads, width] a token.
      const std::pair<int64_t, int64_t> rowsOf[] = {
          {queryHeads, width}, {heads, width}, {heads, 1}, {heads, 1}};
      for (auto [input, inner] : llvm::zip_equal(stepInputs, rowsOf)) {
        auto type = RankedTensorType::get(
            {1, ShapedType::kDynamic, inner.first, inner.second},
            rewriter.getF32Type());
        resultTypes.push_back(type);
        inits.push_back(tensor::EmptyOp::create(rewriter, loc, type.getShape(),
                                                type.getElementType(),
                                                ValueRange{stepTokens}));
      }
    }
    auto lowered = hip::GatedDeltaNetGgmlPackedOp::create(
        rewriter, loc, resultTypes, *context, packed, rows(alpha), rows(beta),
        flat(dtBias), flat(coefficient), cache, op.getReplay(), inits,
        rewriter.getI64IntegerAttr(queryHeads),
        rewriter.getI64IntegerAttr(heads), rewriter.getI64IntegerAttr(width),
        rewriter.getF32FloatAttr(query->second * static_cast<float>(width)),
        keepReplayed(op, rewriter));
    if (keepsInputs) {
      for (auto [index, input] : llvm::enumerate(stepInputs)) {
        auto inputType = cast<RankedTensorType>(input.getType());
        SmallVector<OpFoldResult> sizes;
        for (int64_t dimension : llvm::seq<int64_t>(inputType.getRank()))
          sizes.push_back(
              inputType.isDynamicDim(dimension)
                  ? OpFoldResult(stepTokens)
                  : rewriter.getIndexAttr(inputType.getDimSize(dimension)));
        Value written =
            reshapeTensor(rewriter, loc, lowered.getResultTensors()[2 + index],
                          inputType, sizes);
        for (NamedAttribute attribute : stepProvenance[index])
          written.getDefiningOp()->setAttr(attribute.getName(),
                                           attribute.getValue());
        for (Operation *user : llvm::make_early_inc_range(input.getUsers())) {
          if (user == op.getOperation())
            continue;
          if (wholeView(user, input)) {
            rewriter.replaceOp(user, written);
            continue;
          }
          rewriter.modifyOpInPlace(user, [&] {
            for (OpOperand &operand : user->getOpOperands())
              if (operand.get() == input)
                operand.set(written);
          });
        }
      }
    }
    copyGgmlResultProvenanceAttrs(op, lowered);
    lowered->setAttr("ggml.contiguous", rewriter.getBoolAttr(true));
    for (StringRef name :
         {"ggml.storage_byte_length", "ggml.value_id", "ggml.source_name",
          "ggml.ne", "ggml.nb", "ggml.storage_offset", "ggml.contiguous"})
      if (Attribute attribute = ggml::getProvenanceAttr(copy.getResult(), name))
        lowered->setAttr((name + "#1").str(), attribute);
    Value written = lowered.getResultTensors()[1];
    if (written.getType() != copy.getResult().getType()) {
      auto copyType = cast<RankedTensorType>(copy.getResult().getType());
      SmallVector<OpFoldResult> sizes;
      for (int64_t extent : copyType.getShape())
        sizes.push_back(rewriter.getIndexAttr(extent));
      written = reshapeTensor(rewriter, loc, written, copyType, sizes);
    }
    Operation *destination = copy.getDestination().getDefiningOp();
    rewriter.replaceOp(copy, written);
    if (destination && destination->use_empty())
      rewriter.eraseOp(destination);
    rewriter.eraseOp(states);
    SmallVector<Operation *> inputs{
        op.getQuery().getDefiningOp(), op.getKey().getDefiningOp(),
        op.getValue().getDefiningOp(), op.getDecay().getDefiningOp(),
        op.getBeta().getDefiningOp(),  op.getState().getDefiningOp()};
    rewriter.replaceOp(op, lowered.getResultTensors()[0]);
    // What made the rule's inputs, read no more.
    for (Operation *input : inputs) {
      SmallVector<Operation *> worklist{input};
      while (!worklist.empty()) {
        Operation *candidate = worklist.pop_back_val();
        if (!candidate || !candidate->use_empty() ||
            !isa<ggml::ReshapeOp, ggml::ViewOp, ggml::GetRowsOp, ggml::ScaleOp,
                 ggml::RmsNormOp, ggml::UnaryOp, ggml::MulOp, ggml::AddOp>(
                candidate))
          continue;
        SmallVector<Value> operands(candidate->getOperands());
        rewriter.eraseOp(candidate);
        for (Value operand : operands)
          worklist.push_back(operand.getDefiningOp());
      }
    }
    return success();
  }
};

} // namespace

void populateGgmlRecurrentConversionPatterns(RewritePatternSet &patterns) {
  patterns.add<SsmConvToHip, GatedDeltaNetToHip, GatedDeltaNetIntoCache,
               GatedDeltaNetStateInPlace, SsmScanToHip>(patterns.getContext());
}

void populateGgmlRecurrentFusionPatterns(RewritePatternSet &patterns) {
  patterns.add<SingleRowCacheSelfMove, SingleRowGetRowsView,
               SsmConvStateInPlace, SsmConvWindowInPlace, GatedDeltaNetPacked>(
      patterns.getContext());
}

} // namespace mlir::hip
