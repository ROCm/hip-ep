/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Rewrites ops that have no lowering inside a rocMLIR kernel into pointwise
// ops that the rocMLIR elementwise fusion groups and the anchor fusion takes
// into a kernel's prologue or epilogue. The pass runs on the rocMLIR path
// only, before hip-fuse-rocmlir-elementwise; on the HIP path each op keeps its
// own kernel.

#include "KernelOutline.h"
#include "QLinearPlan.h"
#include "RocMlirFusionPredicates.h"

#include "hip/Dialect/IR/HipConstantData.h"
#include "hip/Dialect/IR/HipDialect.h"
#include "hip/Dialect/Transforms/Passes.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

#include <cmath>
#include <optional>
#include <type_traits>

namespace mlir::hip {
#define GEN_PASS_DEF_ROCMLIRPREPAREELEMENTWISEPASS
#include "hip/Dialect/Transforms/Passes.h.inc"

namespace {

// The longest reduced axis unrolled into adds: each step reads one more slice.
constexpr int64_t kMaxUnrolledReduce = 4;
// How many pointwise readers a rewritten reduce may look through for an
// anchor.
constexpr int kMaxReaderChain = 8;

bool isRewritableFloat(Type type) {
  return type.isF16() || type.isBF16() || type.isF32();
}

std::optional<SmallVector<double>> readVector(Value value, int64_t channels) {
  auto constant = value.getDefiningOp<ConstantOp>();
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!constant || !type || !type.hasStaticShape() || type.getRank() != 1 ||
      type.getDimSize(0) != channels ||
      !isRewritableFloat(type.getElementType()))
    return std::nullopt;
  FailureOr<DenseElementsAttr> data = readConstantData(constant, type);
  if (failed(data))
    return std::nullopt;
  SmallVector<double> values;
  values.reserve(channels);
  for (const APFloat &v : data->getValues<APFloat>())
    values.push_back(v.convertToDouble());
  return values;
}

DenseElementsAttr buildFloatAttr(RankedTensorType type,
                                 ArrayRef<double> values) {
  const llvm::fltSemantics &semantics =
      cast<FloatType>(type.getElementType()).getFloatSemantics();
  SmallVector<APFloat> rounded;
  rounded.reserve(values.size());
  for (double v : values) {
    APFloat f(v);
    bool losesInfo = false;
    f.convert(semantics, APFloat::rmNearestTiesToEven, &losesInfo);
    rounded.push_back(f);
  }
  return DenseElementsAttr::get(type, rounded);
}

// Inference BatchNorm with constant parameters is the per-channel affine map
// y = s * x + t, s = scale / sqrt(var + eps), t = B - mean * s:
//
//   %y = hip.batch_norm(%ctx) ins(%x, %scale, %B, %mean, %var) {epsilon}
//
// becomes
//
//   %s = hip.constant {value = dense<s>} : tensor<1xCx1x1xf32>
//   %t = hip.constant {value = dense<t>} : tensor<1xCx1x1xf32>
//   %m = hip.mul(%ctx) ins(%x, %s)
//   %y = hip.add(%ctx) ins(%m, %t)
//
// hip-fold-batch-norm already moved every batch norm it could into a
// preceding convolution; the rest have no rocMLIR lowering.
struct BatchNormAsAffine : OpRewritePattern<BatchNormOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(BatchNormOp op,
                                PatternRewriter &rewriter) const override {
    if (op->getNumResults() != 1)
      return rewriter.notifyMatchFailure(op, "expected tensor mode");
    auto type = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!type || !type.hasStaticShape() || type.getRank() < 2 ||
        op.getInput().getType() != type ||
        !isRewritableFloat(type.getElementType()))
      return rewriter.notifyMatchFailure(op, "expected static float NC...");
    int64_t channels = type.getDimSize(1);
    std::optional<SmallVector<double>> gamma =
        readVector(op.getScale(), channels);
    std::optional<SmallVector<double>> beta =
        readVector(op.getBias(), channels);
    std::optional<SmallVector<double>> mean =
        readVector(op.getMean(), channels);
    std::optional<SmallVector<double>> var =
        readVector(op.getVariance(), channels);
    if (!gamma || !beta || !mean || !var)
      return rewriter.notifyMatchFailure(op, "parameters not constant");

    double epsilon = op.getEpsilon().convertToDouble();
    SmallVector<double> scale(channels), shift(channels);
    for (int64_t c : llvm::seq<int64_t>(channels)) {
      scale[c] = (*gamma)[c] / std::sqrt((*var)[c] + epsilon);
      shift[c] = (*beta)[c] - (*mean)[c] * scale[c];
    }
    SmallVector<int64_t> paramShape(type.getRank(), 1);
    paramShape[1] = channels;
    auto paramType = RankedTensorType::get(paramShape, type.getElementType());

    Location loc = op.getLoc();
    Value s = emitConstant(rewriter, loc, buildFloatAttr(paramType, scale));
    Value t = emitConstant(rewriter, loc, buildFloatAttr(paramType, shift));
    Value scaled =
        MulOp::create(rewriter, loc, TypeRange{type}, op.getCtx(),
                      op.getInput(), s, emitTensorEmpty(rewriter, loc, type))
            .getResult(0);
    Value init = op.getOutput();
    rewriter.replaceOp(op, AddOp::create(rewriter, loc, TypeRange{type},
                                         op.getCtx(), scaled, t,
                                         emitTensorEmpty(rewriter, loc, type))
                               .getResult(0));
    if (auto empty = init.getDefiningOp<tensor::EmptyOp>();
        empty && empty->use_empty())
      rewriter.eraseOp(empty);
    return success();
  }
};

// Whether `value` reaches a gemm or convolution through single-use pointwise
// readers and views, so the adds that replace a reduce join that kernel's
// prologue.
bool feedsAnchorThroughPointwise(Value value) {
  for (int step = 0; step < kMaxReaderChain; ++step) {
    if (!value.hasOneUse())
      return false;
    Operation *reader = *value.getUsers().begin();
    if (isAnchorOp(reader))
      return true;
    if (!(isFusablePointwise(reader) || getFusableViewKind(reader)) ||
        reader->getNumResults() != 1)
      return false;
    value = reader->getResult(0);
  }
  return false;
}

// A sum or mean over one short static axis is the sum of its slices:
//
//   %y = hip.reduce_sum(%ctx) ins(%x, %axes : tensor<1x2x8x64x64xf32>, ...)
//        {keepdims = 0, reduced_axes = array<i64: 1>} : tensor<1x8x64x64xf32>
//
// becomes
//
//   %a = tensor.extract_slice %x[0, 0, 0, 0, 0] [1, 1, 8, 64, 64] ...
//   %b = tensor.extract_slice %x[0, 1, 0, 0, 0] [1, 1, 8, 64, 64] ...
//   %y = hip.add(%ctx) ins(%a', %b')   // %a', %b' collapse the unit axis
//
// The slices are views a kernel reads in place, so when the result feeds a
// gemm or convolution through pointwise ops the reduce launch goes away. A
// mean multiplies by 1 / n.
template <typename ReduceOp>
struct ShortReduceAsAdds : OpRewritePattern<ReduceOp> {
  using OpRewritePattern<ReduceOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ReduceOp op,
                                PatternRewriter &rewriter) const override {
    if (op->getNumResults() != 1)
      return rewriter.notifyMatchFailure(op, "expected tensor mode");
    Value data = op.getData();
    auto dataType = dyn_cast<RankedTensorType>(data.getType());
    auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    auto axes = op.getReducedAxes();
    if (!dataType || !resultType || !dataType.hasStaticShape() ||
        !resultType.hasStaticShape() ||
        !isRewritableFloat(dataType.getElementType()) ||
        resultType.getElementType() != dataType.getElementType() || !axes ||
        axes->size() != 1)
      return rewriter.notifyMatchFailure(op, "not a static float one-axis "
                                             "reduce");
    int64_t rank = dataType.getRank();
    int64_t axis = (*axes)[0] < 0 ? (*axes)[0] + rank : (*axes)[0];
    if (axis < 0 || axis >= rank)
      return rewriter.notifyMatchFailure(op, "axis out of range");
    int64_t extent = dataType.getDimSize(axis);
    if (extent < 2 || extent > kMaxUnrolledReduce)
      return rewriter.notifyMatchFailure(op, "reduced axis not short");
    bool keepdims = op.getKeepdims() != 0;
    SmallVector<int64_t> sliceShape(dataType.getShape());
    sliceShape[axis] = 1;
    SmallVector<int64_t> expected(sliceShape);
    if (!keepdims)
      expected.erase(expected.begin() + axis);
    if (ArrayRef<int64_t>(expected) != resultType.getShape())
      return rewriter.notifyMatchFailure(op, "unexpected result shape");
    if (!feedsAnchorThroughPointwise(op->getResult(0)))
      return rewriter.notifyMatchFailure(op, "result does not reach an "
                                             "anchor through pointwise ops");

    Location loc = op.getLoc();
    auto sliceType =
        RankedTensorType::get(sliceShape, dataType.getElementType());
    SmallVector<ReassociationIndices> groups;
    if (!keepdims && rank > 1) {
      for (int64_t d = 0; d < rank; ++d)
        if (d != axis)
          groups.push_back({d});
      if (axis == rank - 1)
        groups.back().push_back(axis);
      else
        groups[axis].insert(groups[axis].begin(), axis);
    }
    auto slice = [&](int64_t index) -> Value {
      SmallVector<OpFoldResult> offsets(rank, rewriter.getIndexAttr(0));
      offsets[axis] = rewriter.getIndexAttr(index);
      SmallVector<OpFoldResult> sizes;
      for (int64_t d : sliceShape)
        sizes.push_back(rewriter.getIndexAttr(d));
      SmallVector<OpFoldResult> strides(rank, rewriter.getIndexAttr(1));
      Value result = tensor::ExtractSliceOp::create(
          rewriter, loc, sliceType, data, offsets, sizes, strides);
      if (!keepdims)
        result = tensor::CollapseShapeOp::create(rewriter, loc, resultType,
                                                 result, groups);
      return result;
    };
    Value sum = slice(0);
    for (int64_t index = 1; index < extent; ++index) {
      Value next = slice(index);
      Value init = emitTensorEmpty(rewriter, loc, resultType);
      sum = AddOp::create(rewriter, loc, TypeRange{resultType}, op.getCtx(),
                          sum, next, init)
                .getResult(0);
    }
    if constexpr (std::is_same_v<ReduceOp, ReduceMeanOp>) {
      auto scalarType = RankedTensorType::get({}, dataType.getElementType());
      Value inv = emitConstant(
          rewriter, loc, buildFloatAttr(scalarType, {1.0 / double(extent)}));
      sum = MulOp::create(rewriter, loc, TypeRange{resultType}, op.getCtx(),
                          sum, inv, emitTensorEmpty(rewriter, loc, resultType))
                .getResult(0);
    }
    Value init = op.getOutput();
    rewriter.replaceOp(op, sum);
    if (auto empty = init.getDefiningOp<tensor::EmptyOp>();
        empty && empty->use_empty())
      rewriter.eraseOp(empty);
    return success();
  }
};

struct RocMlirPrepareElementwisePass
    : public impl::RocMlirPrepareElementwisePassBase<
          RocMlirPrepareElementwisePass> {
  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    if (funcOp.getSymName() != "main_graph" || funcOp.isExternal())
      return;
    MLIRContext *context = &getContext();
    // Batch norms first: a reduce whose reader is a batch norm then sees the
    // mul and add it became.
    for (bool reduces : {false, true}) {
      SmallVector<Operation *> ops;
      for (Operation &op : funcOp.getBody().front())
        if (reduces ? isa<ReduceSumOp, ReduceMeanOp>(op) : isa<BatchNormOp>(op))
          ops.push_back(&op);
      RewritePatternSet patterns(context);
      if (reduces)
        patterns.add<ShortReduceAsAdds<ReduceSumOp>,
                     ShortReduceAsAdds<ReduceMeanOp>>(context);
      else
        patterns.add<BatchNormAsAffine>(context);
      GreedyRewriteConfig config;
      config.setStrictness(GreedyRewriteStrictness::ExistingOps);
      config.enableFolding(false);
      (void)applyOpPatternsGreedily(ops, std::move(patterns), config);
    }
  }
};

} // namespace
} // namespace mlir::hip
