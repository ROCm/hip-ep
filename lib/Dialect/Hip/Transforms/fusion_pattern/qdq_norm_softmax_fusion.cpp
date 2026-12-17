/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- qdq_norm_softmax_fusion.cpp - fold Q/DQ into softmax and norms -----===//
//
//   Before:
//     %f = hip.dequantize_linear(%ctx) ins(%x, %s : tensor<AxCxi8>, ...)
//              zero_point(%zp) outs(%e0 : tensor<AxCxf32>)
//     %p = hip.miopen.softmax(%ctx) ins(%f) outs(%e1) : tensor<AxCxf32>
//     %q = hip.quantize_linear(%ctx) ins(%p, %so : ...) zero_point(%zpo)
//              outs(%e2 : tensor<AxCxi8>)
//   After:
//     %q = hip.qsoftmax(%ctx) ins(%x : tensor<AxCxi8>)
//              outs(%e3 : tensor<AxCxi8>) {input_scale, input_zp,
//                                          output_scale, output_zp}
//
//   hip.layer_norm (output only, last axis) folds the same way into
//   hip.qlayer_norm, with the dequantize on its input.
//
//   Before:
//     %f = hip.dequantize_linear(...) : tensor<RxHxf32>
//     %n:2 = hip.skip_layer_norm(%ctx) ins(%r, %f, %gamma ...)
//              outs(%e0, %e1) {epsilon, round_sum}
//     %q = hip.quantize_linear(%ctx) ins(%n#0, ...) outs(%e2 : tensor<RxHxi8>)
//   After:
//     %n:2 = hip.qskip_layer_norm(%ctx) ins(%r, %x, %gamma ...)
//              outs(%e3 : tensor<RxHxi8>, %e1) {..., skip_scale, skip_zp,
//                                               output_scale, output_zp}
//     with %q replaced by %n#0.
//
// The fused kernels compute exactly what the separate ones do (see
// softmax_kernel.hip and layer_norm_kernel.hip). Only static shapes the
// kernels support are fused, with per-tensor 8-bit parameters that are
// constants. A quantize behind the norm is folded only when it is the only
// reader of the normalized output; otherwise the norm keeps an fp32 output
// and only its dequantize is folded.
//
//===----------------------------------------------------------------------===//

#include "qdq_norm_softmax_fusion.hpp"

#include "fusion_utils.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include <optional>

namespace hip {
namespace fusion_transform {
namespace {

// Widest row hip_qsoftmax_row_2d and hip_qskip_layer_norm support.
constexpr int64_t kMaxSoftmaxCols = 32768;
constexpr int64_t kMaxNormCols = 16384;

std::optional<float> splatScale(mlir::Value value) {
  auto constant = value ? value.getDefiningOp<mlir::hip::ConstantOp>()
                        : mlir::hip::ConstantOp();
  if (!constant)
    return std::nullopt;
  auto payload =
      mlir::dyn_cast_or_null<mlir::DenseElementsAttr>(constant.getValueAttr());
  if (!payload || !payload.isSplat() || !payload.getElementType().isF32())
    return std::nullopt;
  return payload.getSplatValue<llvm::APFloat>().convertToFloat();
}

/// The zero point of a Q/DQ as the integer the stored bytes represent, or
/// nullopt when it is not a splat constant. An absent operand is zero.
std::optional<int64_t> zeroPoint(mlir::Value zp, bool isUnsigned) {
  if (!zp)
    return 0;
  auto constant = zp.getDefiningOp<mlir::hip::ConstantOp>();
  if (!constant)
    return std::nullopt;
  auto payload =
      mlir::dyn_cast_or_null<mlir::DenseElementsAttr>(constant.getValueAttr());
  if (!payload || !payload.isSplat() ||
      !mlir::isa<mlir::IntegerType>(payload.getElementType()))
    return std::nullopt;
  llvm::APInt raw = payload.getSplatValue<llvm::APInt>();
  return isUnsigned ? static_cast<int64_t>(raw.getZExtValue())
                    : raw.getSExtValue();
}

bool isByteTensor(mlir::Type type) {
  auto shaped = mlir::dyn_cast<mlir::RankedTensorType>(type);
  return shaped && shaped.hasStaticShape() &&
         shaped.getElementType().isInteger(8);
}

bool isF32Tensor(mlir::Type type) {
  auto shaped = mlir::dyn_cast<mlir::RankedTensorType>(type);
  return shaped && shaped.hasStaticShape() && shaped.getElementType().isF32();
}

/// Per-tensor parameters of a quantize or dequantize, the way the fused ops
/// carry them.
struct QParams {
  float scale;
  int64_t zp;
};

std::optional<QParams> dequantParams(mlir::hip::DequantizeLinearOp dq) {
  if (dq.getPackedInt4() || !isByteTensor(dq.getInput().getType()) ||
      !isF32Tensor(dq.getOutput().getType()))
    return std::nullopt;
  bool isUnsigned = mlir::cast<mlir::RankedTensorType>(dq.getInput().getType())
                        .getElementType()
                        .isUnsignedInteger();
  auto scale = splatScale(dq.getScale());
  auto zp = zeroPoint(dq.getZeroPoint(), isUnsigned);
  if (!scale || !zp)
    return std::nullopt;
  return QParams{*scale, *zp};
}

std::optional<QParams> quantParams(mlir::hip::QuantizeLinearOp q) {
  if (q.getPackedInt4() || !isByteTensor(q.getOutput().getType()) ||
      !isF32Tensor(q.getInput().getType()))
    return std::nullopt;
  // precision 0 follows the f32 scale, 1 is f32: both compute in f32.
  if (q.getPrecision() != 0 && q.getPrecision() != 1)
    return std::nullopt;
  bool isUnsigned = mlir::cast<mlir::RankedTensorType>(q.getOutput().getType())
                        .getElementType()
                        .isUnsignedInteger();
  auto scale = splatScale(q.getScale());
  auto zp = zeroPoint(q.getZeroPoint(), isUnsigned);
  if (!scale || !zp || *scale == 0.0f)
    return std::nullopt;
  return QParams{*scale, *zp};
}

/// The quantize that is the only reader of `value`, or null.
mlir::hip::QuantizeLinearOp onlyQuantizeReader(mlir::Value value) {
  mlir::Operation *reader = nullptr;
  for (mlir::OpOperand &use : value.getUses()) {
    if (mlir::isa<mlir::tensor::DimOp>(use.getOwner()))
      continue;
    if (reader)
      return {};
    reader = use.getOwner();
  }
  auto q = mlir::dyn_cast_or_null<mlir::hip::QuantizeLinearOp>(reader);
  return q && q.getInput() == value ? q : mlir::hip::QuantizeLinearOp();
}

mlir::Value emptyLike(mlir::PatternRewriter &rewriter, mlir::Location loc,
                      mlir::Type type) {
  auto tensor = mlir::cast<mlir::RankedTensorType>(type);
  return mlir::tensor::EmptyOp::create(rewriter, loc, tensor.getShape(),
                                       tensor.getElementType())
      .getResult();
}

struct QSoftmaxFusion
    : public mlir::OpRewritePattern<mlir::hip::MiopenSoftmaxOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::MiopenSoftmaxOp softmax,
                  mlir::PatternRewriter &rewriter) const override {
    auto dq = softmax.getInput().getDefiningOp<mlir::hip::DequantizeLinearOp>();
    if (!dq || dq.getCtx() != softmax.getCtx() ||
        !hasSingleValueUse(dq->getResult(0), softmax))
      return rewriter.notifyMatchFailure(softmax, "no single-use dequantize");
    auto q = onlyQuantizeReader(softmax->getResult(0));
    if (!q || q.getCtx() != softmax.getCtx())
      return rewriter.notifyMatchFailure(softmax, "no single quantize reader");
    if (!isF32Tensor(softmax->getResult(0).getType()))
      return rewriter.notifyMatchFailure(softmax, "only f32 softmax");
    auto inParams = dequantParams(dq);
    auto outParams = quantParams(q);
    if (!inParams || !outParams)
      return rewriter.notifyMatchFailure(softmax,
                                         "unsupported quantization parameters");
    auto resultType =
        mlir::cast<mlir::RankedTensorType>(q.getOutput().getType());
    if (resultType.getRank() < 1 ||
        resultType.getShape().back() > kMaxSoftmaxCols ||
        resultType.getShape() !=
            mlir::cast<mlir::RankedTensorType>(dq.getInput().getType())
                .getShape())
      return rewriter.notifyMatchFailure(softmax, "unsupported shape");

    retargetShapeQueries(rewriter, dq->getResult(0), dq.getInput());
    retargetShapeQueries(rewriter, softmax->getResult(0), q->getResult(0));
    auto fused = mlir::hip::QSoftmaxOp::create(
        rewriter, softmax.getLoc(), resultType, softmax.getCtx(), dq.getInput(),
        emptyLike(rewriter, softmax.getLoc(), resultType),
        rewriter.getF32FloatAttr(inParams->scale),
        rewriter.getI64IntegerAttr(inParams->zp),
        rewriter.getF32FloatAttr(outParams->scale),
        rewriter.getI64IntegerAttr(outParams->zp));
    rewriter.replaceOp(q, fused->getResult(0));
    rewriter.eraseOp(softmax);
    rewriter.eraseOp(dq);
    return mlir::success();
  }
};

struct QSkipLayerNormFusion
    : public mlir::OpRewritePattern<mlir::hip::SkipLayerNormOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::SkipLayerNormOp sln,
                  mlir::PatternRewriter &rewriter) const override {
    auto dq = sln.getSkip().getDefiningOp<mlir::hip::DequantizeLinearOp>();
    if (!dq || dq.getCtx() != sln.getCtx() ||
        !hasSingleValueUse(dq->getResult(0), sln))
      return rewriter.notifyMatchFailure(sln,
                                         "skip is not a single-use dequantize");
    if (sln.getInput() == sln.getSkip())
      return rewriter.notifyMatchFailure(sln, "input and skip are one tensor");
    auto inParams = dequantParams(dq);
    if (!inParams)
      return rewriter.notifyMatchFailure(sln, "unsupported dequantize");
    if (!isF32Tensor(sln.getInput().getType()) ||
        !isF32Tensor(sln.getOutputs()[0].getType()))
      return rewriter.notifyMatchFailure(sln, "only f32");
    auto inType = mlir::cast<mlir::RankedTensorType>(sln.getInput().getType());
    int64_t hidden = inType.getRank() ? inType.getShape().back() : 0;
    if (hidden <= 0 || hidden % 4 != 0 || hidden > kMaxNormCols)
      return rewriter.notifyMatchFailure(sln, "unsupported row length");
    if (mlir::cast<mlir::RankedTensorType>(dq.getInput().getType())
            .getShape() != inType.getShape())
      return rewriter.notifyMatchFailure(sln,
                                         "skip must match the input shape");

    auto q = onlyQuantizeReader(sln->getResult(0));
    std::optional<QParams> outParams;
    if (q)
      outParams = quantParams(q);
    if (q && (!outParams || q.getCtx() != sln.getCtx() ||
              mlir::cast<mlir::RankedTensorType>(q.getOutput().getType())
                      .getShape() != inType.getShape()))
      q = {};

    mlir::Location loc = sln.getLoc();
    llvm::SmallVector<mlir::Value> operands = {sln.getCtx(), sln.getInput(),
                                               dq.getInput(), sln.getGamma()};
    if (sln.getBeta())
      operands.push_back(sln.getBeta());
    if (sln.getBias())
      operands.push_back(sln.getBias());
    llvm::SmallVector<mlir::Type> resultTypes;
    if (q) {
      mlir::Type qType = q.getOutput().getType();
      operands.push_back(emptyLike(rewriter, loc, qType));
      resultTypes.push_back(qType);
    } else {
      operands.push_back(sln.getOutputs()[0]);
      resultTypes.push_back(sln->getResult(0).getType());
    }
    if (sln.getOutputs().size() > 1) {
      operands.push_back(sln.getOutputs()[1]);
      resultTypes.push_back(sln->getResult(1).getType());
    }

    mlir::OperationState state(loc, "hip.qskip_layer_norm");
    state.addOperands(operands);
    state.addTypes(resultTypes);
    state.addAttribute("epsilon", sln.getEpsilonAttr());
    if (sln.getRoundSum())
      state.addAttribute("round_sum", rewriter.getUnitAttr());
    state.addAttribute("skip_scale", rewriter.getF32FloatAttr(inParams->scale));
    state.addAttribute("skip_zp", rewriter.getI64IntegerAttr(inParams->zp));
    if (q) {
      state.addAttribute("output_scale",
                         rewriter.getF32FloatAttr(outParams->scale));
      state.addAttribute("output_zp",
                         rewriter.getI64IntegerAttr(outParams->zp));
    }
    state.addAttribute(
        "operand_segment_sizes",
        rewriter.getDenseI32ArrayAttr(
            {1, 1, 1, 1, sln.getBeta() ? 1 : 0, sln.getBias() ? 1 : 0,
             static_cast<int32_t>(sln.getOutputs().size())}));
    mlir::Operation *fused = rewriter.create(state);

    retargetShapeQueries(rewriter, dq->getResult(0), dq.getInput());
    if (q) {
      retargetShapeQueries(rewriter, sln->getResult(0), fused->getResult(0));
      rewriter.replaceOp(q, fused->getResult(0));
      if (sln.getOutputs().size() > 1)
        rewriter.replaceAllUsesWith(sln->getResult(1), fused->getResult(1));
      rewriter.eraseOp(sln);
    } else {
      rewriter.replaceOp(sln, fused->getResults());
    }
    rewriter.eraseOp(dq);
    return mlir::success();
  }
};

struct QLayerNormFusion
    : public mlir::OpRewritePattern<mlir::hip::LayerNormOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::LayerNormOp ln,
                  mlir::PatternRewriter &rewriter) const override {
    auto dq = ln.getInput().getDefiningOp<mlir::hip::DequantizeLinearOp>();
    if (!dq || dq.getCtx() != ln.getCtx() ||
        !hasSingleValueUse(dq->getResult(0), ln))
      return rewriter.notifyMatchFailure(
          ln, "input is not a single-use dequantize");
    auto inParams = dequantParams(dq);
    if (!inParams)
      return rewriter.notifyMatchFailure(ln, "unsupported dequantize");
    // Output only, normalizing the last axis in f32.
    auto type = mlir::cast<mlir::RankedTensorType>(ln.getInput().getType());
    if (ln.getOutputs().size() != 1 ||
        !isF32Tensor(ln->getResult(0).getType()) || !type.getRank() ||
        ln.getStashType() != 1)
      return rewriter.notifyMatchFailure(ln,
                                         "not an f32 output-only layer norm");
    int64_t axis = ln.getAxis();
    if (axis != -1 && axis != type.getRank() - 1)
      return rewriter.notifyMatchFailure(ln, "not over the last axis");
    int64_t hidden = type.getShape().back();
    if (hidden <= 0 || hidden % 4 != 0 || hidden > kMaxNormCols)
      return rewriter.notifyMatchFailure(ln, "unsupported row length");
    for (mlir::Value v : {ln.getScale(), ln.getBias()}) {
      if (!v)
        continue;
      auto vt = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
      if (!vt || !vt.hasStaticShape() || vt.getNumElements() != hidden ||
          !vt.getElementType().isF32())
        return rewriter.notifyMatchFailure(
            ln, "scale and bias must be f32 vectors");
    }
    if (mlir::cast<mlir::RankedTensorType>(dq.getInput().getType())
            .getShape() != type.getShape())
      return rewriter.notifyMatchFailure(ln, "shape mismatch");

    auto q = onlyQuantizeReader(ln->getResult(0));
    std::optional<QParams> outParams;
    if (q)
      outParams = quantParams(q);
    if (q && (!outParams || q.getCtx() != ln.getCtx() ||
              mlir::cast<mlir::RankedTensorType>(q.getOutput().getType())
                      .getShape() != type.getShape()))
      q = {};

    mlir::Location loc = ln.getLoc();
    mlir::Type resultType =
        q ? q.getOutput().getType() : ln->getResult(0).getType();
    mlir::Value init =
        q ? emptyLike(rewriter, loc, resultType) : ln.getOutputs()[0];
    auto fused = mlir::hip::QLayerNormOp::create(
        rewriter, loc, resultType, ln.getCtx(), dq.getInput(), ln.getScale(),
        ln.getBias(), init, ln.getEpsilonAttr(),
        rewriter.getF32FloatAttr(inParams->scale),
        rewriter.getI64IntegerAttr(inParams->zp),
        q ? rewriter.getF32FloatAttr(outParams->scale) : mlir::FloatAttr(),
        q ? rewriter.getI64IntegerAttr(outParams->zp) : mlir::IntegerAttr());

    retargetShapeQueries(rewriter, dq->getResult(0), dq.getInput());
    if (q) {
      retargetShapeQueries(rewriter, ln->getResult(0), fused->getResult(0));
      rewriter.replaceOp(q, fused->getResult(0));
      rewriter.eraseOp(ln);
    } else {
      rewriter.replaceOp(ln, fused->getResults());
    }
    rewriter.eraseOp(dq);
    return mlir::success();
  }
};

} // namespace

void populateQdqNormSoftmaxFusionPatterns(mlir::RewritePatternSet &patterns,
                                          mlir::PatternBenefit benefit) {
  patterns.add<QSoftmaxFusion, QSkipLayerNormFusion, QLayerNormFusion>(
      patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip
