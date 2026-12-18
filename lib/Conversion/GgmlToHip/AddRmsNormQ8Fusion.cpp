/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- AddRmsNormQ8Fusion.cpp - Residual/RMS/Q8 fusion -----------*- C++
//-*-===//

#include "GgmlToHipUtils.h"
#include "hip/ggml_q40_runtime_abi.h"
#include "mlir/IR/Dominance.h"
#include "llvm/Support/MathExtras.h"

namespace mlir {
namespace hip {
namespace {

/// Fuse the exact HIP tensor chain
///
///   residual   = hip.add(lhs, rhs)
///   normalized = hip.rms_norm(residual, scale)
///   q8          = hip.quantize_q8_1(normalized)
///
/// while retaining residual as the first result for its remaining users. The
/// normalized value is materialized as a third result only when something
/// besides the Q8 preparation reads it. The fused operation takes the
/// normalization's place, so the residual's other readers must follow that.
struct FuseAddRmsNormQ8 final : OpRewritePattern<QuantizeQ8_1Op> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(QuantizeQ8_1Op quantize,
                                PatternRewriter &rewriter) const override {
    if (quantize.getResultTensors().size() != 1 || !isPlainQuantize(quantize))
      return rewriter.notifyMatchFailure(quantize,
                                         "requires one plain Q8_1 result");
    Value normalized = quantize.getActivation();
    auto rmsNorm = normalized.getDefiningOp<RmsNormOp>();
    if (!rmsNorm || rmsNorm.getResultTensors().size() != 1 ||
        rmsNorm.getResultTensors().front() != normalized) {
      return rewriter.notifyMatchFailure(
          quantize, "requires a hip.rms_norm-produced activation");
    }

    SmallVector<tensor::DimOp> normalizedShapeUses;
    bool normalizedRead = false;
    for (OpOperand &use : normalized.getUses()) {
      if (use.getOwner() == quantize.getOperation())
        continue;
      auto dim = dyn_cast<tensor::DimOp>(use.getOwner());
      if (dim && dim.getSource() == normalized) {
        normalizedShapeUses.push_back(dim);
        continue;
      }
      normalizedRead = true;
    }

    Value residual = rmsNorm.getInput();
    auto add = residual.getDefiningOp<AddOp>();
    if (!add || add.getResultTensors().size() != 1 ||
        add.getResultTensors().front() != residual) {
      return rewriter.notifyMatchFailure(
          quantize, "requires a hip.add-produced RMS input");
    }
    if (quantize.getCtx() != rmsNorm.getCtx() ||
        quantize.getCtx() != add.getCtx()) {
      return rewriter.notifyMatchFailure(quantize,
                                         "requires one shared HIP context");
    }

    auto function = quantize->getParentOfType<func::FuncOp>();
    if (!function)
      return rewriter.notifyMatchFailure(quantize,
                                         "requires a parent function");
    DominanceInfo dominance(function);
    SmallVector<tensor::DimOp> residualShapeUses;
    for (OpOperand &use : residual.getUses()) {
      if (use.getOwner() == rmsNorm.getOperation())
        continue;
      if (auto dim = dyn_cast<tensor::DimOp>(use.getOwner())) {
        if (dim.getSource() == residual) {
          residualShapeUses.push_back(dim);
          continue;
        }
      }
      if (!dominance.properlyDominates(rmsNorm.getOperation(),
                                       use.getOwner())) {
        return rewriter.notifyMatchFailure(
            quantize,
            "cannot move the residual definition past an earlier use");
      }
    }

    auto lhsType = dyn_cast<RankedTensorType>(add.getLhs().getType());
    auto rhsType = dyn_cast<RankedTensorType>(add.getRhs().getType());
    auto residualType = dyn_cast<RankedTensorType>(residual.getType());
    auto normalizedType = dyn_cast<RankedTensorType>(normalized.getType());
    auto scaleType = dyn_cast<RankedTensorType>(rmsNorm.getScale().getType());
    auto q8Type = dyn_cast<RankedTensorType>(
        quantize.getResultTensors().front().getType());
    if (!lhsType || !rhsType || !residualType || !normalizedType ||
        !scaleType || !q8Type || lhsType.getRank() != 4 ||
        !lhsType.getElementType().isF32() || rhsType != lhsType ||
        residualType != lhsType || normalizedType != lhsType ||
        scaleType.getRank() != 1 || !scaleType.getElementType().isF32() ||
        !q8Type.getElementType().isUnsignedInteger(8) ||
        q8Type.getRank() != lhsType.getRank()) {
      return rewriter.notifyMatchFailure(
          quantize, "requires exact non-broadcasting f32 tensor shapes");
    }

    const int64_t k = quantize.getKAttr().getInt();
    // Whole Q8_1 blocks: any K of 32-value steps (2688, 2880 as well).
    if (k <= 0 || k % kquant::kQ8_1BlockElements != 0 ||
        lhsType.getShape().back() != k || scaleType.getDimSize(0) != k) {
      return rewriter.notifyMatchFailure(
          quantize, "requires a static K-compatible scale and residual");
    }
    int64_t q8RowBytes = 0;
    if (llvm::MulOverflow(k / kquant::kQ8_1BlockElements,
                          kquant::kQ8_1BlockBytes, q8RowBytes)) {
      return rewriter.notifyMatchFailure(
          quantize, "Q8_1 row byte cardinality overflows int64");
    }
    if (q8Type.getShape().back() != q8RowBytes) {
      return rewriter.notifyMatchFailure(quantize,
                                         "requires the exact Q8_1 row width");
    }
    for (int64_t dimension = 0; dimension < lhsType.getRank() - 1;
         ++dimension) {
      if (lhsType.getDimSize(dimension) != q8Type.getDimSize(dimension)) {
        return rewriter.notifyMatchFailure(
            quantize, "requires matching residual and Q8_1 prefix shapes");
      }
    }

    const int64_t axis = rmsNorm.getAxis();
    if ((axis != -1 && axis != lhsType.getRank() - 1) ||
        rmsNorm.getStashType() != 1) {
      return rewriter.notifyMatchFailure(
          quantize, "requires trailing-axis f32 RMS semantics");
    }
    const llvm::APFloat &epsilon = rmsNorm.getEpsilonAttr().getValue();
    if (!epsilon.isFinite() || epsilon.convertToDouble() < 0.0) {
      return rewriter.notifyMatchFailure(
          quantize, "requires finite non-negative epsilon");
    }

    if (add.getOutput().getType() != residualType ||
        rmsNorm.getOutput().getType() != normalizedType ||
        quantize.getOutput().getType() != q8Type) {
      return rewriter.notifyMatchFailure(
          quantize, "requires output init types to match their results");
    }

    // At the normalization: its readers, and the quantization's, follow it.
    // The Q8_1 destination is made there too, shaped like the input.
    rewriter.setInsertionPoint(rmsNorm);
    Value q8Init = createGgmlEmptyTensor(rewriter, quantize.getLoc(), q8Type,
                                         add.getLhs());
    if (!q8Init)
      return failure();
    SmallVector<Type> resultTypes{residualType, q8Type};
    SmallVector<Value> outputs{add.getOutput(), q8Init};
    if (normalizedRead) {
      resultTypes.push_back(normalizedType);
      outputs.push_back(rmsNorm.getOutput());
    }
    auto fused = SkipRmsNormQ8_1Op::create(
        rewriter, quantize.getLoc(), resultTypes, quantize.getCtx(),
        add.getLhs(), add.getRhs(), rmsNorm.getScale(),
        /*skip_gamma=*/Value(), outputs, quantize.getKAttr(),
        rmsNorm.getEpsilonAttr(), rewriter.getF32FloatAttr(0.0f));
    for (NamedAttribute attribute : add->getAttrs()) {
      if (attribute.getName().getValue().starts_with("ggml."))
        fused->setAttr(attribute.getName(), attribute.getValue());
    }

    // Dynamic tensor.empty sizes are commonly derived through tensor.dim from
    // the soon-to-be-erased residual and normalized values. Their shapes are
    // proven identical to lhs above, so retarget these shape-only uses to the
    // dominating lhs without moving any data use across the fused operation.
    for (tensor::DimOp dim : residualShapeUses) {
      rewriter.modifyOpInPlace(
          dim, [&] { dim.getSourceMutable().assign(add.getLhs()); });
    }
    for (tensor::DimOp dim : normalizedShapeUses) {
      rewriter.modifyOpInPlace(
          dim, [&] { dim.getSourceMutable().assign(add.getLhs()); });
    }

    rewriter.replaceAllUsesWith(residual, fused.getResultTensors()[0]);
    if (normalizedRead)
      rewriter.replaceAllUsesWith(normalized, fused.getResultTensors()[2]);
    rewriter.replaceOp(quantize, fused.getResultTensors()[1]);
    rewriter.eraseOp(rmsNorm);
    rewriter.eraseOp(add);
    return success();
  }
};

/// A residual add whose addend is a block's output RMS-normalized by a
/// weight over the whole row (a sandwich norm's post-norm): the fused
/// add-norm-quantize normalizes the addend itself.
///
/// Before: hip.skip_rms_norm_q8_1(x, hip.rms_norm(y, w_post), w)
/// After:  hip.skip_rms_norm_q8_1(x, y, w) skip_norm(w_post)
struct FoldSkipNorm final : OpRewritePattern<SkipRmsNormQ8_1Op> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(SkipRmsNormQ8_1Op fused,
                                PatternRewriter &rewriter) const override {
    if (fused.getSkipGamma() || !fused.hasPureTensorSemantics())
      return rewriter.notifyMatchFailure(fused, "already folded");
    // Either addend: the sum is the same both ways round.
    for (bool skipSide : {true, false}) {
      Value addend = skipSide ? fused.getSkip() : fused.getInput();
      Value other = skipSide ? fused.getInput() : fused.getSkip();
      auto norm = addend.getDefiningOp<RmsNormOp>();
      if (!norm || !norm.hasPureTensorSemantics() ||
          norm.getResultTensors().size() != 1 ||
          norm.getInput().getType() != addend.getType() ||
          norm.getScale().getType() != fused.getGamma().getType() ||
          norm.getStashType() != 1)
        continue;
      const int64_t rank = cast<RankedTensorType>(addend.getType()).getRank();
      const int64_t axis = norm.getAxis();
      if (axis != -1 && axis != rank - 1)
        continue;
      bool onlyShapeReaders = true;
      for (Operation *user : addend.getUsers())
        if (user != fused.getOperation() && !isa<tensor::DimOp>(user))
          onlyShapeReaders = false;
      if (!onlyShapeReaders)
        continue;
      auto folded = SkipRmsNormQ8_1Op::create(
          rewriter, fused.getLoc(), fused.getResultTypes(), fused.getCtx(),
          other, norm.getInput(), fused.getGamma(), norm.getScale(),
          fused.getOutputs(), fused.getKAttr(), fused.getEpsilonAttr(),
          norm.getEpsilonAttr());
      folded->setDiscardableAttrs(fused->getDiscardableAttrDictionary());
      // The normalized addend's extents are its input's.
      for (Operation *user : llvm::make_early_inc_range(addend.getUsers()))
        if (auto dim = dyn_cast<tensor::DimOp>(user))
          rewriter.modifyOpInPlace(
              dim, [&] { dim.getSourceMutable().assign(norm.getInput()); });
      rewriter.replaceOp(fused, folded.getResults());
      rewriter.eraseOp(norm);
      return success();
    }
    return rewriter.notifyMatchFailure(fused, "no normalized addend");
  }
};

/// The quantization of rows reshaped (their K values kept together) as the
/// rows' quantization reshaped, so that every quantization of the same rows
/// reads them as they were made.
///
/// Before: %b = hip.quantize_q8_1(tensor.reshape(%x))
/// After:  %b = tensor.reshape(hip.quantize_q8_1(%x))
struct QuantizeBeforeReshape final : OpRewritePattern<QuantizeQ8_1Op> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(QuantizeQ8_1Op quantize,
                                PatternRewriter &rewriter) const override {
    Operation *reshape = quantize.getActivation().getDefiningOp();
    if (quantize.getResultTensors().size() != 1 || !isPlainQuantize(quantize) ||
        !reshape ||
        !isa<tensor::ReshapeOp, tensor::ExpandShapeOp, tensor::CollapseShapeOp>(
            reshape))
      return failure();
    const int64_t k = quantize.getK();
    Value rows = reshape->getOperand(0);
    auto rowsType = dyn_cast<RankedTensorType>(rows.getType());
    auto activationType =
        cast<RankedTensorType>(quantize.getActivation().getType());
    auto resultType =
        cast<RankedTensorType>(quantize.getResultTensors().front().getType());
    if (!rowsType || rowsType.getRank() < 2 ||
        !rowsType.getElementType().isF32() || rowsType.getShape().back() != k)
      return failure();

    SmallVector<int64_t> q8Shape(rowsType.getShape());
    q8Shape.back() = resultType.getShape().back();
    auto q8Type = RankedTensorType::get(q8Shape, resultType.getElementType());
    Value init =
        createGgmlEmptyTensor(rewriter, quantize.getLoc(), q8Type, rows);
    if (!init)
      return failure();
    auto rowsQuantized = QuantizeQ8_1Op::create(
        rewriter, quantize.getLoc(), TypeRange{q8Type}, quantize.getCtx(), rows,
        init, quantize.getKAttr());
    SmallVector<OpFoldResult> dimensions;
    for (int64_t dimension : llvm::seq<int64_t>(resultType.getRank())) {
      if (!resultType.isDynamicDim(dimension)) {
        dimensions.push_back(
            rewriter.getI64IntegerAttr(resultType.getDimSize(dimension)));
        continue;
      }
      if (!activationType.isDynamicDim(dimension))
        return failure();
      dimensions.push_back(tensor::DimOp::create(rewriter, quantize.getLoc(),
                                                 quantize.getActivation(),
                                                 dimension)
                               .getResult());
    }
    rewriter.replaceOp(quantize,
                       reshapeTensor(rewriter, quantize.getLoc(),
                                     rowsQuantized.getResultTensors()[0],
                                     resultType, dimensions));
    return success();
  }
};

/// Two quantizations of the same rows into one: the later reads the
/// earlier's blocks.
struct ShareQuantizedRows final : OpRewritePattern<QuantizeQ8_1Op> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(QuantizeQ8_1Op quantize,
                                PatternRewriter &rewriter) const override {
    if (quantize.getResultTensors().size() != 1 || !isPlainQuantize(quantize))
      return failure();
    auto function = quantize->getParentOfType<func::FuncOp>();
    if (!function)
      return failure();
    DominanceInfo dominance(function);
    for (Operation *user : quantize.getActivation().getUsers()) {
      auto other = dyn_cast<QuantizeQ8_1Op>(user);
      if (!other || other == quantize || !isPlainQuantize(other) ||
          other.getK() != quantize.getK() ||
          other.getCtx() != quantize.getCtx() ||
          other.getResultTensors().size() != 1 ||
          other.getResultTensors()[0].getType() !=
              quantize.getResultTensors()[0].getType() ||
          !dominance.properlyDominates(other.getOperation(),
                                       quantize.getOperation()))
        continue;
      rewriter.replaceOp(quantize, other.getResultTensors()[0]);
      return success();
    }
    return failure();
  }
};

/// A packed projection of F32 rows that are quantized anyway (for another
/// projection, a routed one say): the product reads those Q8_1 blocks rather
/// than quantizing the rows again inside.
struct ReadSharedQuantizedRows final : OpRewritePattern<KQuantMatmulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(KQuantMatmulOp matmul,
                                PatternRewriter &rewriter) const override {
    if (matmul->hasAttr(HIP_GGML_Q40_MATMUL_NBITS_ATTR))
      return failure();
    // hip_kquant_matmul's Q5_K product reads the activation's sums as a
    // prepared Q8_1 activation of one row does not hold them.
    if (matmul.getResultTensors().size() != 1 || matmul.getFormat() == "q5_k")
      return failure();
    Value activation = matmul.getActivation();
    auto activationType = dyn_cast<RankedTensorType>(activation.getType());
    const int64_t k = matmul.getK();
    if (!activationType || activationType.getShape().back() != k)
      return failure();
    auto shared = llvm::find_if(activation.getUsers(), [&](Operation *user) {
      auto quantize = dyn_cast<QuantizeQ8_1Op>(user);
      return quantize && quantize.getActivation() == activation &&
             isPlainQuantize(quantize) && quantize.getK() == k &&
             quantize.getCtx() == matmul.getCtx() &&
             quantize.getResultTensors().size() == 1;
    });
    if (shared == activation.getUsers().end())
      return failure();
    // A quantization of its own, at the product: ShareQuantizedRows keeps
    // the earlier of the two.
    auto q8Type = cast<RankedTensorType>(
        cast<QuantizeQ8_1Op>(*shared).getResultTensors()[0].getType());
    Value init =
        createGgmlEmptyTensor(rewriter, matmul.getLoc(), q8Type, activation);
    if (!init)
      return failure();
    Value quantized = QuantizeQ8_1Op::create(
                          rewriter, matmul.getLoc(), TypeRange{q8Type},
                          matmul.getCtx(), activation, init, matmul.getKAttr())
                          .getResultTensors()[0];
    auto prepared = KQuantMatmulQ8_1Op::create(
        rewriter, matmul.getLoc(), matmul.getCtx(), quantized,
        matmul.getPackedWeights(), /*activation_values=*/Value(),
        matmul.getOutput(),
        /*quantized_output=*/Value(), matmul.getKAttr(), matmul.getNAttr(),
        matmul.getFormatAttr());
    for (NamedAttribute attribute : matmul->getAttrs())
      if (attribute.getName().getValue().starts_with("ggml."))
        prepared->setAttr(attribute.getName(), attribute.getValue());
    rewriter.replaceOp(matmul, prepared.getResultTensors());
    return success();
  }
};

} // namespace

void populateHipAddRmsNormQ8FusionPatterns(RewritePatternSet &patterns) {
  patterns.add<FuseAddRmsNormQ8, FoldSkipNorm>(patterns.getContext());
}

void populateHipShareQuantizedRowsPatterns(RewritePatternSet &patterns) {
  patterns
      .add<QuantizeBeforeReshape, ShareQuantizedRows, ReadSharedQuantizedRows>(
          patterns.getContext());
}

} // namespace hip
} // namespace mlir
