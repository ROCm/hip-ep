/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "OnnxToHipUtils.h"

namespace mlir {
namespace hip {
namespace {

/// onnx.Softmax -> hip.miopen.softmax
struct SoftmaxToHip : public mlir::RewritePattern {
  SoftmaxToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Softmax", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

// hip.miopen.softmax normalizes over the last dimension only. Collapsing
// static trailing singleton dimensions makes an explicit axis the last one.
// This preserves both the opset < 13 flatten-from-axis rule and the opset >= 13
// single-axis rule. For schema 13 and later, transpose other axes to the last
// position and back. The importer records the schema version; without it,
// accept only cases whose meaning agrees across versions.
//
// Before: %y = "onnx.Softmax"(%x) {axis = 2 : si64}
//              : (tensor<?x?x2x1xf32>) -> tensor<?x?x2x1xf32>
// After:  %flat = tensor.collapse_shape %x [[0], [1], [2, 3]]
//         %p = hip.miopen.softmax(%ctx) ins(%flat) outs(%init)
//         %y = tensor.expand_shape %p [[0], [1], [2, 3]]
// With onnx.since_version >= 13, axis = 1 on tensor<2x8x64xf32> instead
// transposes to tensor<2x64x8xf32>, normalizes, and transposes back.
mlir::LogicalResult
SoftmaxToHip::matchAndRewrite(mlir::Operation *op,
                              mlir::PatternRewriter &rewriter) const {
  auto inputType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
  if (!inputType || inputType.getRank() < 1)
    return rewriter.notifyMatchFailure(op, "softmax.unranked_or_scalar");
  const int64_t rank = inputType.getRank();
  auto version = op->getAttrOfType<mlir::IntegerAttr>("onnx.since_version");
  bool singleAxis = version && version.getInt() >= 13;
  int64_t axis = version && !singleAxis ? 1 : rank - 1;
  if (auto axisAttr = op->getAttrOfType<mlir::IntegerAttr>("axis")) {
    axis = axisAttr.getSInt();
    if (axis < 0)
      axis += rank;
  } else if (!version && rank != 2) {
    return rewriter.notifyMatchFailure(op, "softmax.default_axis_ambiguous");
  }
  if (axis < 0 || axis >= rank)
    return rewriter.notifyMatchFailure(op, "softmax.axis_out_of_range");
  bool trailingSingletons =
      llvm::all_of(inputType.getShape().drop_front(axis + 1),
                   [](int64_t dim) { return dim == 1; });
  if (!trailingSingletons && !singleAxis)
    return rewriter.notifyMatchFailure(op, "softmax.nonunit_trailing_dim");
  // hip.transpose's runtime descriptor supports at most eight dimensions.
  if (!trailingSingletons && rank > 8)
    return rewriter.notifyMatchFailure(op,
                                       "softmax.transpose_rank_unsupported");
  mlir::Type elemType = inputType.getElementType();
  if (!elemType.isF16() && !elemType.isBF16() && !elemType.isF32())
    return rewriter.notifyMatchFailure(op, "softmax.unsupported_dtype");

  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return mlir::failure();
  mlir::Value context = *ctxOrFailure;

  mlir::Location loc = op->getLoc();
  mlir::Value input = op->getOperand(0);
  auto resultType =
      mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!trailingSingletons) {
    llvm::SmallVector<int64_t> perm;
    for (int64_t dim : llvm::seq<int64_t>(rank))
      perm.push_back(dim);
    std::swap(perm[axis], perm.back());
    llvm::SmallVector<int64_t> shape(inputType.getShape());
    std::swap(shape[axis], shape.back());
    auto transposedType = mlir::RankedTensorType::get(shape, elemType);
    auto transpose = [&](mlir::Value value, mlir::RankedTensorType type) {
      llvm::SmallVector<mlir::Value> dynSizes;
      for (int64_t dim : llvm::seq<int64_t>(rank)) {
        if (type.isDynamicDim(dim))
          dynSizes.push_back(
              mlir::tensor::DimOp::create(rewriter, loc, value, perm[dim]));
      }
      mlir::Value init = mlir::tensor::EmptyOp::create(
          rewriter, loc, type.getShape(), elemType, dynSizes);
      return mlir::hip::TransposeOp::create(rewriter, loc, context, value, init,
                                            rewriter.getI64ArrayAttr(perm))
          ->getResult(0);
    };
    input = transpose(input, transposedType);
    mlir::Value init = createEmptyTensor(rewriter, loc, transposedType, input);
    mlir::Value result =
        mlir::hip::MiopenSoftmaxOp::create(rewriter, loc, context, input, init)
            ->getResult(0);
    rewriter.replaceOp(op, transpose(result, resultType));
    return mlir::success();
  }
  llvm::SmallVector<mlir::ReassociationIndices> reassociation;
  auto softmaxType = resultType;
  if (axis != rank - 1) {
    for (int64_t dim : llvm::seq<int64_t>(axis + 1))
      reassociation.push_back({dim});
    for (int64_t dim : llvm::seq<int64_t>(axis + 1, rank))
      reassociation.back().push_back(dim);
    auto collapsedType = mlir::RankedTensorType::get(
        inputType.getShape().take_front(axis + 1), elemType);
    input = mlir::tensor::CollapseShapeOp::create(rewriter, loc, collapsedType,
                                                  input, reassociation);
    softmaxType = mlir::RankedTensorType::get(
        resultType.getShape().take_front(axis + 1), elemType);
  }
  mlir::Value init = createEmptyTensor(rewriter, loc, softmaxType, input);
  mlir::Value result =
      mlir::hip::MiopenSoftmaxOp::create(rewriter, loc, context, input, init)
          ->getResult(0);
  if (!reassociation.empty())
    result = mlir::tensor::ExpandShapeOp::create(rewriter, loc, resultType,
                                                 result, reassociation);
  rewriter.replaceOp(op, result);
  return mlir::success();
}

/// onnx.Sigmoid -> hip.sigmoid
struct SigmoidToHip : public mlir::RewritePattern {
  SigmoidToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Sigmoid", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult
SigmoidToHip::matchAndRewrite(mlir::Operation *op,
                              mlir::PatternRewriter &rewriter) const {
  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return mlir::failure();
  mlir::Value context = *ctxOrFailure;

  mlir::Location loc = op->getLoc();
  mlir::Value input = op->getOperand(0);
  auto resultType =
      mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
  mlir::Value init = createEmptyTensor(rewriter, loc, resultType, input);
  auto hipOp =
      mlir::hip::SigmoidOp::create(rewriter, loc, context, input, init);
  rewriter.replaceOp(op, hipOp->getResult(0));
  return mlir::success();
}

/// onnx.Tanh -> hip.tanh
struct TanhToHip : public mlir::RewritePattern {
  TanhToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Tanh", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult
TanhToHip::matchAndRewrite(mlir::Operation *op,
                           mlir::PatternRewriter &rewriter) const {
  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return mlir::failure();
  mlir::Value context = *ctxOrFailure;

  mlir::Location loc = op->getLoc();
  mlir::Value input = op->getOperand(0);
  auto resultType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!resultType)
    return rewriter.notifyMatchFailure(op,
                                       "Tanh expects a ranked tensor result");
  mlir::Value init = createEmptyTensor(rewriter, loc, resultType, input);
  auto hipOp = mlir::hip::TanhOp::create(rewriter, loc, context, input, init);
  rewriter.replaceOp(op, hipOp->getResult(0));
  return mlir::success();
}

/// onnx.Softplus -> hip.softplus
struct SoftplusToHip : public mlir::RewritePattern {
  SoftplusToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Softplus", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult
SoftplusToHip::matchAndRewrite(mlir::Operation *op,
                               mlir::PatternRewriter &rewriter) const {
  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return mlir::failure();
  mlir::Value context = *ctxOrFailure;

  mlir::Location loc = op->getLoc();
  mlir::Value input = op->getOperand(0);
  auto resultType =
      mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
  mlir::Value init = createEmptyTensor(rewriter, loc, resultType, input);
  auto hipOp =
      mlir::hip::SoftplusOp::create(rewriter, loc, context, input, init);
  rewriter.replaceOp(op, hipOp->getResult(0));
  return mlir::success();
}

/// onnx.Gelu -> hip.gelu
struct GeluToHip : public mlir::RewritePattern {
  GeluToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Gelu", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult
GeluToHip::matchAndRewrite(mlir::Operation *op,
                           mlir::PatternRewriter &rewriter) const {
  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return mlir::failure();
  mlir::Value context = *ctxOrFailure;

  mlir::Location loc = op->getLoc();
  mlir::Value input = op->getOperand(0);
  auto resultType =
      mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
  mlir::Value init = createEmptyTensor(rewriter, loc, resultType, input);

  // Extract and validate approximate attribute from ONNX op (default to "none")
  mlir::StringAttr approximateAttr = rewriter.getStringAttr("none");
  if (auto attr = op->getAttrOfType<mlir::StringAttr>("approximate")) {
    llvm::StringRef approxValue = attr.getValue();
    // Only "none" and "tanh" are valid per ONNX Gelu spec
    if (approxValue != "none" && approxValue != "tanh") {
      return rewriter.notifyMatchFailure(op, "invalid approximate attribute '" +
                                                 approxValue.str() +
                                                 "', must be 'none' or 'tanh'");
    }
    approximateAttr = attr;
  }

  auto hipOp = mlir::hip::GeluOp::create(rewriter, loc, context, input, init,
                                         approximateAttr);
  rewriter.replaceOp(op, hipOp->getResult(0));
  return mlir::success();
}

/// onnx.Custom(com.microsoft.Gelu) -> hip.gelu with approximate="none".
/// The contrib op has no approximate attribute; it is the erf formula.
struct MicrosoftGeluToHip : public mlir::RewritePattern {
  MicrosoftGeluToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Custom", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult
MicrosoftGeluToHip::matchAndRewrite(mlir::Operation *op,
                                    mlir::PatternRewriter &rewriter) const {
  auto funcNameAttr = op->getAttrOfType<mlir::StringAttr>("function_name");
  if (!funcNameAttr || funcNameAttr.getValue() != "Gelu")
    return rewriter.notifyMatchFailure(op, "not a Gelu operation");

  auto domainAttr = op->getAttrOfType<mlir::StringAttr>("domain_name");
  if (!domainAttr || domainAttr.getValue() != "com.microsoft")
    return rewriter.notifyMatchFailure(op,
                                       "domain must be com.microsoft for Gelu");

  if (op->getNumOperands() != 1 || op->getNumResults() != 1)
    return rewriter.notifyMatchFailure(
        op, "com.microsoft Gelu expects 1 input and 1 result");

  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return rewriter.notifyMatchFailure(op, "missing context argument");
  mlir::Value context = *ctxOrFailure;

  mlir::Location loc = op->getLoc();
  mlir::Value input = op->getOperand(0);
  auto resultType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!resultType)
    return rewriter.notifyMatchFailure(
        op, "com.microsoft Gelu expects ranked output");

  mlir::Value init = createEmptyTensor(rewriter, loc, resultType, input);
  auto hipOp = mlir::hip::GeluOp::create(rewriter, loc, context, input, init,
                                         rewriter.getStringAttr("none"));
  rewriter.replaceOp(op, hipOp->getResult(0));
  return mlir::success();
}

} // namespace

void populateActivationConversionPatterns(RewritePatternSet &patterns,
                                          MLIRContext *ctx) {
  patterns.add<SoftmaxToHip, SigmoidToHip, TanhToHip, SoftplusToHip, GeluToHip,
               MicrosoftGeluToHip>(ctx);
}

} // namespace hip
} // namespace mlir
