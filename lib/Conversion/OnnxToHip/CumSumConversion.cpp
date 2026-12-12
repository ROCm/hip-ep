/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "OnnxToHipUtils.h"
#include "ReadbackScalar.h"

namespace mlir {
namespace hip {
namespace {

/// Value of a single-element integer constant (an inline hip.constant
/// carrier, arith.constant or onnx.Constant), or nullopt.
std::optional<int64_t> constantScalarInt(mlir::Value v) {
  mlir::DenseElementsAttr dense = getConstantDense(v);
  if (!dense)
    if (auto carrier = v.getDefiningOp<mlir::hip::ConstantOp>())
      dense = mlir::dyn_cast_or_null<mlir::DenseElementsAttr>(
          carrier.getValueAttr());
  if (!dense || dense.getNumElements() != 1 ||
      !mlir::isa<mlir::IntegerType>(dense.getElementType()))
    return std::nullopt;
  return (*dense.getValues<llvm::APInt>().begin()).getSExtValue();
}

/// onnx.CumSum -> hip.cumsum
struct CumSumToHip : public mlir::RewritePattern {
  CumSumToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.CumSum", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    auto ctxOrFailure = getContextArg(op, rewriter);
    if (mlir::failed(ctxOrFailure))
      return mlir::failure();
    mlir::Value context = *ctxOrFailure;

    mlir::Location loc = op->getLoc();
    mlir::Value x = op->getOperand(0);
    mlir::Value axis = op->getOperand(1);
    auto resultType =
        mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());

    // Output shape mirrors the data input shape.
    mlir::Value init = createEmptyTensor(rewriter, loc, resultType, x);

    int64_t exclusive = 0;
    if (auto attr = op->getAttrOfType<mlir::IntegerAttr>("exclusive"))
      exclusive = attr.getValue().getSExtValue();
    int64_t reverse = 0;
    if (auto attr = op->getAttrOfType<mlir::IntegerAttr>("reverse"))
      reverse = attr.getValue().getSExtValue();

    // A constant axis spares the runtime a synchronizing D2H read per call.
    mlir::IntegerAttr staticAxis;
    if (std::optional<int64_t> value = constantScalarInt(axis))
      staticAxis = rewriter.getI64IntegerAttr(*value);

    auto hipOp = mlir::hip::CumSumOp::create(
        rewriter, loc, context, x, axis, init,
        rewriter.getI64IntegerAttr(exclusive),
        rewriter.getI64IntegerAttr(reverse), staticAxis);
    rewriter.replaceOp(op, hipOp->getResult(0));
    return mlir::success();
  }
};

} // namespace

void populateCumSumConversionPatterns(RewritePatternSet &patterns,
                                      MLIRContext *ctx) {
  patterns.add<CumSumToHip>(ctx);
}

} // namespace hip
} // namespace mlir
