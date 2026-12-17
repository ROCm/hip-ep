/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Conversion/TorchToHip/Patterns.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

class CopyLowering : public OpConversionPattern<Torch::AtenCopyOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenCopyOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value source = adaptor.getSrc();
    auto sourceType = dyn_cast<RankedTensorType>(source.getType());
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!sourceType || !resultType || !sourceType.hasStaticShape() ||
        !resultType.hasStaticShape() ||
        sourceType.getRank() > resultType.getRank() ||
        sourceType.getElementType() != resultType.getElementType())
      return rewriter.notifyMatchFailure(
          op, "requires static tensors with matching element types");

    int64_t offset = resultType.getRank() - sourceType.getRank();
    for (int64_t dim = 0; dim < sourceType.getRank(); ++dim) {
      int64_t extent = sourceType.getDimSize(dim);
      if (extent != 1 && extent != resultType.getDimSize(dim + offset))
        return rewriter.notifyMatchFailure(
            op, "source dimensions cannot broadcast to the destination");
    }
    if (sourceType == resultType) {
      rewriter.replaceOp(op, source);
      return success();
    }
    if (resultType.getRank() > 8)
      return rewriter.notifyMatchFailure(
          op, "HIP expand supports up to eight dimensions");
    auto function = op->getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return rewriter.notifyMatchFailure(op, "requires a leading HIP context");

    Location loc = op.getLoc();
    auto shapeType =
        RankedTensorType::get({resultType.getRank()}, rewriter.getI64Type());
    Value shape = hip::ConstantOp::create(rewriter, loc, shapeType,
                                          DenseIntElementsAttr::get(
                                              shapeType, resultType.getShape()))
                      .getResult();
    Value init = tensor::EmptyOp::create(rewriter, loc, resultType.getShape(),
                                         resultType.getElementType());
    auto expanded = hip::ExpandOp::create(
        rewriter, loc, function.getArgument(0), source, shape, init);
    rewriter.replaceOp(op, expanded.getResultTensors());
    return success();
  }
};

} // namespace

void hip::pytorch::populateCopyPatterns(RewritePatternSet &patterns,
                                        const TypeConverter &converter) {
  patterns.add<CopyLowering>(converter, patterns.getContext());
}
