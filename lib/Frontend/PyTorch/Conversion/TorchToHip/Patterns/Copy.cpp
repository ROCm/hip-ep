/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Conversion/TorchToHip/Patterns.h"
#include "Conversion/TorchToHip/TorchShape.h"
#include "hip/Conversion/HipConversionUtils.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "llvm/ADT/Sequence.h"

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

class CopyLowering : public OpConversionPattern<Torch::AtenCopyOp> {
  using OpConversionPattern::OpConversionPattern;

  // The source broadcasts to the destination's shape. Each source dim must be
  // 1 or provably the destination's dim.
  LogicalResult lowerDynamic(Torch::AtenCopyOp op, OpAdaptor adaptor,
                             RankedTensorType sourceType,
                             RankedTensorType resultType,
                             ConversionPatternRewriter &rewriter) const {
    Value source = adaptor.getSrc();
    Value self = adaptor.getSelf();
    if (self.getType() != resultType ||
        sourceType.getRank() > resultType.getRank() ||
        resultType.getRank() > 8 ||
        sourceType.getElementType() != resultType.getElementType())
      return rewriter.notifyMatchFailure(
          op, "requires matching tensors of rank at most eight");
    int64_t offset = resultType.getRank() - sourceType.getRank();
    for (int64_t dim : llvm::seq<int64_t>(0, sourceType.getRank())) {
      if (!sourceType.isDynamicDim(dim) && sourceType.getDimSize(dim) == 1)
        continue;
      if (!sourceType.isDynamicDim(dim) &&
          !resultType.isDynamicDim(dim + offset)) {
        if (sourceType.getDimSize(dim) != resultType.getDimSize(dim + offset))
          return rewriter.notifyMatchFailure(
              op, "source dimensions cannot broadcast to the destination");
        continue;
      }
      auto equal =
          hip::pytorch::proveDimsEqual(source, dim, self, dim + offset);
      if (failed(equal) || !*equal)
        return rewriter.notifyMatchFailure(
            op, "cannot prove the source dimension equals the destination's");
    }
    if (sourceType == resultType) {
      rewriter.replaceOp(op, source);
      return success();
    }
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Location loc = op.getLoc();
    FailureOr<Value> init =
        hip::pytorch::createEmptyLike(rewriter, op, resultType, self);
    if (failed(init))
      return failure();
    Value shape = hip::pytorch::shapeTensor(
        rewriter, loc, tensor::getMixedSizes(rewriter, loc, self));
    auto expanded = hip::ExpandOp::create(rewriter, loc, *ctxOrFailure, source,
                                          shape, *init);
    rewriter.replaceOp(op, expanded.getResultTensors());
    return success();
  }

  LogicalResult
  matchAndRewrite(Torch::AtenCopyOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value source = adaptor.getSrc();
    auto sourceType = dyn_cast<RankedTensorType>(source.getType());
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (sourceType && resultType &&
        !(sourceType.hasStaticShape() && resultType.hasStaticShape()))
      return lowerDynamic(op, adaptor, sourceType, resultType, rewriter);
    if (!sourceType || !resultType || !sourceType.hasStaticShape() ||
        !resultType.hasStaticShape() ||
        sourceType.getRank() > resultType.getRank() ||
        sourceType.getElementType() != resultType.getElementType())
      return rewriter.notifyMatchFailure(
          op, "requires static tensors with matching element types");

    int64_t offset = resultType.getRank() - sourceType.getRank();
    for (int64_t dim : llvm::seq<int64_t>(0, sourceType.getRank())) {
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
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();

    Location loc = op.getLoc();
    auto shapeType =
        RankedTensorType::get({resultType.getRank()}, rewriter.getI64Type());
    Value shape = hip::ConstantOp::create(rewriter, loc, shapeType,
                                          DenseIntElementsAttr::get(
                                              shapeType, resultType.getShape()))
                      .getResult();
    Value init = tensor::EmptyOp::create(rewriter, loc, resultType.getShape(),
                                         resultType.getElementType());
    auto expanded = hip::ExpandOp::create(rewriter, loc, *ctxOrFailure, source,
                                          shape, init);
    rewriter.replaceOp(op, expanded.getResultTensors());
    return success();
  }
};

} // namespace

void hip::pytorch::populateCopyPatterns(RewritePatternSet &patterns,
                                        const TypeConverter &converter) {
  patterns.add<CopyLowering>(converter, patterns.getContext());
}
