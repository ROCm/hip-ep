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
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

class EmbeddingLowering : public OpConversionPattern<Torch::AtenEmbeddingOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenEmbeddingOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value weight = adaptor.getWeight();
    Value indices = adaptor.getIndices();
    auto weightType = dyn_cast<RankedTensorType>(weight.getType());
    auto indicesType = dyn_cast<RankedTensorType>(indices.getType());
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    // The gather kernel moves rows as bytes, so any floating-point width works,
    // and reads INT32 as well as INT64 indices.
    if (!weightType || !weightType.hasStaticShape() ||
        weightType.getRank() != 2 ||
        !(weightType.getElementType().isF32() ||
          weightType.getElementType().isF16() ||
          weightType.getElementType().isBF16()) ||
        weightType.getDimSize(0) == 0 || weightType.getDimSize(1) == 0 ||
        !indicesType ||
        !(indicesType.getElementType().isSignlessInteger(64) ||
          indicesType.getElementType().isSignlessInteger(32)) ||
        llvm::is_contained(indicesType.getShape(), 0) || !resultType ||
        resultType.getElementType() != weightType.getElementType())
      return rewriter.notifyMatchFailure(
          op, "requires a static FP32, FP16 or BF16 weight matrix and i32 or "
              "i64 indices");

    SmallVector<int64_t> shape(indicesType.getShape());
    shape.push_back(weightType.getDimSize(1));
    if (resultType.getShape() != ArrayRef<int64_t>(shape))
      return rewriter.notifyMatchFailure(
          op, "result must append the embedding width to the indices shape");

    int64_t paddingIdx;
    bool scaleGradByFreq;
    bool sparse;
    if (!matchPattern(op.getPaddingIdx(),
                      Torch::m_TorchConstantInt(&paddingIdx)) ||
        paddingIdx < -1 || paddingIdx >= weightType.getDimSize(0) ||
        !matchPattern(op.getScaleGradByFreq(),
                      Torch::m_TorchConstantBool(&scaleGradByFreq)) ||
        scaleGradByFreq ||
        !matchPattern(op.getSparse(), Torch::m_TorchConstantBool(&sparse)) ||
        sparse)
      return rewriter.notifyMatchFailure(
          op, "requires a constant padding index and default gradient options");

    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();

    // Forward embedding reads the padding row like any other row. This
    // prototype requires IDs within the weight table.
    Location loc = op.getLoc();
    // The indices may have dynamic dims; the result carries them through.
    SmallVector<OpFoldResult> sizes =
        tensor::getMixedSizes(rewriter, loc, indices);
    sizes.push_back(rewriter.getIndexAttr(weightType.getDimSize(1)));
    FailureOr<Value> init =
        hip::pytorch::createEmpty(rewriter, op, resultType, sizes);
    if (failed(init))
      return failure();
    auto gather =
        hip::GatherOp::create(rewriter, loc, *ctxOrFailure, weight, indices,
                              *init, rewriter.getI64IntegerAttr(0));
    rewriter.replaceOp(op, gather->getResults());
    return success();
  }
};

} // namespace

namespace mlir::hip::pytorch {

void populateEmbeddingPatterns(RewritePatternSet &patterns,
                               const TypeConverter &converter) {
  patterns.add<EmbeddingLowering>(converter, patterns.getContext());
}

} // namespace mlir::hip::pytorch
