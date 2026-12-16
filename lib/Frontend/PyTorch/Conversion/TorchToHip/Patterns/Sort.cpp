/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Patterns.h"

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

class TopkLowering : public OpConversionPattern<Torch::AtenTopkOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenTopkOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto type = dyn_cast<RankedTensorType>(input.getType());
    auto valuesType =
        getTypeConverter()->convertType<RankedTensorType>(op->getResult(0));
    auto indicesType =
        getTypeConverter()->convertType<RankedTensorType>(op->getResult(1));
    if (!type || !type.hasStaticShape() || type != valuesType || !indicesType ||
        indicesType.getShape() != type.getShape() ||
        !indicesType.getElementType().isSignlessInteger(64) ||
        (!type.getElementType().isF16() && !type.getElementType().isF32()) ||
        llvm::any_of(type.getShape(), [](int64_t d) { return d <= 0; }))
      return rewriter.notifyMatchFailure(
          op, "requires static FP16/FP32 full-axis result and i64 indices");
    int64_t k, axis;
    bool largest, sorted;
    if (!matchPattern(op.getK(), Torch::m_TorchConstantInt(&k)) ||
        !matchPattern(op.getDim(), Torch::m_TorchConstantInt(&axis)) ||
        !matchPattern(op.getLargest(), Torch::m_TorchConstantBool(&largest)) ||
        !matchPattern(op.getSorted(), Torch::m_TorchConstantBool(&sorted)))
      return rewriter.notifyMatchFailure(op,
                                         "requires constant topk arguments");
    int64_t rank = type.getRank();
    if (axis < 0)
      axis += rank;
    if (rank < 1 || rank > 8 || axis != rank - 1 ||
        k != type.getDimSize(axis) || k <= 256 || k > (int64_t{1} << 30))
      return rewriter.notifyMatchFailure(
          op, "requires full last axis supported by GPU sorter");
    auto function = op->getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return rewriter.notifyMatchFailure(op, "requires a leading HIP context");
    Location loc = op.getLoc();
    Value context = function.getArgument(0);
    auto kType = RankedTensorType::get({}, rewriter.getI64Type());
    Value kValue =
        hip::ConstantOp::create(rewriter, loc, kType,
                                DenseElementsAttr::get(kType, APInt(64, k)))
            .getResult();
    auto empty = [&](RankedTensorType t) -> Value {
      return tensor::EmptyOp::create(rewriter, loc, t.getShape(),
                                     t.getElementType());
    };
    auto ordered = hip::TopKOp::create(
        rewriter, loc, TypeRange{valuesType, indicesType}, context, input,
        kValue, empty(valuesType), empty(indicesType),
        rewriter.getI64IntegerAttr(axis), rewriter.getBoolAttr(false),
        rewriter.getBoolAttr(true));
    Value values = ordered->getResult(0), indices = ordered->getResult(1);
    if (largest) {
      auto axes = rewriter.getI64ArrayAttr({axis});
      values = hip::ReverseOp::create(rewriter, loc, context, values,
                                      empty(valuesType), axes)
                   ->getResult(0);
      indices = hip::ReverseOp::create(rewriter, loc, context, indices,
                                       empty(indicesType), axes)
                    ->getResult(0);
    }
    rewriter.replaceOp(op, ValueRange{values, indices});
    return success();
  }
};
class SortLowering : public OpConversionPattern<Torch::AtenSortOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenSortOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto function = op->getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return op.emitOpError("requires a leading HIP context argument");

    Value input = adaptor.getSelf();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto valuesType =
        getTypeConverter()->convertType<RankedTensorType>(op->getResult(0));
    auto indicesType =
        getTypeConverter()->convertType<RankedTensorType>(op->getResult(1));
    if (!inputType || valuesType != inputType || !indicesType ||
        indicesType.getShape() != inputType.getShape() ||
        !indicesType.getElementType().isSignlessInteger(64) ||
        !llvm::all_of(inputType.getShape(),
                      [](int64_t dim) { return dim > 0; }) ||
        (!inputType.getElementType().isF16() &&
         !inputType.getElementType().isF32()))
      return op.emitOpError(
          "requires static FP16 or FP32 values and i64 indices");

    int64_t rank = inputType.getRank();
    int64_t axis;
    bool descending;
    if (!matchPattern(op.getDim(), Torch::m_TorchConstantInt(&axis)) ||
        !matchPattern(op.getDescending(),
                      Torch::m_TorchConstantBool(&descending)))
      return op.emitOpError("requires a constant sort dim and descending flag");
    if (axis < 0)
      axis += rank;
    if (rank < 1 || rank > 8 || axis != rank - 1)
      return op.emitOpError("requires a last-axis sort of rank up to eight");
    int64_t length = inputType.getDimSize(axis);
    // The full GPU sorter supports NaNs. The small TopK selector does not
    // order them, and the full sorter pads to a signed 32-bit power of two.
    if (length <= 256 || length > (int64_t{1} << 30))
      return op.emitOpError(
          "requires a last axis supported by the full GPU sorter");

    Location loc = op.getLoc();
    Value context = function.getArgument(0);
    auto kType = RankedTensorType::get({}, rewriter.getI64Type());
    auto kAttr = DenseElementsAttr::get(kType, APInt(64, length));
    Value k = hip::ConstantOp::create(rewriter, loc, kType, kAttr).getResult();
    auto empty = [&](RankedTensorType type) -> Value {
      return tensor::EmptyOp::create(rewriter, loc, type.getShape(),
                                     type.getElementType());
    };
    Value valuesInit = empty(valuesType);
    Value indicesInit = empty(indicesType);
    auto sorted = hip::TopKOp::create(
        rewriter, loc, TypeRange{valuesType, indicesType}, context, input, k,
        valuesInit, indicesInit, rewriter.getI64IntegerAttr(axis),
        /*largest=*/rewriter.getBoolAttr(false),
        /*sorted=*/rewriter.getBoolAttr(true));

    // The GPU sorter always puts NaNs last. Reversing ascending order puts
    // them first for descending Torch sort. This overload does not promise
    // stable ordering among equal values.
    Value values = sorted->getResult(0);
    Value indices = sorted->getResult(1);
    if (descending) {
      auto axes = rewriter.getI64ArrayAttr({axis});
      values = hip::ReverseOp::create(rewriter, loc, context, values,
                                      empty(valuesType), axes)
                   ->getResult(0);
      indices = hip::ReverseOp::create(rewriter, loc, context, indices,
                                       empty(indicesType), axes)
                    ->getResult(0);
    }
    rewriter.replaceOp(op, ValueRange{values, indices});
    return success();
  }
};

} // namespace

void hip::pytorch::populateSortPatterns(RewritePatternSet &patterns,
                                        const TypeConverter &converter) {
  patterns.add<TopkLowering, SortLowering>(converter, patterns.getContext());
}
