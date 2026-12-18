/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Conversion/TorchToHip/Patterns.h"

#include "hip/Conversion/HipConversionUtils.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include "llvm/ADT/STLExtras.h"

#include <utility>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

/// Lowers a full-axis sort to an ascending `hip.top_k` over the last axis, and
/// to a `hip.reverse` of its results for a descending sort so that NaNs lead as
/// in Torch. Equal elements keep no defined order. Returns the sorted values
/// and their indices.
FailureOr<std::pair<Value, Value>>
lowerFullAxisSort(Operation *op, Value input, Value dim, Value descending,
                  RankedTensorType valuesType, RankedTensorType indicesType,
                  ConversionPatternRewriter &rewriter) {
  FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
  if (failed(ctxOrFailure))
    return failure();

  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  if (!inputType || valuesType != inputType || !indicesType ||
      indicesType.getShape() != inputType.getShape() ||
      !indicesType.getElementType().isSignlessInteger(64) ||
      !llvm::all_of(inputType.getShape(), [](int64_t d) { return d > 0; }) ||
      (!inputType.getElementType().isF16() &&
       !inputType.getElementType().isF32()))
    return rewriter.notifyMatchFailure(
        op, "requires static FP16 or FP32 values and i64 indices");

  int64_t rank = inputType.getRank();
  int64_t axis;
  bool isDescending;
  if (!matchPattern(dim, Torch::m_TorchConstantInt(&axis)) ||
      !matchPattern(descending, Torch::m_TorchConstantBool(&isDescending)))
    return rewriter.notifyMatchFailure(
        op, "requires a constant sort dim and descending flag");
  if (axis < 0)
    axis += rank;
  if (rank < 1 || rank > 8 || axis != rank - 1)
    return rewriter.notifyMatchFailure(
        op, "requires a last-axis sort of rank up to eight");
  int64_t length = inputType.getDimSize(axis);
  // The full GPU sorter supports NaNs. The small TopK selector does not
  // order them, and the full sorter pads to a signed 32-bit power of two.
  if (length <= 256 || length > (int64_t{1} << 30))
    return rewriter.notifyMatchFailure(
        op, "requires a last axis supported by the full GPU sorter");

  Location loc = op->getLoc();
  Value context = *ctxOrFailure;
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
      /*sorted=*/rewriter.getBoolAttr(true),
      /*k_value=*/rewriter.getI64IntegerAttr(length));

  // The GPU sorter always puts NaNs last. Reversing ascending order puts
  // them first for descending Torch sort.
  Value values = sorted->getResult(0);
  Value indices = sorted->getResult(1);
  if (isDescending) {
    auto axes = rewriter.getI64ArrayAttr({axis});
    values = hip::ReverseOp::create(rewriter, loc, context, values,
                                    empty(valuesType), axes)
                 ->getResult(0);
    indices = hip::ReverseOp::create(rewriter, loc, context, indices,
                                     empty(indicesType), axes)
                  ->getResult(0);
  }
  return std::make_pair(values, indices);
}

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
    int64_t k, axis;
    bool largest, sorted;
    if (!matchPattern(op.getK(), Torch::m_TorchConstantInt(&k)) ||
        !matchPattern(op.getDim(), Torch::m_TorchConstantInt(&axis)) ||
        !matchPattern(op.getLargest(), Torch::m_TorchConstantBool(&largest)) ||
        !matchPattern(op.getSorted(), Torch::m_TorchConstantBool(&sorted)))
      return rewriter.notifyMatchFailure(op,
                                         "requires constant topk arguments");
    if (!type ||
        !Torch::isValidDim(Torch::toPositiveDim(axis, type.getRank()),
                           type.getRank()) ||
        k != type.getDimSize(Torch::toPositiveDim(axis, type.getRank())))
      return rewriter.notifyMatchFailure(
          op, "requires k equal to the length of the selected axis");
    auto result = lowerFullAxisSort(op, input, op.getDim(), op.getLargest(),
                                    valuesType, indicesType, rewriter);
    if (failed(result))
      return failure();
    rewriter.replaceOp(op, ValueRange{result->first, result->second});
    return success();
  }
};

class SortLowering : public OpConversionPattern<Torch::AtenSortOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenSortOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto valuesType =
        getTypeConverter()->convertType<RankedTensorType>(op->getResult(0));
    auto indicesType =
        getTypeConverter()->convertType<RankedTensorType>(op->getResult(1));
    auto result = lowerFullAxisSort(op, adaptor.getSelf(), op.getDim(),
                                    op.getDescending(), valuesType, indicesType,
                                    rewriter);
    if (failed(result))
      return failure();
    rewriter.replaceOp(op, ValueRange{result->first, result->second});
    return success();
  }
};

class ArgsortLowering : public OpConversionPattern<Torch::AtenArgsortOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenArgsortOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto valuesType = dyn_cast<RankedTensorType>(adaptor.getSelf().getType());
    if (!valuesType)
      return rewriter.notifyMatchFailure(op, "requires a ranked tensor input");
    auto indicesType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    auto result = lowerFullAxisSort(op, adaptor.getSelf(), op.getDim(),
                                    op.getDescending(), valuesType, indicesType,
                                    rewriter);
    if (failed(result))
      return failure();
    rewriter.replaceOp(op, result->second);
    return success();
  }
};

/// The pinned Torch dialect has no op for the `.stable` overloads, so they
/// arrive as `torch.operator`. The FX importer names them fully qualified
/// (`torch.aten.sort.stable`); the short form is accepted too. Operands are
/// self, stable, dim, descending.
class StableSortOperatorLowering
    : public OpConversionPattern<Torch::OperatorOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::OperatorOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    bool isSort = hip::pytorch::isAtenOperator(op, "aten.sort.stable");
    bool isArgsort = hip::pytorch::isAtenOperator(op, "aten.argsort.stable");
    if ((!isSort && !isArgsort) || op->getNumOperands() != 4 ||
        op->getNumResults() != (isSort ? 2 : 1) || op->getNumRegions() != 0)
      return failure();

    bool stable = false;
    if (!isa<Torch::NoneType>(op->getOperand(1).getType()) &&
        !matchPattern(op->getOperand(1), Torch::m_TorchConstantBool(&stable)))
      return rewriter.notifyMatchFailure(op, "requires a constant stable flag");
    if (stable)
      return op->emitOpError(
          "stable=True is not supported: hip.top_k does not keep equal "
          "elements in input order");

    ValueRange self = adaptor.getODSOperands(0).front();
    if (self.size() != 1)
      return failure();
    RankedTensorType valuesType =
        isSort ? getTypeConverter()->convertType<RankedTensorType>(
                     op->getResult(0))
               : dyn_cast<RankedTensorType>(self.front().getType());
    auto indicesType = getTypeConverter()->convertType<RankedTensorType>(
        op->getResult(isSort ? 1 : 0));
    auto result =
        lowerFullAxisSort(op, self.front(), op->getOperand(2),
                          op->getOperand(3), valuesType, indicesType, rewriter);
    if (failed(result))
      return failure();
    if (isSort)
      rewriter.replaceOp(op, ValueRange{result->first, result->second});
    else
      rewriter.replaceOp(op, result->second);
    return success();
  }
};

} // namespace

void hip::pytorch::populateSortPatterns(RewritePatternSet &patterns,
                                        const TypeConverter &converter) {
  patterns.add<TopkLowering, SortLowering, ArgsortLowering,
               StableSortOperatorLowering>(converter, patterns.getContext());
}
