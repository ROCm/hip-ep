/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Patterns.h"

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"

// Each Torch sort-family op maps 1:1 to one `hip.top_k`, as the ONNX TopK
// conversion does: sort is top-k over the whole axis (k = size(dim),
// largest = descending, sorted), argsort keeps its indices, topk maps its
// arguments. Only structural preconditions are checked here; `hip.top_k`'s
// lowering checks runtime support. `stable` maps like stable=False.

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

FailureOr<int64_t> matchSortAxis(Operation *op, Value input, Value dim,
                                 RankedTensorType valuesType,
                                 RankedTensorType indicesType,
                                 ConversionPatternRewriter &rewriter) {
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  if (!inputType)
    return rewriter.notifyMatchFailure(op, "requires a ranked tensor input");
  int64_t axis;
  if (!matchPattern(dim, Torch::m_TorchConstantInt(&axis)))
    return rewriter.notifyMatchFailure(op, "requires a constant dim");
  axis = Torch::toPositiveDim(axis, inputType.getRank());
  if (!Torch::isValidDim(axis, inputType.getRank()))
    return rewriter.notifyMatchFailure(op,
                                       "requires a dim inside the input rank");
  if (!valuesType || !indicesType ||
      valuesType.getRank() != inputType.getRank() ||
      valuesType.getShape() != indicesType.getShape() ||
      valuesType.getElementType() != inputType.getElementType() ||
      !indicesType.getElementType().isSignlessInteger(64))
    return rewriter.notifyMatchFailure(
        op, "requires values of the input element type and i64 indices of one "
            "shape");
  return axis;
}

Value createConstantK(Location loc, int64_t k,
                      ConversionPatternRewriter &rewriter) {
  auto kType = RankedTensorType::get({}, rewriter.getI64Type());
  auto kAttr = DenseElementsAttr::get(kType, APInt(64, k));
  return hip::ConstantOp::create(rewriter, loc, kType, kAttr).getResult();
}

/// Creates the `hip.top_k`. `k` is the rank-0 i64 operand; `axisExtent` is the
/// result extent on `axis`, an index attribute or an index value.
hip::TopKOp createTopK(Operation *op, Value context, Value input, Value k,
                       OpFoldResult axisExtent, int64_t axis, bool largest,
                       bool sorted, RankedTensorType valuesType,
                       RankedTensorType indicesType,
                       ConversionPatternRewriter &rewriter) {
  Location loc = op->getLoc();
  auto init = [&](RankedTensorType type) -> Value {
    SmallVector<Value> dynamicSizes;
    for (int64_t i = 0, e = type.getRank(); i != e; ++i) {
      if (!type.isDynamicDim(i))
        continue;
      if (i != axis) {
        dynamicSizes.push_back(
            tensor::DimOp::create(rewriter, loc, input, i).getResult());
      } else if (auto attr = dyn_cast<Attribute>(axisExtent)) {
        dynamicSizes.push_back(arith::ConstantIndexOp::create(
            rewriter, loc, cast<IntegerAttr>(attr).getInt()));
      } else {
        dynamicSizes.push_back(cast<Value>(axisExtent));
      }
    }
    return tensor::EmptyOp::create(rewriter, loc, type.getShape(),
                                   type.getElementType(), dynamicSizes);
  };
  return hip::TopKOp::create(
      rewriter, loc, TypeRange{valuesType, indicesType}, context, input, k,
      init(valuesType), init(indicesType), rewriter.getI64IntegerAttr(axis),
      rewriter.getBoolAttr(largest), rewriter.getBoolAttr(sorted));
}

FailureOr<Value> getHipContextArg(Operation *op,
                                  ConversionPatternRewriter &rewriter) {
  auto function = op->getParentOfType<func::FuncOp>();
  if (!function || function.getNumArguments() == 0 ||
      !isa<hip::ContextType>(function.getArgument(0).getType()))
    return rewriter.notifyMatchFailure(
        op, "requires a leading HIP context argument");
  return function.getArgument(0);
}

/// Sort over the whole axis: k = size(dim), built at run time when the axis
/// is dynamic.
FailureOr<hip::TopKOp> createFullSort(Operation *op, Value input, Value dim,
                                      Value descending,
                                      RankedTensorType valuesType,
                                      RankedTensorType indicesType,
                                      ConversionPatternRewriter &rewriter) {
  FailureOr<Value> context = getHipContextArg(op, rewriter);
  if (failed(context))
    return failure();
  bool isDescending;
  if (!matchPattern(descending, Torch::m_TorchConstantBool(&isDescending)))
    return rewriter.notifyMatchFailure(op,
                                       "requires a constant descending flag");
  FailureOr<int64_t> axis =
      matchSortAxis(op, input, dim, valuesType, indicesType, rewriter);
  if (failed(axis))
    return failure();
  Location loc = op->getLoc();
  int64_t extent = cast<RankedTensorType>(input.getType()).getDimSize(*axis);
  Value k;
  OpFoldResult axisExtent;
  if (!ShapedType::isDynamic(extent)) {
    k = createConstantK(loc, extent, rewriter);
    axisExtent = rewriter.getIndexAttr(extent);
  } else {
    Value size = tensor::DimOp::create(rewriter, loc, input, *axis);
    Value sizeI64 =
        arith::IndexCastOp::create(rewriter, loc, rewriter.getI64Type(), size);
    k = tensor::FromElementsOp::create(
        rewriter, loc, RankedTensorType::get({}, rewriter.getI64Type()),
        ValueRange{sizeI64});
    axisExtent = size;
  }
  return createTopK(op, *context, input, k, axisExtent, *axis,
                    /*largest=*/isDescending, /*sorted=*/true, valuesType,
                    indicesType, rewriter);
}

/// The values type of an argsort, which has no values result: the indices
/// shape with the input element type. Null when either type is unranked.
RankedTensorType argsortValuesType(Value input, RankedTensorType indicesType) {
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  if (!inputType || !indicesType)
    return RankedTensorType();
  return RankedTensorType::get(indicesType.getShape(),
                               inputType.getElementType());
}

class TopkLowering : public OpConversionPattern<Torch::AtenTopkOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenTopkOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto valuesType =
        getTypeConverter()->convertType<RankedTensorType>(op->getResult(0));
    auto indicesType =
        getTypeConverter()->convertType<RankedTensorType>(op->getResult(1));
    int64_t k;
    bool largest, sorted;
    if (!matchPattern(op.getK(), Torch::m_TorchConstantInt(&k)) ||
        !matchPattern(op.getLargest(), Torch::m_TorchConstantBool(&largest)) ||
        !matchPattern(op.getSorted(), Torch::m_TorchConstantBool(&sorted)))
      return rewriter.notifyMatchFailure(
          op, "requires constant k, largest and sorted");
    FailureOr<Value> context = getHipContextArg(op, rewriter);
    if (failed(context))
      return failure();
    FailureOr<int64_t> axis = matchSortAxis(op, input, op.getDim(), valuesType,
                                            indicesType, rewriter);
    if (failed(axis))
      return failure();
    int64_t extent = cast<RankedTensorType>(input.getType()).getDimSize(*axis);
    if (k < 0 || (!ShapedType::isDynamic(extent) && k > extent))
      return rewriter.notifyMatchFailure(op,
                                         "requires 0 <= k <= the axis extent");
    hip::TopKOp topK = createTopK(op, *context, input,
                                  createConstantK(op.getLoc(), k, rewriter),
                                  rewriter.getIndexAttr(k), *axis, largest,
                                  sorted, valuesType, indicesType, rewriter);
    rewriter.replaceOp(op, topK->getResults());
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
    auto topK =
        createFullSort(op, adaptor.getSelf(), op.getDim(), op.getDescending(),
                       valuesType, indicesType, rewriter);
    if (failed(topK))
      return failure();
    rewriter.replaceOp(op, (*topK)->getResults());
    return success();
  }
};

class ArgsortLowering : public OpConversionPattern<Torch::AtenArgsortOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenArgsortOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto indicesType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    auto inputType = dyn_cast<RankedTensorType>(adaptor.getSelf().getType());
    RankedTensorType valuesType =
        inputType && indicesType
            ? RankedTensorType::get(indicesType.getShape(),
                                    inputType.getElementType())
            : RankedTensorType();
    auto topK =
        createFullSort(op, adaptor.getSelf(), op.getDim(), op.getDescending(),
                       valuesType, indicesType, rewriter);
    if (failed(topK))
      return failure();
    rewriter.replaceOp(op, (*topK)->getResult(1));
    return success();
  }
};

/// The pinned Torch dialect has no op for the `.stable` overloads, so they
/// arrive as `torch.operator`; matchAtenOperator accepts the importer's fully
/// qualified name (`torch.aten.sort.stable`) and the short form. Operands are
/// self, stable, dim, descending. `stable` maps like stable=False.
class StableSortOperatorLowering
    : public OpConversionPattern<Torch::OperatorOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::OperatorOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    bool isSort = hip::pytorch::matchAtenOperator(op, "aten.sort.stable", 4, 2);
    if (!isSort &&
        !hip::pytorch::matchAtenOperator(op, "aten.argsort.stable", 4, 1))
      return failure();

    ValueRange self = adaptor.getODSOperands(0).front();
    if (self.size() != 1)
      return rewriter.notifyMatchFailure(op,
                                         "requires one converted self tensor");
    auto indicesType = getTypeConverter()->convertType<RankedTensorType>(
        op->getResult(isSort ? 1 : 0));
    auto inputType = dyn_cast<RankedTensorType>(self.front().getType());
    RankedTensorType valuesType;
    if (isSort)
      valuesType =
          getTypeConverter()->convertType<RankedTensorType>(op->getResult(0));
    else if (inputType && indicesType)
      valuesType = RankedTensorType::get(indicesType.getShape(),
                                         inputType.getElementType());
    auto topK =
        createFullSort(op, self.front(), op->getOperand(2), op->getOperand(3),
                       valuesType, indicesType, rewriter);
    if (failed(topK))
      return failure();
    if (isSort)
      rewriter.replaceOp(op, (*topK)->getResults());
    else
      rewriter.replaceOp(op, (*topK)->getResult(1));
    return success();
  }
};

} // namespace

void hip::pytorch::populateSortPatterns(RewritePatternSet &patterns,
                                        const TypeConverter &converter) {
  patterns.add<TopkLowering, SortLowering, ArgsortLowering,
               StableSortOperatorLowering>(converter, patterns.getContext());
}
