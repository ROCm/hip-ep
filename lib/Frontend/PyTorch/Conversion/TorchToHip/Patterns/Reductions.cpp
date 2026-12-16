/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Patterns.h"

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CheckedArithmetic.h"

#include <algorithm>
#include <type_traits>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

template <typename TorchOp>
FailureOr<SmallVector<int64_t>> getListReductionAxes(TorchOp op) {
  SmallVector<int64_t> axes;
  if (!isa<Torch::NoneType>(op.getDim().getType()) &&
      !matchPattern(op.getDim(), Torch::m_TorchListOfConstantInts(axes)))
    return failure();
  if (axes.empty()) {
    auto input = dyn_cast<Torch::ValueTensorType>(op.getSelf().getType());
    if (!input || !input.hasSizes() || input.getSizes().empty())
      return failure();
    for (int64_t axis = 0; axis < static_cast<int64_t>(input.getSizes().size());
         ++axis)
      axes.push_back(axis);
  }
  return axes;
}

FailureOr<SmallVector<int64_t>>
getReductionAxes(Torch::AtenSumDimIntListOp op) {
  return getListReductionAxes(op);
}

FailureOr<SmallVector<int64_t>> getReductionAxes(Torch::AtenMeanDimOp op) {
  return getListReductionAxes(op);
}
FailureOr<SmallVector<int64_t>> getReductionAxes(Torch::AtenProdDimIntOp op) {
  int64_t axis;
  if (!matchPattern(op.getDim(), Torch::m_TorchConstantInt(&axis)))
    return failure();
  return SmallVector<int64_t>{axis};
}

template <typename TorchOp, typename HipOp>
class StaticReductionLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getSelf().size() != 1 || !adaptor.getDtype().empty())
      return rewriter.notifyMatchFailure(op, "requires the input's dtype");
    Value input = adaptor.getSelf().front();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto resultType =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (!inputType || !resultType || !inputType.hasStaticShape() ||
        !llvm::all_of(inputType.getShape(), [](int64_t d) { return d > 0; }))
      return rewriter.notifyMatchFailure(op,
                                         "requires a nonempty static input");
    Type source = inputType.getElementType();
    Type element = resultType.getElementType();
    constexpr bool isSum = std::is_same_v<HipOp, hip::ReduceSumOp>;
    const bool countMask =
        isSum && source.isSignlessInteger(1) && element.isSignlessInteger(64);
    const bool sameType =
        source == element &&
        (element.isF16() || element.isSignlessInteger(64) ||
         ((isSum ||
           std::is_same_v<HipOp, hip::ReduceMeanOp>)&&element.isF32()));
    constexpr bool isMean = std::is_same_v<HipOp, hip::ReduceMeanOp>;
    if ((!countMask && !sameType) ||
        (isMean && !element.isF16() && !element.isF32()))
      return rewriter.notifyMatchFailure(op, "unsupported reduction dtype");

    auto constantAxes = getReductionAxes(op);
    bool keepDims;
    if (failed(constantAxes) ||
        !matchPattern(op.getKeepdim(), Torch::m_TorchConstantBool(&keepDims)))
      return rewriter.notifyMatchFailure(op,
                                         "requires constant axes and keepdim");
    SmallVector<int64_t> &axes = *constantAxes;

    const int64_t rank = inputType.getRank();
    for (int64_t &axis : axes) {
      if (axis < 0)
        axis += rank;
      if (axis < 0 || axis >= rank)
        return rewriter.notifyMatchFailure(op,
                                           "reduction axis is out of range");
    }
    llvm::sort(axes);
    if (std::adjacent_find(axes.begin(), axes.end()) != axes.end())
      return rewriter.notifyMatchFailure(op, "reduction axes must be unique");

    SmallVector<int64_t> resultShape;
    for (int64_t dim = 0; dim < rank; ++dim) {
      if (llvm::is_contained(axes, dim)) {
        if (keepDims)
          resultShape.push_back(1);
      } else {
        int64_t extent = inputType.getDimSize(dim);

        resultShape.push_back(extent);
      }
    }
    if (resultType.getShape() != ArrayRef<int64_t>(resultShape))
      return rewriter.notifyMatchFailure(
          op, "result shape does not match the reduction axes");

    auto function = op->template getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return rewriter.notifyMatchFailure(op, "requires a leading HIP context");

    Location loc = op.getLoc();
    Value context = function.getArgument(0);
    if (countMask) {
      auto scalar = [&](int64_t number) {
        auto scalarType = RankedTensorType::get({}, element);
        auto value = DenseIntElementsAttr::get(scalarType, {number});
        return hip::ConstantOp::create(rewriter, loc, scalarType, value)
            .getResult();
      };
      Value integers =
          tensor::EmptyOp::create(rewriter, loc, inputType.getShape(), element);
      Value ones = scalar(1);
      Value zeros = scalar(0);
      input = hip::WhereOp::create(rewriter, loc, context, input, ones, zeros,
                                   integers)
                  ->getResult(0);
    }
    bool contiguous =
        axes.back() - axes.front() + 1 == static_cast<int64_t>(axes.size());
    if (!contiguous && isMean)
      return rewriter.notifyMatchFailure(
          op, "noncontiguous mean requires a single division");
    if (!contiguous && element.isF16())
      return rewriter.notifyMatchFailure(
          op, "noncontiguous FP16 reduction requires FP32 accumulation");
    if (contiguous) {
      auto axesType = RankedTensorType::get({static_cast<int64_t>(axes.size())},
                                            rewriter.getI64Type());
      Value axesValue = arith::ConstantOp::create(
          rewriter, loc, axesType, DenseIntElementsAttr::get(axesType, axes));
      Value init = tensor::EmptyOp::create(rewriter, loc, resultShape, element);
      auto reduction = HipOp::create(rewriter, loc, context, input, axesValue,
                                     init, rewriter.getI64IntegerAttr(keepDims),
                                     rewriter.getI64IntegerAttr(0),
                                     rewriter.getDenseI64ArrayAttr(axes));
      rewriter.replaceOp(op, reduction.getResultTensors());
      return success();
    }
    if (!keepDims && resultType.getRank() == 0)
      return rewriter.notifyMatchFailure(
          op, "scalar result requires one contiguous reduction run");
    SmallVector<int64_t> keptShape(inputType.getShape());
    size_t begin = 0;
    while (begin < axes.size()) {
      size_t end = begin + 1;
      while (end < axes.size() && axes[end] == axes[end - 1] + 1)
        ++end;
      ArrayRef<int64_t> run(axes.data() + begin, end - begin);
      for (int64_t axis : run)
        keptShape[axis] = 1;
      auto axesType = RankedTensorType::get({static_cast<int64_t>(run.size())},
                                            rewriter.getI64Type());
      Value axesValue = arith::ConstantOp::create(
          rewriter, loc, axesType, DenseIntElementsAttr::get(axesType, run));
      Value init = tensor::EmptyOp::create(rewriter, loc, keptShape, element);
      auto reduction = HipOp::create(rewriter, loc, context, input, axesValue,
                                     init, rewriter.getI64IntegerAttr(1),
                                     rewriter.getI64IntegerAttr(0),
                                     rewriter.getDenseI64ArrayAttr(run));
      input = reduction.getResultTensors().front();
      begin = end;
    }
    if (!keepDims) {
      SmallVector<ReassociationIndices> groups;
      for (int64_t dim = 0; dim < rank; ++dim) {
        if (llvm::is_contained(axes, dim)) {
          if (!groups.empty())
            groups.back().push_back(dim);
        } else {
          if (groups.empty() && dim > 0) {
            ReassociationIndices group;
            for (int64_t preceding = 0; preceding <= dim; ++preceding)
              group.push_back(preceding);
            groups.push_back(std::move(group));
          } else {
            groups.push_back({dim});
          }
        }
      }
      input = tensor::CollapseShapeOp::create(rewriter, loc, resultType, input,
                                              groups);
    }
    rewriter.replaceOp(op, input);
    return success();
  }
};

template <typename TorchOp, typename HipOp>
class AxisExtremaLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto source = dyn_cast<RankedTensorType>(input.getType());
    auto result =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (!source || !source.hasStaticShape() || source.getRank() == 0 ||
        llvm::any_of(source.getShape(), [](int64_t dim) { return dim <= 0; }) ||
        !result || source.getElementType() != result.getElementType() ||
        (!source.getElementType().isF16() && !source.getElementType().isF32()))
      return rewriter.notifyMatchFailure(
          op, "requires positive static FP16 or FP32 input");
    SmallVector<int64_t> axes;
    bool keep;
    if (!matchPattern(op.getDim(), Torch::m_TorchListOfConstantInts(axes)) ||
        !matchPattern(op.getKeepdim(), Torch::m_TorchConstantBool(&keep)))
      return rewriter.notifyMatchFailure(op,
                                         "requires constant axes and keepdim");
    if (axes.empty())
      for (int64_t axis = 0; axis < source.getRank(); ++axis)
        axes.push_back(axis);
    for (int64_t &axis : axes) {
      axis = Torch::toPositiveDim(axis, source.getRank());
      if (!Torch::isValidDim(axis, source.getRank()))
        return rewriter.notifyMatchFailure(op, "axis out of range");
    }
    llvm::sort(axes);
    if (std::adjacent_find(axes.begin(), axes.end()) != axes.end() ||
        axes.back() - axes.front() + 1 != static_cast<int64_t>(axes.size()))
      return rewriter.notifyMatchFailure(op,
                                         "requires distinct contiguous axes");
    SmallVector<int64_t> shape;
    for (int64_t axis = 0; axis < source.getRank(); ++axis) {
      if (llvm::is_contained(axes, axis)) {
        if (keep)
          shape.push_back(1);
      } else {
        shape.push_back(source.getDimSize(axis));
      }
    }
    if (result.getShape() != ArrayRef<int64_t>(shape))
      return rewriter.notifyMatchFailure(op,
                                         "result shape disagrees with axes");
    auto function = op->template getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return rewriter.notifyMatchFailure(op, "requires leading HIP context");
    Location loc = op.getLoc();
    auto axesType = RankedTensorType::get({static_cast<int64_t>(axes.size())},
                                          rewriter.getI64Type());
    Value axesValue = arith::ConstantOp::create(
        rewriter, loc, axesType, DenseIntElementsAttr::get(axesType, axes));
    Value init =
        tensor::EmptyOp::create(rewriter, loc, shape, result.getElementType());
    auto reduced = HipOp::create(
        rewriter, loc, function.getArgument(0), input, axesValue, init,
        rewriter.getI64IntegerAttr(keep), rewriter.getI64IntegerAttr(0),
        rewriter.getDenseI64ArrayAttr(axes));
    rewriter.replaceOp(op, reduced.getResultTensors());
    return success();
  }
};
template <typename TorchOp, typename HipOp>
class MaxAllLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto source = dyn_cast<RankedTensorType>(input.getType());
    auto result =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (!source || !source.hasStaticShape() || !result || result.getRank() ||
        source.getElementType() != result.getElementType() ||
        (!source.getElementType().isF16() && !source.getElementType().isF32()))
      return rewriter.notifyMatchFailure(
          op, "requires a static floating-point reduction");
    if (source.getRank() == 0) {
      rewriter.replaceOp(op, input);
      return success();
    }

    SmallVector<int64_t> axes;
    int64_t elementCount = 1;
    for (auto [axis, extent] : llvm::enumerate(source.getShape())) {
      auto total = llvm::checkedMul(elementCount, extent);
      if (!total || extent == 0)
        return rewriter.notifyMatchFailure(op, "requires a nonempty tensor");
      elementCount = *total;
      axes.push_back(axis);
    }
    auto function = op->template getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return rewriter.notifyMatchFailure(op, "requires a leading HIP context");

    Location loc = op.getLoc();
    auto axesType =
        RankedTensorType::get({source.getRank()}, rewriter.getI64Type());
    Value axesValue = arith::ConstantOp::create(
        rewriter, loc, axesType,
        DenseIntElementsAttr::get(axesType, ArrayRef<int64_t>(axes)));
    Value init = tensor::EmptyOp::create(rewriter, loc, result.getShape(),
                                         result.getElementType());
    auto zero = rewriter.getI64IntegerAttr(0);
    // The shared FP16/FP32 maximum reduction propagates NaNs. Producing the
    // scalar directly also keeps the result shape consistent with the ABI.
    auto maximum =
        HipOp::create(rewriter, loc, function.getArgument(0), input, axesValue,
                      init, zero, zero, rewriter.getDenseI64ArrayAttr(axes));
    rewriter.replaceOp(op, maximum.getResultTensors());
    return success();
  }
};

template <typename TorchOp, bool Minimum>
class MaxDimLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto valuesType =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op->getResult(0));
    auto indicesType =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op->getResult(1));
    int64_t axis;
    bool keepDim;
    if (!inputType || !valuesType || !indicesType ||
        !inputType.hasStaticShape() || inputType.getRank() == 0 ||
        inputType.getRank() > 4 ||
        !llvm::all_of(inputType.getShape(), [](int64_t d) { return d > 0; }) ||
        !matchPattern(op.getDim(), Torch::m_TorchConstantInt(&axis)) ||
        !matchPattern(op.getKeepdim(), Torch::m_TorchConstantBool(&keepDim)))
      return rewriter.notifyMatchFailure(
          op, "requires a static tensor, axis and keepdim flag");

    const int64_t rank = inputType.getRank();
    if (rank == 1 && !keepDim)
      return rewriter.notifyMatchFailure(
          op, "rank-one scalar extrema result is unsupported");
    if (axis < 0)
      axis += rank;
    Type element = inputType.getElementType();
    if (axis < 0 || axis >= rank || (!element.isF16() && !element.isF32()) ||
        valuesType.getElementType() != element ||
        !indicesType.getElementType().isSignlessInteger(64))
      return rewriter.notifyMatchFailure(
          op, "requires a valid axis and floating values with i64 indices");

    SmallVector<int64_t> keptShape(inputType.getShape());
    keptShape[axis] = 1;
    SmallVector<int64_t> resultShape(keptShape);
    if (!keepDim)
      resultShape.erase(resultShape.begin() + axis);
    if (valuesType.getShape() != ArrayRef<int64_t>(resultShape) ||
        indicesType.getShape() != ArrayRef<int64_t>(resultShape))
      return rewriter.notifyMatchFailure(op,
                                         "result shapes do not match the axis");

    auto function = op->template getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return rewriter.notifyMatchFailure(op, "requires a leading HIP context");

    Location loc = op.getLoc();
    Value context = function.getArgument(0);
    auto axisAttr = rewriter.getI64IntegerAttr(axis);
    Value indicesInit = tensor::EmptyOp::create(rewriter, loc, keptShape,
                                                rewriter.getI64Type());
    // Negating floating values turns minimum selection into maximum selection.
    // ArgMax retains the first equal value and propagates the first NaN.
    Value orderInput = input;
    if constexpr (Minimum) {
      Value init =
          tensor::EmptyOp::create(rewriter, loc, inputType.getShape(), element);
      orderInput =
          hip::NegOp::create(rewriter, loc, context, input, init)->getResult(0);
    }
    Value indices =
        hip::ArgMaxOp::create(rewriter, loc, context, orderInput, indicesInit,
                              axisAttr, rewriter.getI64IntegerAttr(1),
                              rewriter.getI64IntegerAttr(0))
            ->getResult(0);
    Value valuesInit =
        tensor::EmptyOp::create(rewriter, loc, keptShape, element);
    Value values = hip::GatherElementsOp::create(rewriter, loc, context, input,
                                                 indices, valuesInit, axisAttr)
                       ->getResult(0);
    if (!keepDim) {
      SmallVector<ReassociationIndices> reassociation;
      for (int64_t dim = 0; dim < rank; ++dim) {
        if (dim == axis) {
          if (dim != 0)
            reassociation.back().push_back(dim);
        } else if (dim == 1 && axis == 0) {
          reassociation.push_back({0, 1});
        } else {
          reassociation.push_back({dim});
        }
      }
      values = tensor::CollapseShapeOp::create(rewriter, loc, valuesType,
                                               values, reassociation);
      indices = tensor::CollapseShapeOp::create(rewriter, loc, indicesType,
                                                indices, reassociation);
    }
    rewriter.replaceOp(op, {values, indices});
    return success();
  }
};

template <typename TorchOp, bool WithMean>
class ConstantVarianceLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getSelf().size() != 1)
      return rewriter.notifyMatchFailure(op, "requires one input");
    auto literal =
        op.getSelf().template getDefiningOp<Torch::ValueTensorLiteralOp>();
    auto data = literal ? dyn_cast<DenseFPElementsAttr>(literal.getValue())
                        : DenseFPElementsAttr{};
    auto input =
        dyn_cast<RankedTensorType>(adaptor.getSelf().front().getType());
    auto varianceType =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op->getResult(0));
    if (!data || !data.isSplat() || !data.getSplatValue<APFloat>().isFinite() ||
        !input || !input.hasStaticShape() || input.getRank() == 0 ||
        !input.getElementType().isF32() || !varianceType ||
        !varianceType.getElementType().isF32() ||
        llvm::any_of(input.getShape(), [](int64_t d) { return d <= 0; }))
      return rewriter.notifyMatchFailure(
          op, "requires a positive static finite FP32 literal splat");
    int64_t correction = 1;
    if (!isa<Torch::NoneType>(op.getCorrection().getType()) &&
        !matchPattern(op.getCorrection(),
                      Torch::m_TorchConstantInt(&correction)))
      return rewriter.notifyMatchFailure(
          op, "requires an integer correction or None");
    if (correction < 0)
      return rewriter.notifyMatchFailure(op, "requires nonnegative correction");
    bool keep;
    if (!matchPattern(op.getKeepdim(), Torch::m_TorchConstantBool(&keep)))
      return rewriter.notifyMatchFailure(op, "requires constant keepdim");
    SmallVector<int64_t> axes;
    if (!isa<Torch::NoneType>(op.getDim().getType()) &&
        !matchPattern(op.getDim(), Torch::m_TorchListOfConstantInts(axes)))
      return rewriter.notifyMatchFailure(op, "requires constant dimensions");
    if (axes.empty())
      for (int64_t i = 0; i < input.getRank(); ++i)
        axes.push_back(i);
    for (int64_t &axis : axes) {
      if (axis < 0)
        axis += input.getRank();
      if (axis < 0 || axis >= input.getRank())
        return rewriter.notifyMatchFailure(op, "axis is out of range");
    }
    llvm::sort(axes);
    if (std::adjacent_find(axes.begin(), axes.end()) != axes.end())
      return rewriter.notifyMatchFailure(op, "axes must be distinct");
    int64_t count = 1;
    for (int64_t axis : axes) {
      auto product = llvm::checkedMul(count, input.getDimSize(axis));
      if (!product)
        return rewriter.notifyMatchFailure(op, "reduction volume overflows");
      count = *product;
    }
    if (correction >= count)
      return rewriter.notifyMatchFailure(
          op, "correction must be smaller than reduction count");
    SmallVector<int64_t> shape;
    for (int64_t i = 0; i < input.getRank(); ++i) {
      if (llvm::is_contained(axes, i)) {
        if (keep)
          shape.push_back(1);
      } else
        shape.push_back(input.getDimSize(i));
    }
    if (varianceType.getShape() != ArrayRef<int64_t>(shape))
      return rewriter.notifyMatchFailure(
          op, "variance shape does not match reduction");
    if constexpr (WithMean) {
      auto meanType =
          this->getTypeConverter()->template convertType<RankedTensorType>(
              op->getResult(1));
      if (meanType != varianceType)
        return rewriter.notifyMatchFailure(
            op, "mean shape and dtype must match variance");
    }
    Location loc = op.getLoc();
    auto zero =
        DenseElementsAttr::get(varianceType, rewriter.getF32FloatAttr(0.0));
    Value variance =
        hip::ConstantOp::create(rewriter, loc, varianceType, zero).getResult();
    if constexpr (WithMean) {
      auto value =
          FloatAttr::get(rewriter.getF32Type(), data.getSplatValue<APFloat>());
      Value mean =
          hip::ConstantOp::create(rewriter, loc, varianceType,
                                  DenseElementsAttr::get(varianceType, value))
              .getResult();
      rewriter.replaceOpWithMultiple(op,
                                     {ValueRange{variance}, ValueRange{mean}});
    } else {
      rewriter.replaceOp(op, variance);
    }
    return success();
  }
};
template <typename TorchOp>
class L2NormLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getSelf().size() != 1)
      return rewriter.notifyMatchFailure(op, "requires one input");
    Value input = adaptor.getSelf().front();
    auto type = dyn_cast<RankedTensorType>(input.getType());
    auto result =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (!type || !result || !type.hasStaticShape() || type.getRank() == 0 ||
        type.getRank() > 4 || !type.getElementType().isF32() ||
        !result.getElementType().isF32() ||
        llvm::any_of(type.getShape(), [](int64_t d) { return d <= 0; }))
      return rewriter.notifyMatchFailure(
          op, "requires positive static FP32 rank 1 to 4");
    constexpr bool scalar = std::is_same_v<TorchOp, Torch::AtenNormScalarOp>;
    constexpr bool scalarDim =
        std::is_same_v<TorchOp, Torch::AtenNormScalarOptDimOp>;
    constexpr bool linalg = std::is_same_v<TorchOp, Torch::AtenLinalgNormOp>;
    Value ord;
    if constexpr (scalar || scalarDim)
      ord = op.getP();
    else
      ord = op.getOrd();
    int64_t integerOrd = 0;
    double floatOrd = 0;
    bool noneOrd = isa<Torch::NoneType>(ord.getType());
    bool two = (matchPattern(ord, Torch::m_TorchConstantInt(&integerOrd)) &&
                integerOrd == 2) ||
               (matchPattern(ord, Torch::m_TorchConstantFloat(&floatOrd)) &&
                floatOrd == 2.0);
    if ((!noneOrd && !two) || (noneOrd && !(scalarDim || linalg)))
      return rewriter.notifyMatchFailure(
          op, "only L2 or default Frobenius norm is supported");
    SmallVector<int64_t> axes;
    bool keep = false;
    if constexpr (!scalar) {
      if (!matchPattern(op.getKeepdim(), Torch::m_TorchConstantBool(&keep)))
        return rewriter.notifyMatchFailure(op, "requires constant keepdim");
      if constexpr (!scalarDim) {
        if (!isa<Torch::NoneType>(op.getDtype().getType()))
          return rewriter.notifyMatchFailure(op,
                                             "explicit dtype is unsupported");
      }
      if (!isa<Torch::NoneType>(op.getDim().getType()) &&
          !matchPattern(op.getDim(), Torch::m_TorchListOfConstantInts(axes)))
        return rewriter.notifyMatchFailure(op, "requires constant dimensions");
    }
    if (axes.empty())
      for (int64_t i = 0; i < type.getRank(); ++i)
        axes.push_back(i);
    for (auto &axis : axes) {
      if (axis < 0)
        axis += type.getRank();
      if (axis < 0 || axis >= type.getRank())
        return rewriter.notifyMatchFailure(op, "axis out of range");
    }
    llvm::sort(axes);
    if (std::adjacent_find(axes.begin(), axes.end()) != axes.end() ||
        axes.back() - axes.front() + 1 != static_cast<int64_t>(axes.size()))
      return rewriter.notifyMatchFailure(op,
                                         "requires distinct contiguous axes");
    if constexpr (linalg) {
      if ((two && axes.size() != 1) || (noneOrd && axes.size() > 2))
        return rewriter.notifyMatchFailure(
            op,
            "matrix spectral norm or higher-rank linalg norm is unsupported");
    }
    SmallVector<int64_t> shape;
    for (int64_t i = 0; i < type.getRank(); ++i) {
      if (llvm::is_contained(axes, i)) {
        if (keep)
          shape.push_back(1);
      } else
        shape.push_back(type.getDimSize(i));
    }
    if (result.getShape() != ArrayRef<int64_t>(shape))
      return rewriter.notifyMatchFailure(
          op, "result shape does not match reduction");
    auto function = op->template getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return rewriter.notifyMatchFailure(op, "requires a leading HIP context");
    Location loc = op.getLoc();
    auto axesType = RankedTensorType::get({static_cast<int64_t>(axes.size())},
                                          rewriter.getI64Type());
    Value axesValue = arith::ConstantOp::create(
        rewriter, loc, axesType, DenseIntElementsAttr::get(axesType, axes));
    Value init =
        tensor::EmptyOp::create(rewriter, loc, shape, type.getElementType());
    auto norm = hip::ReduceL2Op::create(
        rewriter, loc, function.getArgument(0), input, axesValue, init,
        rewriter.getI64IntegerAttr(keep), rewriter.getI64IntegerAttr(0),
        rewriter.getDenseI64ArrayAttr(axes));
    rewriter.replaceOp(op, norm.getResultTensors());
    return success();
  }
};
template <typename TorchOp, bool AllDimensions>
class AllLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto type = dyn_cast<RankedTensorType>(input.getType());
    auto result =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (!type || !result || !type.hasStaticShape() || type.getRank() == 0 ||
        type.getRank() > 4 || !type.getElementType().isSignlessInteger(1) ||
        !result.getElementType().isSignlessInteger(1) ||
        llvm::any_of(type.getShape(), [](int64_t d) { return d <= 0; }))
      return rewriter.notifyMatchFailure(
          op, "requires a nonempty static boolean tensor of rank 1 to 4");
    SmallVector<int64_t> axes;
    bool keep = false;
    if constexpr (AllDimensions) {
      for (int64_t i = 0; i < type.getRank(); ++i)
        axes.push_back(i);
    } else {
      int64_t axis;
      if (!matchPattern(op.getDim(), Torch::m_TorchConstantInt(&axis)) ||
          !matchPattern(op.getKeepdim(), Torch::m_TorchConstantBool(&keep)))
        return rewriter.notifyMatchFailure(op,
                                           "requires constant dim and keepdim");
      if (axis < 0)
        axis += type.getRank();
      if (axis < 0 || axis >= type.getRank())
        return rewriter.notifyMatchFailure(op, "axis out of range");
      axes.push_back(axis);
    }
    SmallVector<int64_t> shape;
    for (int64_t i = 0; i < type.getRank(); ++i) {
      if (llvm::is_contained(axes, i)) {
        if (keep)
          shape.push_back(1);
      } else
        shape.push_back(type.getDimSize(i));
    }
    if (result.getShape() != ArrayRef<int64_t>(shape))
      return rewriter.notifyMatchFailure(
          op, "result shape does not match reduction");
    auto function = op->template getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return rewriter.notifyMatchFailure(op, "requires a leading HIP context");
    Location loc = op.getLoc();
    Value context = function.getArgument(0);
    auto scalarType = RankedTensorType::get({}, rewriter.getI64Type());
    auto constant = [&](int64_t n) -> Value {
      return hip::ConstantOp::create(rewriter, loc, scalarType,
                                     DenseIntElementsAttr::get(scalarType, {n}))
          .getResult();
    };
    Value zero = constant(0), one = constant(1);
    Value intInit = tensor::EmptyOp::create(rewriter, loc, type.getShape(),
                                            rewriter.getI64Type());
    Value falseMask =
        hip::WhereOp::create(rewriter, loc, context, input, zero, one, intInit)
            ->getResult(0);
    auto axesType = RankedTensorType::get({static_cast<int64_t>(axes.size())},
                                          rewriter.getI64Type());
    Value axesValue = arith::ConstantOp::create(
        rewriter, loc, axesType, DenseIntElementsAttr::get(axesType, axes));
    Value sumInit =
        tensor::EmptyOp::create(rewriter, loc, shape, rewriter.getI64Type());
    Value sum =
        hip::ReduceSumOp::create(rewriter, loc, context, falseMask, axesValue,
                                 sumInit, rewriter.getI64IntegerAttr(keep),
                                 rewriter.getI64IntegerAttr(0),
                                 rewriter.getDenseI64ArrayAttr(axes))
            ->getResult(0);
    Value init =
        tensor::EmptyOp::create(rewriter, loc, shape, rewriter.getI1Type());
    Value all = hip::EqualOp::create(rewriter, loc, context, sum, zero, init)
                    ->getResult(0);
    rewriter.replaceOp(op, all);
    return success();
  }
};
class ArgmaxLowering : public OpConversionPattern<Torch::AtenArgmaxOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenArgmaxOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    int64_t axis;
    bool keepDim;
    if (!inputType || !resultType || !inputType.hasStaticShape() ||
        inputType.getRank() == 0 || inputType.getRank() > 4 ||
        !llvm::all_of(inputType.getShape(), [](int64_t d) { return d > 0; }) ||
        !matchPattern(op.getDim(), Torch::m_TorchConstantInt(&axis)) ||
        !matchPattern(op.getKeepdim(), Torch::m_TorchConstantBool(&keepDim)))
      return rewriter.notifyMatchFailure(
          op, "requires a positive static shape and constant dimension");
    int64_t rank = inputType.getRank();
    if (axis < 0)
      axis += rank;
    Type element = inputType.getElementType();
    if (axis < 0 || axis >= rank || (rank == 1 && !keepDim) ||
        (!element.isF16() && !element.isF32()) ||
        !resultType.getElementType().isSignlessInteger(64))
      return rewriter.notifyMatchFailure(
          op, "unsupported axis, dtype or scalar result");
    SmallVector<int64_t> shape(inputType.getShape());
    if (keepDim)
      shape[axis] = 1;
    else
      shape.erase(shape.begin() + axis);
    if (resultType.getShape() != ArrayRef<int64_t>(shape))
      return rewriter.notifyMatchFailure(
          op, "result shape does not match reduction");
    auto function = op->getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return rewriter.notifyMatchFailure(op, "requires a leading HIP context");
    Location loc = op.getLoc();
    Value init =
        tensor::EmptyOp::create(rewriter, loc, shape, rewriter.getI64Type());
    Value result =
        hip::ArgMaxOp::create(rewriter, loc, function.getArgument(0), input,
                              init, rewriter.getI64IntegerAttr(axis),
                              rewriter.getI64IntegerAttr(keepDim),
                              rewriter.getI64IntegerAttr(0))
            ->getResult(0);
    rewriter.replaceOp(op, result);
    return success();
  }
};
class SoftmaxLowering : public OpConversionPattern<Torch::Aten_SoftmaxOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::Aten_SoftmaxOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto source = dyn_cast<RankedTensorType>(input.getType());
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    int64_t axis;
    bool halfToFloat;
    if (!source || !result || !source.hasStaticShape() ||
        source.getRank() == 0 || source.getShape() != result.getShape() ||
        !matchPattern(op.getDim(), Torch::m_TorchConstantInt(&axis)) ||
        !matchPattern(op.getHalfToFloat(),
                      Torch::m_TorchConstantBool(&halfToFloat)))
      return rewriter.notifyMatchFailure(
          op, "requires static shape and constant flags");
    axis = Torch::toPositiveDim(axis, source.getRank());
    if (axis != source.getRank() - 1)
      return rewriter.notifyMatchFailure(op,
                                         "requires the last softmax dimension");
    Type inputElement = source.getElementType();
    Type outputElement = result.getElementType();
    if (halfToFloat) {
      if (!inputElement.isF16() || !outputElement.isF32())
        return rewriter.notifyMatchFailure(
            op, "requires FP16 input and FP32 output");
    } else if (inputElement != outputElement ||
               (!inputElement.isF16() && !inputElement.isF32())) {
      return rewriter.notifyMatchFailure(
          op, "requires matching FP16 or FP32 types");
    }
    auto function = op->getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return rewriter.notifyMatchFailure(op, "requires a leading HIP context");
    Value context = function.getArgument(0);
    Location loc = op.getLoc();
    if (halfToFloat) {
      Value init = tensor::EmptyOp::create(rewriter, loc, result.getShape(),
                                           outputElement);
      input = hip::CastOp::create(rewriter, loc, context, input, init,
                                  rewriter.getI64IntegerAttr(1))
                  ->getResult(0);
    }
    Value init = tensor::EmptyOp::create(rewriter, loc, result.getShape(),
                                         outputElement);
    rewriter.replaceOpWithNewOp<hip::MiopenSoftmaxOp>(op, context, input, init);
    return success();
  }
};
class SoftmaxIntLowering : public OpConversionPattern<Torch::AtenSoftmaxIntOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenSoftmaxIntOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getSelf().size() != 1)
      return rewriter.notifyMatchFailure(op, "requires a tensor input");
    Value input = adaptor.getSelf().front();
    auto source = dyn_cast<RankedTensorType>(input.getType());
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    int64_t axis;
    if (!source || !result || !source.hasStaticShape() ||
        source.getRank() == 0 || source.getShape() != result.getShape() ||
        !matchPattern(op.getDim(), Torch::m_TorchConstantInt(&axis)))
      return rewriter.notifyMatchFailure(op, "requires static shape and axis");
    axis = Torch::toPositiveDim(axis, source.getRank());
    if (axis != source.getRank() - 1)
      return rewriter.notifyMatchFailure(op,
                                         "requires the last softmax dimension");
    Type inElement = source.getElementType();
    Type outElement = result.getElementType();
    if (isa<Torch::NoneType>(op.getDtype().getType())) {
      if (inElement != outElement)
        return rewriter.notifyMatchFailure(op,
                                           "default dtype must match input");
    } else {
      int64_t dtype;
      if (!matchPattern(op.getDtype(), Torch::m_TorchConstantInt(&dtype)) ||
          dtype !=
              static_cast<int64_t>(Torch::getScalarTypeForType(outElement)))
        return rewriter.notifyMatchFailure(op, "dtype must match result");
    }
    if ((!inElement.isF16() && !inElement.isBF16() && !inElement.isF32()) ||
        (!outElement.isF16() && !outElement.isBF16() && !outElement.isF32()) ||
        (inElement != outElement &&
         !(outElement.isF32() && (inElement.isF16() || inElement.isBF16()))))
      return rewriter.notifyMatchFailure(
          op, "unsupported softmax dtype conversion");
    auto function = op->getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return rewriter.notifyMatchFailure(op, "requires a leading HIP context");
    Value context = function.getArgument(0);
    Location loc = op.getLoc();
    if (inElement != outElement) {
      Value init =
          tensor::EmptyOp::create(rewriter, loc, result.getShape(), outElement);
      input = hip::CastOp::create(rewriter, loc, context, input, init,
                                  rewriter.getI64IntegerAttr(1))
                  ->getResult(0);
    }
    Value init =
        tensor::EmptyOp::create(rewriter, loc, result.getShape(), outElement);
    rewriter.replaceOpWithNewOp<hip::MiopenSoftmaxOp>(op, context, input, init);
    return success();
  }
};
class CumsumLowering : public OpConversionPattern<Torch::AtenCumsumOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenCumsumOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getSelf().size() != 1)
      return rewriter.notifyMatchFailure(op, "requires one tensor input");
    Value input = adaptor.getSelf().front();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    int64_t axis;
    if (!inputType || !resultType || !inputType.hasStaticShape() ||
        inputType.getRank() == 0 || inputType.getRank() > 4 ||
        inputType.getShape() != resultType.getShape() ||
        !llvm::all_of(inputType.getShape(), [](int64_t d) { return d > 0; }) ||
        !matchPattern(op.getDim(), Torch::m_TorchConstantInt(&axis)))
      return rewriter.notifyMatchFailure(
          op, "requires equal static shapes and a constant axis");

    if (axis < 0)
      axis += inputType.getRank();
    if (axis < 0 || axis >= inputType.getRank())
      return rewriter.notifyMatchFailure(op, "scan axis is out of range");
    auto source = inputType.getElementType();
    auto target = resultType.getElementType();
    const bool promoteBool = source.isSignlessInteger(1) && target.isF32();
    if (!(source == target &&
          (target.isF32() || target.isSignlessInteger(64))) &&
        !promoteBool)
      return rewriter.notifyMatchFailure(
          op, "unsupported scan input and output types");
    if (!adaptor.getDtype().empty()) {
      int64_t dtype;
      if (!matchPattern(op.getDtype(), Torch::m_TorchConstantInt(&dtype)) ||
          dtype != static_cast<int64_t>(Torch::getScalarTypeForType(target)))
        return rewriter.notifyMatchFailure(
            op, "scan dtype must match the result type");
    } else if (promoteBool) {
      return rewriter.notifyMatchFailure(
          op, "Boolean-to-FP32 scan requires an explicit dtype");
    }

    auto function = op->getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return rewriter.notifyMatchFailure(op, "requires a leading HIP context");

    Location loc = op.getLoc();
    Value context = function.getArgument(0);
    auto shape = resultType.getShape();
    if (promoteBool) {
      auto scalarType = RankedTensorType::get({}, target);
      auto constant = [&](float number) -> Value {
        return hip::ConstantOp::create(
                   rewriter, loc, scalarType,
                   DenseElementsAttr::get(scalarType,
                                          rewriter.getF32FloatAttr(number)))
            ->getResult(0);
      };
      Value converted = tensor::EmptyOp::create(rewriter, loc, shape, target);
      input = hip::WhereOp::create(rewriter, loc, context, input,
                                   constant(1.0f), constant(0.0f), converted)
                  ->getResult(0);
    }
    auto axisType = RankedTensorType::get({}, rewriter.getI64Type());
    auto axisAttr = DenseIntElementsAttr::get(axisType, APInt(64, axis));
    Value axisValue =
        arith::ConstantOp::create(rewriter, loc, axisType, axisAttr);
    Value init = tensor::EmptyOp::create(rewriter, loc, shape, target);
    auto zero = rewriter.getI64IntegerAttr(0);
    auto sum = hip::CumSumOp::create(rewriter, loc, context, input, axisValue,
                                     init, zero, zero);
    rewriter.replaceOp(op, sum->getResult(0));
    return success();
  }
};

} // namespace

namespace mlir::hip::pytorch {

void populateReductionPatterns(RewritePatternSet &patterns,
                               const TypeConverter &converter) {
  patterns.add<
      ConstantVarianceLowering<Torch::AtenVarCorrectionOp, false>,
      ConstantVarianceLowering<Torch::AtenVarMeanCorrectionOp, true>,
      L2NormLowering<Torch::AtenNormScalarOp>,
      L2NormLowering<Torch::AtenNormScalarOptDimOp>,
      L2NormLowering<Torch::AtenLinalgVectorNormOp>,
      L2NormLowering<Torch::AtenLinalgNormOp>,
      AllLowering<Torch::AtenAllOp, true>,
      AllLowering<Torch::AtenAllDimOp, false>,
      AxisExtremaLowering<Torch::AtenAmaxOp, hip::ReduceMaxOp>,
      AxisExtremaLowering<Torch::AtenAminOp, hip::ReduceMinOp>,
      StaticReductionLowering<Torch::AtenMeanDimOp, hip::ReduceMeanOp>,
      StaticReductionLowering<Torch::AtenSumDimIntListOp, hip::ReduceSumOp>,
      StaticReductionLowering<Torch::AtenProdDimIntOp, hip::ReduceProdOp>,
      MaxAllLowering<Torch::AtenMaxOp, hip::ReduceMaxOp>,
      MaxAllLowering<Torch::AtenMinOp, hip::ReduceMinOp>,
      MaxDimLowering<Torch::AtenMaxDimOp, false>,
      MaxDimLowering<Torch::AtenMinDimOp, true>, ArgmaxLowering,
      SoftmaxLowering, SoftmaxIntLowering, CumsumLowering>(
      converter, patterns.getContext());
}

} // namespace mlir::hip::pytorch
