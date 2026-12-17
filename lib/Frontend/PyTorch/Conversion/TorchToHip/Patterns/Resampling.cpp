/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Patterns.h"

#include "hip/Conversion/HipConversionUtils.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"

#include <cmath>
#include <optional>
#include <type_traits>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

bool isResizeTensor(RankedTensorType type, int64_t rank) {
  constexpr int64_t maxExactF32Coordinate = 1 << 24;
  return type && type.getRank() == rank &&
         llvm::all_of(type.getShape(), [maxExactF32Coordinate](int64_t extent) {
           return extent > 0 && extent <= maxExactF32Coordinate;
         });
}

template <typename TorchOp>
class BilinearLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ValueRange convertedInput;
    if constexpr (std::is_same_v<TorchOp, Torch::AtenUpsampleBilinear2dOp>) {
      convertedInput = adaptor.getSelf();
      if (!isa<Torch::NoneType>(op.getScalesH().getType()) ||
          !isa<Torch::NoneType>(op.getScalesW().getType()))
        return rewriter.notifyMatchFailure(op,
                                           "requires size-based interpolation");
    } else {
      convertedInput = adaptor.getInput();
      if (!isa<Torch::NoneType>(op.getScaleFactors().getType()))
        return rewriter.notifyMatchFailure(op,
                                           "requires size-based interpolation");
    }

    if (convertedInput.size() != 1)
      return failure();
    Value input = convertedInput.front();
    auto source = dyn_cast<RankedTensorType>(input.getType());
    auto result =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (!isResizeTensor(source, 4) || !isResizeTensor(result, 4) ||
        source.getShape().take_front(2) != result.getShape().take_front(2))
      return rewriter.notifyMatchFailure(op, "requires static NCHW tensors");
    Type element = source.getElementType();
    if ((!element.isF16() && !element.isF32()) ||
        element != result.getElementType())
      return rewriter.notifyMatchFailure(op, "requires matching FP16 or FP32");

    SmallVector<int64_t> size;
    bool alignCorners;
    if (!matchPattern(op.getOutputSize(),
                      Torch::m_TorchListOfConstantInts(size)) ||
        size != result.getShape().drop_front(2) ||
        !matchPattern(op.getAlignCorners(),
                      Torch::m_TorchConstantBool(&alignCorners)))
      return rewriter.notifyMatchFailure(
          op, "requires constant size and alignment");

    auto function = op->template getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return rewriter.notifyMatchFailure(op, "requires a leading HIP context");

    Location loc = op.getLoc();
    auto init =
        tensor::EmptyOp::create(rewriter, loc, result.getShape(), element);
    auto resize = hip::ResizeOp::create(
        rewriter, loc, TypeRange{result}, function.getArgument(0), input,
        ValueRange{}, init, rewriter.getI64IntegerAttr(1),
        rewriter.getI64IntegerAttr(alignCorners ? 2 : 0),
        rewriter.getI64IntegerAttr(0), ArrayAttr{});
    rewriter.replaceOp(op, resize.getResultTensors());
    return success();
  }
};

// PyTorch samples with 1 / scale when align_corners is false and the scale is
// positive; the kernel samples with the extent ratio unless `scales` is
// supplied. `scales` covers the trailing axes; an axis without a positive scale
// uses the extent ratio. When every trailing axis keeps its extent the resize
// is a copy on the GPU and gets none.
ArrayAttr resizeScales(RankedTensorType source, RankedTensorType result,
                       ArrayRef<std::optional<double>> scales, bool align,
                       Builder &builder) {
  int64_t rank = source.getRank();
  int64_t leading = rank - static_cast<int64_t>(scales.size());
  bool anyScale = llvm::any_of(
      scales, [](std::optional<double> s) { return s && *s > 0.0; });
  bool anyExtentChange = false;
  for (int64_t axis = leading; axis < rank; ++axis)
    anyExtentChange |= source.getDimSize(axis) != result.getDimSize(axis);
  if (align || !anyScale || !anyExtentChange)
    return {};
  SmallVector<double> values(leading, 1.0);
  for (auto [offset, scale] : llvm::enumerate(scales)) {
    int64_t axis = leading + offset;
    values.push_back(scale && *scale > 0.0
                         ? *scale
                         : static_cast<double>(result.getDimSize(axis)) /
                               static_cast<double>(source.getDimSize(axis)));
  }
  if (!hip::resizeScalesDifferFromExtents(source, result, values))
    return {};
  return builder.getF64ArrayAttr(values);
}

// `outputSize` is null when the extent comes from `scale`.
LogicalResult lowerLinear1d(Operation *op, Value input, Value outputSize,
                            std::optional<double> scale,
                            RankedTensorType result, bool align,
                            ConversionPatternRewriter &rewriter) {
  auto source = dyn_cast<RankedTensorType>(input.getType());
  bool validExtent = false;
  if (isResizeTensor(source, 3) && isResizeTensor(result, 3)) {
    if (outputSize) {
      SmallVector<int64_t> size;
      validExtent =
          matchPattern(outputSize, Torch::m_TorchListOfConstantInts(size)) &&
          size == result.getShape().drop_front(2);
    } else {
      validExtent =
          scale &&
          static_cast<double>(result.getDimSize(2)) ==
              std::floor(static_cast<double>(source.getDimSize(2)) * *scale);
    }
  }
  if (!validExtent ||
      source.getShape().take_front(2) != result.getShape().take_front(2) ||
      source.getElementType() != result.getElementType() ||
      !isa<Float16Type, BFloat16Type, Float32Type, Float64Type>(
          source.getElementType()))
    return rewriter.notifyMatchFailure(
        op, "requires matching static NCW float tensors and a size or "
            "scale-derived extent");
  auto function = op->getParentOfType<func::FuncOp>();
  if (!function || function.getNumArguments() == 0 ||
      !isa<hip::ContextType>(function.getArgument(0).getType()))
    return failure();
  Location loc = op->getLoc();
  auto init = tensor::EmptyOp::create(rewriter, loc, result.getShape(),
                                      result.getElementType());
  auto resize = hip::ResizeOp::create(
      rewriter, loc, TypeRange{result}, function.getArgument(0), input,
      ValueRange{}, init, rewriter.getI64IntegerAttr(1),
      rewriter.getI64IntegerAttr(align ? 2 : 0), rewriter.getI64IntegerAttr(0),
      resizeScales(source, result, {scale}, align, rewriter));
  rewriter.replaceOp(op, resize.getResultTensors());
  return success();
}

class LinearInterpolationLowering
    : public OpConversionPattern<Torch::Aten__InterpolateSizeListScaleListOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::Aten__InterpolateSizeListScaleListOp op,
                  OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto mode = op.getMode().getDefiningOp<Torch::ConstantStrOp>();
    bool align, antialias;
    if (!mode || mode.getValue() != "linear" ||
        !isa<Torch::NoneType>(op.getScaleFactor().getType()) ||
        !isa<Torch::NoneType>(op.getRecomputeScaleFactor().getType()) ||
        !matchPattern(op.getAlignCorners(),
                      Torch::m_TorchConstantBool(&align)) ||
        !matchPattern(op.getAntialias(),
                      Torch::m_TorchConstantBool(&antialias)) ||
        antialias || adaptor.getInput().size() != 1)
      return rewriter.notifyMatchFailure(
          op, "requires size-based 1-D linear interpolation");

    return lowerLinear1d(
        op, adaptor.getInput().front(), op.getSize(), std::nullopt,
        getTypeConverter()->convertType<RankedTensorType>(op.getResult()),
        align, rewriter);
  }
};

class Linear1dOperatorLowering : public OpConversionPattern<Torch::OperatorOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::OperatorOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    bool vec =
        hip::pytorch::matchAtenOperator(op, "aten.upsample_linear1d.vec", 4, 1);
    if (!vec &&
        !hip::pytorch::matchAtenOperator(op, "aten.upsample_linear1d", 4, 1))
      return failure();
    bool align;
    if (!matchPattern(op->getOperand(2), Torch::m_TorchConstantBool(&align)))
      return rewriter.notifyMatchFailure(op,
                                         "requires a constant align_corners");
    Value size = op->getOperand(1);
    Value scaleOperand = op->getOperand(3);
    bool hasSize = !isa<Torch::NoneType>(size.getType());
    bool hasScale = !isa<Torch::NoneType>(scaleOperand.getType());
    std::optional<double> scale;
    if (vec) {
      if (hasSize == hasScale)
        return rewriter.notifyMatchFailure(
            op, "requires exactly one of output_size and scale_factors");
      if (hasScale) {
        SmallVector<double> factors;
        if (!matchPattern(scaleOperand,
                          Torch::m_TorchListOfConstantFloats(factors)) ||
            factors.size() != 1)
          return rewriter.notifyMatchFailure(
              op, "requires one constant scale factor");
        scale = factors.front();
        size = Value();
      }
    } else if (hasScale) {
      double value;
      if (!matchPattern(scaleOperand, Torch::m_TorchConstantFloat(&value)))
        return rewriter.notifyMatchFailure(op, "requires a constant scale");
      scale = value;
    }
    ValueRange input = adaptor.getODSOperands(0).front();
    if (input.size() != 1)
      return failure();
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op->getResult(0));
    return lowerLinear1d(op, input.front(), size, scale, result, align,
                         rewriter);
  }
};

class BicubicOperatorLowering : public OpConversionPattern<Torch::OperatorOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::OperatorOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    bool vec = hip::pytorch::matchAtenOperator(
        op, "aten.upsample_bicubic2d.vec", 4, 1);
    if (!vec &&
        !hip::pytorch::matchAtenOperator(op, "aten.upsample_bicubic2d", 5, 1))
      return failure();
    bool align;
    if (!matchPattern(op->getOperand(2), Torch::m_TorchConstantBool(&align)))
      return rewriter.notifyMatchFailure(op,
                                         "requires a constant align_corners");
    Value size = op->getOperand(1);
    bool hasSize = !isa<Torch::NoneType>(size.getType());
    std::optional<double> scaleH, scaleW;
    if (vec) {
      Value factorsOperand = op->getOperand(3);
      bool hasFactors = !isa<Torch::NoneType>(factorsOperand.getType());
      if (hasSize == hasFactors)
        return rewriter.notifyMatchFailure(
            op, "requires exactly one of output_size and scale_factors");
      if (hasFactors) {
        SmallVector<double> factors;
        if (!matchPattern(factorsOperand,
                          Torch::m_TorchListOfConstantFloats(factors)) ||
            factors.size() != 2)
          return rewriter.notifyMatchFailure(
              op, "requires two constant scale factors");
        scaleH = factors[0];
        scaleW = factors[1];
        size = Value();
      }
    } else {
      for (auto [index, scale] :
           {std::pair<unsigned, std::optional<double> *>{3, &scaleH},
            std::pair<unsigned, std::optional<double> *>{4, &scaleW}}) {
        Value operand = op->getOperand(index);
        if (isa<Torch::NoneType>(operand.getType()))
          continue;
        double value;
        if (!matchPattern(operand, Torch::m_TorchConstantFloat(&value)))
          return rewriter.notifyMatchFailure(op, "requires constant scales");
        *scale = value;
      }
      if (!hasSize)
        size = Value();
    }
    ValueRange input = adaptor.getODSOperands(0).front();
    if (input.size() != 1)
      return failure();
    auto source = dyn_cast<RankedTensorType>(input.front().getType());
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op->getResult(0));
    bool validExtent = false;
    if (isResizeTensor(source, 4) && isResizeTensor(result, 4)) {
      if (size) {
        SmallVector<int64_t> sizes;
        validExtent =
            matchPattern(size, Torch::m_TorchListOfConstantInts(sizes)) &&
            sizes == result.getShape().drop_front(2);
      } else {
        validExtent = scaleH && scaleW;
        for (auto [axis, scale] :
             {std::pair<int64_t, std::optional<double>>{2, scaleH},
              std::pair<int64_t, std::optional<double>>{3, scaleW}})
          validExtent =
              validExtent &&
              static_cast<double>(result.getDimSize(axis)) ==
                  std::floor(static_cast<double>(source.getDimSize(axis)) *
                             *scale);
      }
    }
    if (!validExtent ||
        source.getShape().take_front(2) != result.getShape().take_front(2) ||
        source.getElementType() != result.getElementType() ||
        !isa<Float16Type, BFloat16Type, Float32Type, Float64Type>(
            source.getElementType()))
      return rewriter.notifyMatchFailure(
          op, "requires matching static NCHW float tensors and a size or "
              "scale-derived extent");
    auto function = op->getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return rewriter.notifyMatchFailure(op, "requires a leading HIP context");
    Location loc = op->getLoc();
    auto init = tensor::EmptyOp::create(rewriter, loc, result.getShape(),
                                        result.getElementType());
    auto resize = hip::ResizeOp::create(
        rewriter, loc, TypeRange{result}, function.getArgument(0),
        input.front(), ValueRange{}, init, rewriter.getI64IntegerAttr(2),
        rewriter.getI64IntegerAttr(align ? 2 : 0),
        rewriter.getI64IntegerAttr(0),
        resizeScales(source, result, {scaleH, scaleW}, align, rewriter));
    rewriter.replaceOp(op, resize.getResultTensors());
    return success();
  }
};

class LiteralGridSampler
    : public OpConversionPattern<Torch::AtenGridSamplerOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenGridSamplerOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    int64_t mode, padding;
    bool align;
    if (!matchPattern(op.getInterpolationMode(),
                      Torch::m_TorchConstantInt(&mode)) ||
        mode != 1 ||
        !matchPattern(op.getPaddingMode(),
                      Torch::m_TorchConstantInt(&padding)) ||
        padding != 0 ||
        !matchPattern(op.getAlignCorners(), Torch::m_TorchConstantBool(&align)))
      return rewriter.notifyMatchFailure(
          op, "requires nearest sampling and zero padding");

    Value input = adaptor.getInput();
    Value grid = adaptor.getGrid();
    auto source = dyn_cast<RankedTensorType>(input.getType());
    auto gridType = dyn_cast<RankedTensorType>(grid.getType());
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!isResizeTensor(source, 4) || !isResizeTensor(gridType, 4) ||
        !isResizeTensor(result, 4) || !source.getElementType().isF32() ||
        !gridType.getElementType().isF32() ||
        !result.getElementType().isF32() ||
        source.getDimSize(0) != gridType.getDimSize(0) ||
        gridType.getDimSize(3) != 2 ||
        result.getShape().take_front(2) != source.getShape().take_front(2) ||
        result.getShape().drop_front(2) != gridType.getShape().slice(1, 2) ||
        (!align && (source.getDimSize(2) == 1 || source.getDimSize(3) == 1)))
      return rewriter.notifyMatchFailure(
          op, "requires static FP32 NCHW tensors with supported extents");

    auto literal = op.getGrid().getDefiningOp<Torch::ValueTensorLiteralOp>();
    auto values = literal ? dyn_cast<DenseFPElementsAttr>(literal.getValue())
                          : DenseFPElementsAttr();
    if (!values || values.getType() != gridType ||
        llvm::any_of(values.getValues<APFloat>(),
                     [](const APFloat &coordinate) {
                       return !coordinate.isFinite() ||
                              std::abs(coordinate.convertToFloat()) > 1.0f;
                     }))
      return rewriter.notifyMatchFailure(
          op, "requires finite literal grid coordinates in [-1, 1]");

    auto function = op->getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return failure();
    Location loc = op.getLoc();
    Value init = tensor::EmptyOp::create(rewriter, loc, result.getShape(),
                                         rewriter.getF32Type());
    auto sampled = hip::GridSampleOp::create(
        rewriter, loc, function.getArgument(0), input, grid, init,
        rewriter.getI64IntegerAttr(0), rewriter.getI64IntegerAttr(0),
        rewriter.getI64IntegerAttr(align));
    rewriter.replaceOp(op, sampled->getResults());
    return success();
  }
};

} // namespace

void hip::pytorch::populateResamplingPatterns(RewritePatternSet &patterns,
                                              const TypeConverter &converter) {
  patterns.add<BilinearLowering<Torch::AtenUpsampleBilinear2dOp>,
               BilinearLowering<Torch::AtenUpsampleBilinear2dVecOp>,
               LinearInterpolationLowering, Linear1dOperatorLowering,
               BicubicOperatorLowering, LiteralGridSampler>(
      converter, patterns.getContext());
}
