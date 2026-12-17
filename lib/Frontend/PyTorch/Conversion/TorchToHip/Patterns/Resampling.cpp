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

#include <cmath>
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
    bool scaleTwo = false;
    if constexpr (std::is_same_v<TorchOp, Torch::AtenUpsampleBilinear2dOp>) {
      convertedInput = adaptor.getSelf();
      if (!isa<Torch::NoneType>(op.getScalesH().getType()) ||
          !isa<Torch::NoneType>(op.getScalesW().getType()))
        return rewriter.notifyMatchFailure(op,
                                           "requires size-based interpolation");
    } else {
      convertedInput = adaptor.getInput();
      if (!isa<Torch::NoneType>(op.getScaleFactors().getType())) {
        auto list = op.getScaleFactors()
                        .template getDefiningOp<Torch::PrimListConstructOp>();
        if (!list || list->getNumOperands() != 2)
          return rewriter.notifyMatchFailure(op,
                                             "requires two constant scales");
        double h, w;
        if (!matchPattern(list->getOperand(0),
                          Torch::m_TorchConstantFloat(&h)) ||
            !matchPattern(list->getOperand(1),
                          Torch::m_TorchConstantFloat(&w)) ||
            h != 2.0 || w != 2.0 ||
            !isa<Torch::NoneType>(op.getOutputSize().getType()))
          return rewriter.notifyMatchFailure(op,
                                             "requires scale factors of two");
        scaleTwo = true;
      }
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
    if ((!scaleTwo && (!matchPattern(op.getOutputSize(),
                                     Torch::m_TorchListOfConstantInts(size)) ||
                       size != result.getShape().drop_front(2))) ||
        (scaleTwo && (result.getDimSize(2) != 2 * source.getDimSize(2) ||
                      result.getDimSize(3) != 2 * source.getDimSize(3))) ||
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

LogicalResult lowerLinear1d(Operation *op, Value input, Value outputSize,
                            RankedTensorType result, bool align,
                            ConversionPatternRewriter &rewriter) {
  auto source = dyn_cast<RankedTensorType>(input.getType());
  SmallVector<int64_t> size;
  if (!isResizeTensor(source, 3) || !isResizeTensor(result, 3) ||
      source.getShape().take_front(2) != result.getShape().take_front(2) ||
      source.getElementType() != result.getElementType() ||
      (!source.getElementType().isF32() && !source.getElementType().isF16()) ||
      !matchPattern(outputSize, Torch::m_TorchListOfConstantInts(size)) ||
      size != result.getShape().drop_front(2))
    return rewriter.notifyMatchFailure(
        op, "requires matching static NCW tensors and an explicit size");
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
      ArrayAttr{});
  rewriter.replaceOp(op, resize.getResultTensors());
  return success();
}

// The 2x nearest scale maps each output coordinate to floor(index / 2).
class NearestScaleTwoLowering
    : public OpConversionPattern<Torch::Aten__InterpolateSizeListScaleListOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::Aten__InterpolateSizeListScaleListOp op,
                  OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto mode = op.getMode().getDefiningOp<Torch::ConstantStrOp>();
    auto list = op.getScaleFactor().getDefiningOp<Torch::PrimListConstructOp>();
    bool antialias;
    double h, w;
    if (!mode || mode.getValue() != "nearest" || !list ||
        list->getNumOperands() != 2 ||
        !matchPattern(list->getOperand(0), Torch::m_TorchConstantFloat(&h)) ||
        !matchPattern(list->getOperand(1), Torch::m_TorchConstantFloat(&w)) ||
        h != 2.0 || w != 2.0 || !isa<Torch::NoneType>(op.getSize().getType()) ||
        !isa<Torch::NoneType>(op.getAlignCorners().getType()) ||
        !isa<Torch::NoneType>(op.getRecomputeScaleFactor().getType()) ||
        !matchPattern(op.getAntialias(),
                      Torch::m_TorchConstantBool(&antialias)) ||
        antialias || adaptor.getInput().size() != 1)
      return rewriter.notifyMatchFailure(
          op, "requires nearest interpolation with constant 2x scales");
    Value input = adaptor.getInput().front();
    auto source = dyn_cast<RankedTensorType>(input.getType());
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!isResizeTensor(source, 4) || !isResizeTensor(result, 4) ||
        source.getShape().take_front(2) != result.getShape().take_front(2) ||
        source.getElementType() != result.getElementType() ||
        (!source.getElementType().isF16() && !source.getElementType().isF32() &&
         !source.getElementType().isBF16()) ||
        result.getDimSize(2) != 2 * source.getDimSize(2) ||
        result.getDimSize(3) != 2 * source.getDimSize(3))
      return rewriter.notifyMatchFailure(
          op, "requires matching static NCHW tensors and doubled spatial "
              "dimensions");
    auto function = op->getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return failure();
    Location loc = op.getLoc();
    Value init = tensor::EmptyOp::create(rewriter, loc, result.getShape(),
                                         result.getElementType());
    auto resize = hip::ResizeOp::create(
        rewriter, loc, TypeRange{result}, function.getArgument(0), input,
        ValueRange{}, init, rewriter.getI64IntegerAttr(0),
        rewriter.getI64IntegerAttr(1), rewriter.getI64IntegerAttr(2),
        ArrayAttr{});
    rewriter.replaceOp(op, resize.getResultTensors());
    return success();
  }
};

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
        op, adaptor.getInput().front(), op.getSize(),
        getTypeConverter()->convertType<RankedTensorType>(op.getResult()),
        align, rewriter);
  }
};

class Linear1dOperatorLowering : public OpConversionPattern<Torch::OperatorOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::OperatorOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if ((!hip::pytorch::isAtenOperator(op, "aten.upsample_linear1d") &&
         !hip::pytorch::isAtenOperator(op, "aten.upsample_linear1d.vec")) ||
        op->getNumOperands() != 4 || op->getNumResults() != 1 ||
        op->getNumRegions() != 0)
      return failure();
    bool align;
    if (!matchPattern(op->getOperand(2), Torch::m_TorchConstantBool(&align)) ||
        !isa<Torch::NoneType>(op->getOperand(3).getType()))
      return rewriter.notifyMatchFailure(
          op, "requires size-based 1-D linear interpolation");
    ValueRange input = adaptor.getODSOperands(0).front();
    if (input.size() != 1)
      return failure();
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op->getResult(0));
    return lowerLinear1d(op, input.front(), op->getOperand(1), result, align,
                         rewriter);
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
               NearestScaleTwoLowering, LinearInterpolationLowering,
               Linear1dOperatorLowering, LiteralGridSampler>(
      converter, patterns.getContext());
}
