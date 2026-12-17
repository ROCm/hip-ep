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
#include <type_traits>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

template <typename TorchOp, int64_t Rank>
class MatmulLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto function = op->template getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return op.emitOpError("requires a leading HIP context argument");

    Value lhs = adaptor.getSelf();
    Value rhs;
    if constexpr (std::is_same_v<TorchOp, Torch::AtenMatmulOp>)
      rhs = adaptor.getOther();
    else
      rhs = adaptor.getMat2();
    auto lhsType = dyn_cast<RankedTensorType>(lhs.getType());
    auto rhsType = dyn_cast<RankedTensorType>(rhs.getType());
    auto resultType =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (!isSupportedShape(lhsType) || !isSupportedShape(rhsType) ||
        !isSupportedShape(resultType))
      return op.emitOpError("requires positive static rank-")
             << Rank << " tensors";

    Type element = lhsType.getElementType();
    if ((!element.isF16() && !element.isF32()) ||
        rhsType.getElementType() != element ||
        resultType.getElementType() != element)
      return op.emitOpError("requires matching FP16 or FP32 tensor types");

    if (lhsType.getDimSize(Rank - 1) != rhsType.getDimSize(Rank - 2) ||
        resultType.getDimSize(Rank - 2) != lhsType.getDimSize(Rank - 2) ||
        resultType.getDimSize(Rank - 1) != rhsType.getDimSize(Rank - 1) ||
        lhsType.getShape().drop_back(2) != rhsType.getShape().drop_back(2) ||
        resultType.getShape().drop_back(2) != lhsType.getShape().drop_back(2))
      return op.emitOpError("has incompatible matrix or batch dimensions");

    Value init = tensor::EmptyOp::create(rewriter, op.getLoc(),
                                         resultType.getShape(), element);
    SmallVector<Value> operands{function.getArgument(0), lhs, rhs, init};
    SmallVector<NamedAttribute> attrs{
        rewriter.getNamedAttr("transA", rewriter.getI64IntegerAttr(0)),
        rewriter.getNamedAttr("transB", rewriter.getI64IntegerAttr(0))};
    auto matmul = hip::MatmulOp::create(rewriter, op.getLoc(), operands, attrs);
    rewriter.replaceOp(op, matmul.getResult(0));
    return success();
  }

  static bool isSupportedShape(RankedTensorType type) {
    return type && type.getRank() == Rank && type.hasStaticShape() &&
           llvm::all_of(type.getShape(), [](int64_t dim) { return dim > 0; });
  }
};

class LinearLowering : public OpConversionPattern<Torch::AtenLinearOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenLinearOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getInput().size() != 1 || adaptor.getWeight().size() != 1 ||
        adaptor.getBias().size() > 1)
      return rewriter.notifyMatchFailure(op,
                                         "requires tensors and optional bias");
    Value input = adaptor.getInput().front();
    Value weight = adaptor.getWeight().front();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto weightType = dyn_cast<RankedTensorType>(weight.getType());
    auto outputType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!inputType || !weightType || !outputType || inputType.getRank() != 2 ||
        weightType.getRank() != 2 || outputType.getRank() != 2 ||
        !inputType.hasStaticShape() || !weightType.hasStaticShape() ||
        !outputType.hasStaticShape() ||
        !llvm::all_of(inputType.getShape(),
                      [](int64_t dim) { return dim > 0; }) ||
        !llvm::all_of(weightType.getShape(),
                      [](int64_t dim) { return dim > 0; }))
      return rewriter.notifyMatchFailure(
          op, "requires positive static rank-two tensors");
    Type element = inputType.getElementType();
    if ((!element.isF16() && !element.isF32()) ||
        weightType.getElementType() != element ||
        outputType.getElementType() != element ||
        inputType.getDimSize(1) != weightType.getDimSize(1) ||
        outputType.getDimSize(0) != inputType.getDimSize(0) ||
        outputType.getDimSize(1) != weightType.getDimSize(0))
      return rewriter.notifyMatchFailure(op,
                                         "incompatible linear shapes or dtype");
    auto function = op->getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return rewriter.notifyMatchFailure(op, "requires leading HIP context");
    SmallVector<Value> operands{function.getArgument(0), input, weight};
    if (!adaptor.getBias().empty()) {
      Value bias = adaptor.getBias().front();
      auto biasType = dyn_cast<RankedTensorType>(bias.getType());
      if (!biasType || biasType.getRank() != 1 || !biasType.hasStaticShape() ||
          biasType.getDimSize(0) != weightType.getDimSize(0) ||
          biasType.getElementType() != element)
        return rewriter.notifyMatchFailure(
            op, "bias must match the output features");
      operands.push_back(bias);
    }
    operands.push_back(tensor::EmptyOp::create(rewriter, op.getLoc(),
                                               outputType.getShape(), element));
    SmallVector<NamedAttribute> attrs{
        rewriter.getNamedAttr("alpha", rewriter.getF32FloatAttr(1.0f)),
        rewriter.getNamedAttr("beta", rewriter.getF32FloatAttr(1.0f)),
        rewriter.getNamedAttr("transA", rewriter.getI64IntegerAttr(0)),
        rewriter.getNamedAttr("transB", rewriter.getI64IntegerAttr(1))};
    auto result = hip::GemmOp::create(rewriter, op.getLoc(), operands, attrs);
    rewriter.replaceOp(op, result.getResult(0));
    return success();
  }
};
} // namespace

void hip::pytorch::populateMatmulPatterns(RewritePatternSet &patterns,
                                          const TypeConverter &converter) {
  patterns.add<LinearLowering, MatmulLowering<Torch::AtenMmOp, 2>,
               MatmulLowering<Torch::AtenBmmOp, 3>,
               MatmulLowering<Torch::AtenMatmulOp, 2>,
               MatmulLowering<Torch::AtenMatmulOp, 3>>(converter,
                                                       patterns.getContext());
}
