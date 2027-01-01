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
#include <cmath>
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
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();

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
      return rewriter.notifyMatchFailure(
          op, "requires tensors of the pattern's rank "
              "without empty dimensions");

    Type element = lhsType.getElementType();
    if ((!element.isF16() && !element.isF32()) ||
        rhsType.getElementType() != element ||
        resultType.getElementType() != element)
      return rewriter.notifyMatchFailure(
          op, "requires matching FP16 or FP32 tensor types");

    const bool isStatic = lhsType.hasStaticShape() &&
                          rhsType.hasStaticShape() &&
                          resultType.hasStaticShape();
    if (isStatic) {
      if (lhsType.getDimSize(Rank - 1) != rhsType.getDimSize(Rank - 2) ||
          resultType.getDimSize(Rank - 2) != lhsType.getDimSize(Rank - 2) ||
          resultType.getDimSize(Rank - 1) != rhsType.getDimSize(Rank - 1) ||
          lhsType.getShape().drop_back(2) != rhsType.getShape().drop_back(2) ||
          resultType.getShape().drop_back(2) != lhsType.getShape().drop_back(2))
        return rewriter.notifyMatchFailure(
            op, "has incompatible matrix or batch dimensions");
    } else {
      // A dynamic extent is compatible when it is proven equal to the extent
      // it must match, so the matrix product never reads past an operand.
      auto same = [&](int64_t lhsDim, int64_t rhsDim) {
        if (!lhsType.isDynamicDim(lhsDim) && !rhsType.isDynamicDim(rhsDim))
          return lhsType.getDimSize(lhsDim) == rhsType.getDimSize(rhsDim);
        FailureOr<bool> equal =
            hip::pytorch::proveDimsEqual(lhs, lhsDim, rhs, rhsDim);
        return succeeded(equal) && *equal;
      };
      bool compatible = same(Rank - 1, Rank - 2);
      for (int64_t batch : llvm::seq<int64_t>(0, Rank - 2))
        compatible = compatible && same(batch, batch);
      if (!compatible)
        return rewriter.notifyMatchFailure(
            op, "cannot prove equal contraction or batch dimensions");
    }

    Value init;
    if (isStatic) {
      init = tensor::EmptyOp::create(rewriter, op.getLoc(),
                                     resultType.getShape(), element);
    } else {
      FailureOr<Value> empty = hip::createMatmulEmptyTensor(
          rewriter, op.getLoc(), resultType, lhs, rhs, 0, 0);
      if (failed(empty))
        return rewriter.notifyMatchFailure(
            op, "cannot size the dynamic matmul result");
      init = *empty;
    }
    SmallVector<Value> operands{*ctxOrFailure, lhs, rhs, init};
    SmallVector<NamedAttribute> attrs{
        rewriter.getNamedAttr("transA", rewriter.getI64IntegerAttr(0)),
        rewriter.getNamedAttr("transB", rewriter.getI64IntegerAttr(0))};
    auto matmul = hip::MatmulOp::create(rewriter, op.getLoc(), operands, attrs);
    rewriter.replaceOp(op, matmul.getResult(0));
    return success();
  }

  static bool isSupportedShape(RankedTensorType type) {
    return type && type.getRank() == Rank &&
           llvm::all_of(type.getShape(), [](int64_t dim) {
             return dim > 0 || ShapedType::isDynamic(dim);
           });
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
    // The leading dimensions of an input of rank above two are one batch of
    // rows: they collapse into the row dimension of a single GEMM (the bias is
    // its beta term, so it is one kernel) and expand back. Both reshapes are
    // views of contiguous memory, so neither launches a kernel nor copies.
    if (!inputType || !weightType || !outputType || inputType.getRank() < 2 ||
        weightType.getRank() != 2 ||
        outputType.getRank() != inputType.getRank() ||
        !weightType.hasStaticShape() ||
        inputType.isDynamicDim(inputType.getRank() - 1) ||
        outputType.isDynamicDim(outputType.getRank() - 1) ||
        !llvm::all_of(inputType.getShape(),
                      [](int64_t dim) {
                        return dim > 0 || dim == ShapedType::kDynamic;
                      }) ||
        !llvm::all_of(weightType.getShape(),
                      [](int64_t dim) { return dim > 0; }))
      return rewriter.notifyMatchFailure(
          op, "requires an input of rank two or more with static features");
    const int64_t rank = inputType.getRank();
    Type element = inputType.getElementType();
    bool sameRows = true;
    for (int64_t axis = 0; axis + 1 < rank; ++axis)
      if (!inputType.isDynamicDim(axis) && !outputType.isDynamicDim(axis) &&
          inputType.getDimSize(axis) != outputType.getDimSize(axis))
        sameRows = false;
    if ((!element.isF16() && !element.isF32()) ||
        weightType.getElementType() != element ||
        outputType.getElementType() != element ||
        inputType.getDimSize(rank - 1) != weightType.getDimSize(1) ||
        !sameRows ||
        outputType.getDimSize(rank - 1) != weightType.getDimSize(0))
      return rewriter.notifyMatchFailure(op,
                                         "incompatible linear shapes or dtype");
    Location loc = op.getLoc();
    const int64_t features = weightType.getDimSize(0);
    ReassociationIndices rows;
    for (int64_t axis = 0; axis + 1 < rank; ++axis)
      rows.push_back(axis);
    SmallVector<ReassociationIndices> groups{rows, {rank - 1}};
    // The input as the matrix of rows the GEMM reads, and the result's shape.
    Value matrix = input;
    SmallVector<OpFoldResult> outputShape;
    if (rank > 2) {
      int64_t rowCount = 1;
      for (int64_t axis = 0; axis + 1 < rank; ++axis) {
        outputShape.push_back(tensor::getMixedSize(rewriter, loc, input, axis));
        rowCount =
            inputType.isDynamicDim(axis) || rowCount == ShapedType::kDynamic
                ? ShapedType::kDynamic
                : rowCount * inputType.getDimSize(axis);
      }
      outputShape.push_back(rewriter.getIndexAttr(features));
      matrix = tensor::CollapseShapeOp::create(
          rewriter, loc,
          RankedTensorType::get({rowCount, inputType.getDimSize(rank - 1)},
                                element),
          input, groups);
    }
    auto matrixType = cast<RankedTensorType>(matrix.getType());
    auto resultType =
        RankedTensorType::get({matrixType.getDimSize(0), features}, element);
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    SmallVector<Value> operands{*ctxOrFailure, matrix, weight};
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
    if (resultType.hasStaticShape()) {
      operands.push_back(tensor::EmptyOp::create(
          rewriter, loc, resultType.getShape(), element));
    } else {
      // Rows follow the input at run time; the features are the weight's.
      SmallVector<OpFoldResult> sizes{
          tensor::getMixedSizes(rewriter, loc, matrix).front(),
          rewriter.getIndexAttr(features)};
      FailureOr<Value> empty =
          hip::pytorch::createEmpty(rewriter, op, resultType, sizes);
      if (failed(empty))
        return failure();
      operands.push_back(*empty);
    }
    SmallVector<NamedAttribute> attrs{
        rewriter.getNamedAttr("alpha", rewriter.getF32FloatAttr(1.0f)),
        rewriter.getNamedAttr("beta", rewriter.getF32FloatAttr(1.0f)),
        rewriter.getNamedAttr("transA", rewriter.getI64IntegerAttr(0)),
        rewriter.getNamedAttr("transB", rewriter.getI64IntegerAttr(1))};
    auto result = hip::GemmOp::create(rewriter, loc, operands, attrs);
    Value output = result.getResult(0);
    if (rank > 2)
      output = tensor::ExpandShapeOp::create(rewriter, loc, outputType, output,
                                             groups, outputShape);
    rewriter.replaceOp(op, output);
    return success();
  }
};
/// aten.matmul of operands whose ranks differ, as one 2D matrix product between
/// reshapes. Vectors gain a unit axis that the result drops again, and the
/// leading dimensions of a rank-3-or-more left operand fold into its rows when
/// the right one is a plain matrix. Every reshape is a view of contiguous
/// memory: the only kernel is the product.
///
/// aten.dot (two vectors) and aten.mv (a matrix and a vector) are the same
/// products; only the name of the second operand differs.
template <typename TorchOp>
class MatmulMixedRankLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value lhs = adaptor.getSelf();
    Value rhs;
    if constexpr (std::is_same_v<TorchOp, Torch::AtenMatmulOp>)
      rhs = adaptor.getOther();
    else
      rhs = adaptor.getVec();
    auto lhsType = dyn_cast<RankedTensorType>(lhs.getType());
    auto rhsType = dyn_cast<RankedTensorType>(rhs.getType());
    auto resultType =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (!lhsType || !rhsType || !resultType || !lhsType.hasStaticShape() ||
        !rhsType.hasStaticShape() || !resultType.hasStaticShape() ||
        lhsType.getRank() == rhsType.getRank() || lhsType.getRank() < 1 ||
        rhsType.getRank() < 1 || rhsType.getRank() > 2 ||
        llvm::any_of(lhsType.getShape(), [](int64_t d) { return d <= 0; }) ||
        llvm::any_of(rhsType.getShape(), [](int64_t d) { return d <= 0; }))
      return rewriter.notifyMatchFailure(op,
                                         "requires static, nonempty operands "
                                         "of different ranks");
    Type element = lhsType.getElementType();
    if ((!element.isF16() && !element.isF32()) ||
        rhsType.getElementType() != element ||
        resultType.getElementType() != element)
      return rewriter.notifyMatchFailure(
          op, "requires matching FP16 or FP32 tensor types");
    const int64_t lhsRank = lhsType.getRank();
    const int64_t rhsRank = rhsType.getRank();
    const int64_t k = lhsType.getDimSize(lhsRank - 1);
    if (k != rhsType.getDimSize(0))
      return rewriter.notifyMatchFailure(op, "contraction extents differ");

    Location loc = op.getLoc();
    Value left = lhs;
    Value right = rhs;
    int64_t rows;
    int64_t columns = rhsRank == 2 ? rhsType.getDimSize(1) : 1;
    if (lhsRank == 1) {
      rows = 1;
      left = tensor::ExpandShapeOp::create(
          rewriter, loc, RankedTensorType::get({1, k}, element), lhs,
          ArrayRef<ReassociationIndices>{{0, 1}});
    } else {
      rows = 1;
      for (int64_t axis = 0; axis + 1 < lhsRank; ++axis)
        rows *= lhsType.getDimSize(axis);
      if (lhsRank > 2) {
        if (rhsRank != 2)
          return rewriter.notifyMatchFailure(
              op, "a batched left operand needs a matrix on the right");
        ReassociationIndices leading;
        for (int64_t axis = 0; axis + 1 < lhsRank; ++axis)
          leading.push_back(axis);
        left = tensor::CollapseShapeOp::create(
            rewriter, loc, RankedTensorType::get({rows, k}, element), lhs,
            ArrayRef<ReassociationIndices>{leading, {lhsRank - 1}});
      }
    }
    if (rhsRank == 1)
      right = tensor::ExpandShapeOp::create(
          rewriter, loc, RankedTensorType::get({k, 1}, element), rhs,
          ArrayRef<ReassociationIndices>{{0, 1}});
    if (resultType.getNumElements() != rows * columns)
      return rewriter.notifyMatchFailure(op, "result size disagrees");

    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    auto productType = RankedTensorType::get({rows, columns}, element);
    Value init =
        tensor::EmptyOp::create(rewriter, loc, productType.getShape(), element);
    SmallVector<NamedAttribute> attrs{
        rewriter.getNamedAttr("transA", rewriter.getI64IntegerAttr(0)),
        rewriter.getNamedAttr("transB", rewriter.getI64IntegerAttr(0))};
    Value product =
        hip::MatmulOp::create(
            rewriter, loc, ValueRange{*ctxOrFailure, left, right, init}, attrs)
            .getResult(0);
    // The product is [rows, columns]; the result is those elements reshaped.
    if (productType != resultType) {
      if (resultType.getRank() == 0) {
        product =
            tensor::CollapseShapeOp::create(rewriter, loc, resultType, product,
                                            ArrayRef<ReassociationIndices>{});
      } else if (resultType.getRank() == 1) {
        product = tensor::CollapseShapeOp::create(
            rewriter, loc, resultType, product,
            ArrayRef<ReassociationIndices>{{0, 1}});
      } else {
        ReassociationIndices leading;
        for (int64_t axis = 0; axis + 1 < resultType.getRank(); ++axis)
          leading.push_back(axis);
        SmallVector<OpFoldResult> shape;
        for (int64_t dim : resultType.getShape())
          shape.push_back(rewriter.getIndexAttr(dim));
        product = tensor::ExpandShapeOp::create(
            rewriter, loc, resultType, product,
            ArrayRef<ReassociationIndices>{leading, {resultType.getRank() - 1}},
            shape);
      }
    }
    rewriter.replaceOp(op, product);
    return success();
  }
};

/// The dot product of two vectors, as the sum of their product: a rank-0
/// result cannot be a view of a [1, 1] matrix product, because a graph output
/// returned through a collapse to rank zero has no output-allocator plan.
template <typename TorchOp>
class DotLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value lhs = op->getOperand(0);
    Value rhs = op->getOperand(1);
    auto lhsType = dyn_cast<Torch::ValueTensorType>(lhs.getType());
    auto rhsType = dyn_cast<Torch::ValueTensorType>(rhs.getType());
    auto resultType = dyn_cast<Torch::ValueTensorType>(op.getType());
    if (!lhsType || !rhsType || !resultType || !lhsType.hasSizes() ||
        !rhsType.hasSizes() || lhsType.getSizes().size() != 1 ||
        rhsType.getSizes().size() != 1 || !resultType.hasSizes() ||
        !resultType.getSizes().empty() || !lhsType.hasDtype() ||
        lhsType.getDtype() != rhsType.getDtype() ||
        lhsType.getSizes() != rhsType.getSizes())
      return rewriter.notifyMatchFailure(
          op, "requires two vectors of one length and dtype");
    Location loc = op.getLoc();
    Value product =
        Torch::AtenMulTensorOp::create(rewriter, loc, lhsType, lhs, rhs);
    Value none = Torch::ConstantNoneOp::create(rewriter, loc);
    rewriter.replaceOpWithNewOp<Torch::AtenSumOp>(op, resultType, product,
                                                  none);
    return success();
  }
};

/// aten.addmm: alpha * (mat1 @ mat2) + beta * self as one GEMM, with self as
/// the beta term, so no separate bias add runs.
class AddmmLowering : public OpConversionPattern<Torch::AtenAddmmOp> {
  using OpConversionPattern::OpConversionPattern;

  static bool readScalar(Value value, float &result) {
    double real;
    int64_t integer;
    if (matchPattern(value, Torch::m_TorchConstantFloat(&real)))
      result = static_cast<float>(real);
    else if (matchPattern(value, Torch::m_TorchConstantInt(&integer)))
      result = static_cast<float>(integer);
    else
      return false;
    return std::isfinite(result);
  }

  LogicalResult
  matchAndRewrite(Torch::AtenAddmmOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto aType = dyn_cast<RankedTensorType>(adaptor.getMat1().getType());
    auto bType = dyn_cast<RankedTensorType>(adaptor.getMat2().getType());
    auto cType = dyn_cast<RankedTensorType>(adaptor.getSelf().getType());
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    float alpha, beta;
    if (!aType || !bType || !cType || !resultType || !aType.hasStaticShape() ||
        !bType.hasStaticShape() || !cType.hasStaticShape() ||
        !resultType.hasStaticShape() || aType.getRank() != 2 ||
        bType.getRank() != 2 || resultType.getRank() != 2 ||
        !readScalar(op.getAlpha(), alpha) || !readScalar(op.getBeta(), beta))
      return rewriter.notifyMatchFailure(
          op, "requires static matrices and constant alpha and beta");
    Type element = aType.getElementType();
    const int64_t m = aType.getDimSize(0), k = aType.getDimSize(1),
                  n = bType.getDimSize(1);
    // The addend is a full matrix or a row of per-column terms, the two shapes
    // the GEMM's C operand takes.
    const bool fullAddend = cType.getRank() == 2 && cType.getDimSize(0) == m &&
                            cType.getDimSize(1) == n;
    const bool rowAddend = cType.getRank() == 1 && cType.getDimSize(0) == n;
    if ((!element.isF16() && !element.isF32()) ||
        bType.getElementType() != element ||
        cType.getElementType() != element ||
        resultType.getElementType() != element || bType.getDimSize(0) != k ||
        resultType.getDimSize(0) != m || resultType.getDimSize(1) != n ||
        m <= 0 || k <= 0 || n <= 0 || (!fullAddend && !rowAddend))
      return rewriter.notifyMatchFailure(op,
                                         "incompatible addmm shapes or dtype");
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Location loc = op.getLoc();
    Value init =
        tensor::EmptyOp::create(rewriter, loc, resultType.getShape(), element);
    SmallVector<Value> operands{*ctxOrFailure, adaptor.getMat1(),
                                adaptor.getMat2(), adaptor.getSelf(), init};
    SmallVector<NamedAttribute> attrs{
        rewriter.getNamedAttr("alpha", rewriter.getF32FloatAttr(alpha)),
        rewriter.getNamedAttr("beta", rewriter.getF32FloatAttr(beta)),
        rewriter.getNamedAttr("transA", rewriter.getI64IntegerAttr(0)),
        rewriter.getNamedAttr("transB", rewriter.getI64IntegerAttr(0))};
    rewriter.replaceOp(
        op, hip::GemmOp::create(rewriter, loc, operands, attrs).getResult(0));
    return success();
  }
};

} // namespace

void hip::pytorch::populateMatmulPatterns(RewritePatternSet &patterns,
                                          const TypeConverter &converter) {
  patterns.add<LinearLowering, AddmmLowering,
               MatmulMixedRankLowering<Torch::AtenMatmulOp>,
               DotLowering<Torch::AtenDotOp>, DotLowering<Torch::AtenMatmulOp>,
               MatmulMixedRankLowering<Torch::AtenMvOp>,
               MatmulLowering<Torch::AtenMmOp, 2>,
               MatmulLowering<Torch::AtenBmmOp, 3>,
               MatmulLowering<Torch::AtenMatmulOp, 2>,
               MatmulLowering<Torch::AtenMatmulOp, 3>>(converter,
                                                       patterns.getContext());
}
