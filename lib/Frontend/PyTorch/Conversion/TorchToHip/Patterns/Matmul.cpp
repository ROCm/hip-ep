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
#include "mlir/IR/TypeUtilities.h"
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
    Value rhs = adaptor.getMat2();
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

using Groups = SmallVector<ReassociationIndices>;

int64_t productOf(ArrayRef<int64_t> sizes) {
  int64_t product = 1;
  for (int64_t size : sizes) {
    if (ShapedType::isDynamic(size))
      return ShapedType::kDynamic;
    product *= size;
  }
  return product;
}

Value collapseGroups(OpBuilder &builder, Location loc, Value value,
                     const Groups &groups) {
  auto type = cast<RankedTensorType>(value.getType());
  if (static_cast<int64_t>(groups.size()) == type.getRank())
    return value;
  SmallVector<int64_t> shape;
  for (const ReassociationIndices &group : groups)
    shape.push_back(
        productOf(type.getShape().slice(group.front(), group.size())));
  return tensor::CollapseShapeOp::create(
      builder, loc, RankedTensorType::get(shape, type.getElementType()), value,
      groups);
}

Value expandGroups(OpBuilder &builder, Location loc, Value value,
                   ArrayRef<int64_t> shape, const Groups &groups,
                   ArrayRef<OpFoldResult> sizes) {
  if (groups.size() == shape.size())
    return value;
  Type element = cast<RankedTensorType>(value.getType()).getElementType();
  return tensor::ExpandShapeOp::create(builder, loc,
                                       RankedTensorType::get(shape, element),
                                       value, groups, sizes);
}

/// aten.matmul and aten.mv with the batch broadcast of numpy.matmul, as one
/// hip.matmul. That op takes its batch count from the left operand and repeats
/// only a right one:
/// - batch axes missing on the right fold into the rows, without a copy;
/// - batch axes missing on the left fold into the rows of B^T @ A^T, or the
///   left operand is expanded, whichever writes less memory;
/// - any other broadcast expands the operands to the common batch.
template <typename TorchOp>
class MatmulBroadcastLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  enum class Axis { Unit, Equal, LeftMissing, RightMissing };
  static constexpr int64_t kMaxExpandRank = 8;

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
    auto isSupported = [](RankedTensorType type) {
      return type && type.getRank() > 0 &&
             !llvm::is_contained(type.getShape(), 0);
    };
    if (!isSupported(lhsType) || !isSupported(rhsType) || !resultType ||
        (lhsType.getRank() == 1 && rhsType.getRank() == 1))
      return rewriter.notifyMatchFailure(
          op, "requires nonempty operands that are not both vectors");
    Type element = lhsType.getElementType();
    if ((!element.isF16() && !element.isF32()) ||
        rhsType.getElementType() != element ||
        resultType.getElementType() != element)
      return rewriter.notifyMatchFailure(
          op, "requires matching FP16 or FP32 tensor types");

    const int64_t lhsRank = lhsType.getRank(), rhsRank = rhsType.getRank();
    const bool lhsVector = lhsRank == 1, rhsVector = rhsRank == 1;
    auto same = [&](int64_t lhsDim, int64_t rhsDim) {
      if (!lhsType.isDynamicDim(lhsDim) && !rhsType.isDynamicDim(rhsDim))
        return lhsType.getDimSize(lhsDim) == rhsType.getDimSize(rhsDim);
      FailureOr<bool> equal =
          hip::pytorch::proveDimsEqual(lhs, lhsDim, rhs, rhsDim);
      return succeeded(equal) && *equal;
    };
    if (!same(lhsRank - 1, rhsVector ? 0 : rhsRank - 2))
      return rewriter.notifyMatchFailure(
          op, "cannot prove equal contraction dimensions");

    // Batch axes align from the right. `full` is the result shape with a unit
    // axis in place of the one a vector operand drops.
    const int64_t lhsBatch = lhsVector ? 0 : lhsRank - 2;
    const int64_t rhsBatch = rhsVector ? 0 : rhsRank - 2;
    const int64_t batch = std::max(lhsBatch, rhsBatch);
    SmallVector<Axis> axes;
    SmallVector<int64_t> full;
    for (int64_t axis : llvm::seq<int64_t>(0, batch)) {
      const int64_t lhsDim = axis - (batch - lhsBatch);
      const int64_t rhsDim = axis - (batch - rhsBatch);
      const int64_t lhsSize = lhsDim < 0 ? 1 : lhsType.getDimSize(lhsDim);
      const int64_t rhsSize = rhsDim < 0 ? 1 : rhsType.getDimSize(rhsDim);
      if (lhsSize == 1 || rhsSize == 1) {
        axes.push_back(lhsSize == rhsSize ? Axis::Unit
                       : lhsSize == 1     ? Axis::LeftMissing
                                          : Axis::RightMissing);
        full.push_back(lhsSize == 1 ? rhsSize : lhsSize);
      } else if (same(lhsDim, rhsDim)) {
        axes.push_back(Axis::Equal);
        full.push_back(ShapedType::isDynamic(lhsSize) ? rhsSize : lhsSize);
      } else {
        return rewriter.notifyMatchFailure(
            op, "cannot prove equal or broadcast batch dimensions");
      }
    }
    const int64_t inner = lhsType.getDimSize(lhsRank - 1);
    const int64_t rows = lhsVector ? 1 : lhsType.getDimSize(lhsRank - 2);
    const int64_t columns = rhsVector ? 1 : rhsType.getDimSize(rhsRank - 1);
    full.append({rows, columns});
    SmallVector<int64_t> shape(full);
    if (lhsVector || rhsVector)
      shape.erase(shape.begin() + batch + (lhsVector ? 0 : 1));
    if (failed(verifyCompatibleShape(shape, resultType.getShape())))
      return rewriter.notifyMatchFailure(op, "result shape disagrees");

    // Axes before `split` stay batch axes; the later ones can fold.
    const bool lhsShort = llvm::is_contained(axes, Axis::LeftMissing);
    const bool rhsShort = llvm::is_contained(axes, Axis::RightMissing);
    int64_t split = batch;
    if (lhsShort || rhsShort || !lhsBatch || !rhsBatch) {
      split = 0;
      for (auto [axis, kind] : llvm::enumerate(axes))
        if (kind == Axis::Equal)
          split = axis + 1;
    }
    const bool folds =
        !(lhsShort && rhsShort) &&
        llvm::none_of(ArrayRef(axes).take_front(split), [](Axis kind) {
          return kind == Axis::LeftMissing || kind == Axis::RightMissing;
        });
    // Per batch, an expand writes rows * inner elements and the two transposes
    // of the swap write columns * (rows + inner); one column needs neither.
    const bool isStaticMatrix = !ShapedType::isDynamic(inner) &&
                                !ShapedType::isDynamic(rows) &&
                                !ShapedType::isDynamic(columns);
    const bool swaps =
        folds && lhsShort &&
        (columns == 1 ||
         (isStaticMatrix && columns * (rows + inner) < rows * inner));

    // Neighbouring axes of one kind expand as one, to save rank.
    SmallVector<int64_t> starts;
    if (!folds || (lhsShort && !swaps)) {
      Axis current = Axis::Unit;
      for (auto [axis, kind] : llvm::enumerate(axes)) {
        if (kind == Axis::Unit || kind == current)
          continue;
        starts.push_back(starts.empty() ? 0 : axis);
        current = kind;
      }
      if (static_cast<int64_t>(starts.size()) + 2 > kMaxExpandRank)
        return rewriter.notifyMatchFailure(
            op, "the batch broadcast exceeds the rank of hip.expand");
    }

    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;
    Location loc = op.getLoc();
    auto sizeOf = [&](Value value, int64_t dim) {
      return tensor::getMixedSize(rewriter, loc, value, dim);
    };
    const OpFoldResult one = rewriter.getIndexAttr(1);
    SmallVector<OpFoldResult> sizes;
    for (auto [axis, kind] : llvm::enumerate(axes)) {
      if (!ShapedType::isDynamic(full[axis]))
        sizes.push_back(rewriter.getIndexAttr(full[axis]));
      else if (kind == Axis::LeftMissing)
        sizes.push_back(sizeOf(rhs, axis - (batch - rhsBatch)));
      else
        sizes.push_back(sizeOf(lhs, axis - (batch - lhsBatch)));
    }
    sizes.push_back(lhsVector ? one : sizeOf(lhs, lhsRank - 2));
    sizes.push_back(rhsVector ? one : sizeOf(rhs, rhsRank - 1));
    if (lhsVector)
      lhs = expandGroups(rewriter, loc, lhs, {1, inner}, {{0, 1}},
                         {one, sizeOf(lhs, 0)});
    if (rhsVector)
      rhs = expandGroups(rewriter, loc, rhs, {rhsType.getDimSize(0), 1},
                         {{0, 1}}, {sizeOf(rhs, 0), one});

    // The dims of an operand that hold the aligned batch axes [begin, end).
    auto dimsOf = [&](int64_t operandBatch, int64_t begin, int64_t end) {
      const int64_t offset = batch - operandBatch;
      return llvm::to_vector<2>(llvm::seq<int64_t>(
          std::max(begin, offset) - offset, std::max(end, offset) - offset));
    };
    auto multiply = [&](Value left, Value right, ArrayRef<int64_t> productShape,
                        int64_t transB) -> FailureOr<Value> {
      const int64_t rank = productShape.size();
      SmallVector<OpFoldResult> productSizes;
      for (int64_t dim : llvm::seq<int64_t>(0, rank - 1))
        productSizes.push_back(sizeOf(left, dim));
      productSizes.push_back(sizeOf(right, transB ? rank - 2 : rank - 1));
      FailureOr<Value> init = hip::pytorch::createEmpty(
          rewriter, op, RankedTensorType::get(productShape, element),
          productSizes);
      if (failed(init))
        return failure();
      SmallVector<NamedAttribute> attrs{
          rewriter.getNamedAttr("transA", rewriter.getI64IntegerAttr(0)),
          rewriter.getNamedAttr("transB", rewriter.getI64IntegerAttr(transB))};
      return hip::MatmulOp::create(
                 rewriter, loc, ValueRange{context, left, right, *init}, attrs)
          .getResult(0);
    };
    auto transposeMatrix = [&](Value value) -> FailureOr<Value> {
      auto type = cast<RankedTensorType>(value.getType());
      const int64_t rank = type.getRank();
      SmallVector<int64_t> permutation =
          llvm::to_vector(llvm::seq<int64_t>(0, rank));
      std::swap(permutation[rank - 1], permutation[rank - 2]);
      SmallVector<int64_t> transposedShape;
      SmallVector<OpFoldResult> transposedSizes;
      for (int64_t dim : permutation) {
        transposedShape.push_back(type.getDimSize(dim));
        transposedSizes.push_back(sizeOf(value, dim));
      }
      FailureOr<Value> init = hip::pytorch::createEmpty(
          rewriter, op, RankedTensorType::get(transposedShape, element),
          transposedSizes);
      if (failed(init))
        return failure();
      return hip::TransposeOp::create(rewriter, loc, context, value, *init,
                                      rewriter.getI64ArrayAttr(permutation))
          ->getResult(0);
    };

    // Each path sets the product and the `full` axes that its axes hold.
    ArrayRef<int64_t> fullShape(full);
    FailureOr<Value> product = failure();
    Groups groups;
    if (!starts.empty()) {
      auto collapseBatch = [&](Value value, int64_t operandBatch) {
        Groups operandGroups;
        for (auto [index, start] : llvm::enumerate(starts)) {
          const int64_t end =
              index + 1 < starts.size() ? starts[index + 1] : batch;
          if (auto dims = dimsOf(operandBatch, start, end); !dims.empty())
            operandGroups.push_back(dims);
        }
        operandGroups.push_back({operandBatch});
        operandGroups.push_back({operandBatch + 1});
        return collapseGroups(rewriter, loc, value, operandGroups);
      };
      Value left = collapseBatch(lhs, lhsBatch);
      Value right = collapseBatch(rhs, rhsBatch);
      const int64_t common = starts.size();
      SmallVector<int64_t> commonShape;
      SmallVector<OpFoldResult> commonSizes;
      for (auto [index, start] : llvm::enumerate(starts)) {
        const int64_t end =
            index + 1 < starts.size() ? starts[index + 1] : batch;
        commonShape.push_back(productOf(fullShape.slice(start, end - start)));
        // A group that the left operand lacks is whole in the right one.
        const bool fromRight = llvm::is_contained(
            ArrayRef(axes).slice(start, end - start), Axis::LeftMissing);
        Value source = fromRight ? right : left;
        const int64_t sourceRank =
            cast<RankedTensorType>(source.getType()).getRank();
        commonSizes.push_back(
            ShapedType::isDynamic(commonShape.back())
                ? sizeOf(source, sourceRank - 2 - common + index)
                : OpFoldResult(rewriter.getIndexAttr(commonShape.back())));
      }
      auto broadcast = [&](Value value, bool isShort) -> FailureOr<Value> {
        if (isShort) {
          auto type = cast<RankedTensorType>(value.getType());
          SmallVector<int64_t> targetShape(commonShape);
          SmallVector<OpFoldResult> targetSizes(commonSizes);
          for (int64_t dim : {type.getRank() - 2, type.getRank() - 1}) {
            targetShape.push_back(type.getDimSize(dim));
            targetSizes.push_back(sizeOf(value, dim));
          }
          FailureOr<Value> init = hip::pytorch::createEmpty(
              rewriter, op, RankedTensorType::get(targetShape, element),
              targetSizes);
          if (failed(init))
            return failure();
          value =
              hip::ExpandOp::create(
                  rewriter, loc, context, value,
                  hip::pytorch::shapeTensor(rewriter, loc, targetSizes), *init)
                  ->getResult(0);
        }
        return collapseGroups(
            rewriter, loc, value,
            {llvm::to_vector<2>(llvm::seq<int64_t>(0, common)),
             {common},
             {common + 1}});
      };
      FailureOr<Value> wideLeft = broadcast(left, lhsShort);
      FailureOr<Value> wideRight = broadcast(right, rhsShort);
      if (failed(wideLeft) || failed(wideRight))
        return failure();
      product =
          multiply(*wideLeft, *wideRight,
                   {productOf(fullShape.take_front(batch)), rows, columns}, 0);
      groups = {llvm::to_vector<2>(llvm::seq<int64_t>(0, batch)),
                {batch},
                {batch + 1}};
    } else {
      Groups lhsGroups, rhsGroups;
      SmallVector<int64_t> productShape;
      if (split > 0) {
        lhsGroups.push_back(dimsOf(lhsBatch, 0, split));
        rhsGroups.push_back(dimsOf(rhsBatch, 0, split));
        groups.push_back(llvm::to_vector<2>(llvm::seq<int64_t>(0, split)));
        productShape.push_back(productOf(fullShape.take_front(split)));
      }
      const int64_t folded = productOf(fullShape.slice(split, batch - split));
      ReassociationIndices lhsRows = dimsOf(lhsBatch, split, batch);
      lhsRows.push_back(lhsBatch);
      lhsGroups.push_back(lhsRows);
      lhsGroups.push_back({lhsBatch + 1});
      ReassociationIndices rhsRest = dimsOf(rhsBatch, split, batch);
      ReassociationIndices fullRest =
          llvm::to_vector<2>(llvm::seq<int64_t>(split, batch));
      Value left = collapseGroups(rewriter, loc, lhs, lhsGroups);
      if (!swaps) {
        rhsRest.push_back(rhsBatch);
        rhsGroups.push_back(rhsRest);
        rhsGroups.push_back({rhsBatch + 1});
        Value right = collapseGroups(rewriter, loc, rhs, rhsGroups);
        productShape.append({productOf({folded, rows}), columns});
        product = multiply(left, right, productShape, 0);
        fullRest.push_back(batch);
        groups.push_back(fullRest);
        groups.push_back({batch + 1});
      } else if (columns == 1) {
        rhsGroups.push_back(rhsRest);
        rhsGroups.push_back({rhsBatch, rhsBatch + 1});
        Value right = collapseGroups(rewriter, loc, rhs, rhsGroups);
        productShape.append({folded, rows});
        product = multiply(right, left, productShape, 1);
        groups.push_back(fullRest);
        groups.push_back({batch, batch + 1});
      } else {
        rhsGroups.push_back(rhsRest);
        rhsGroups.push_back({rhsBatch});
        rhsGroups.push_back({rhsBatch + 1});
        FailureOr<Value> transposed =
            transposeMatrix(collapseGroups(rewriter, loc, rhs, rhsGroups));
        if (failed(transposed))
          return failure();
        const int64_t lead = split > 0 ? 1 : 0;
        Groups rowGroups{{lead, lead + 1}, {lead + 2}};
        if (lead)
          rowGroups.insert(rowGroups.begin(), {0});
        Value right = collapseGroups(rewriter, loc, *transposed, rowGroups);
        SmallVector<int64_t> unfoldedShape(productShape);
        unfoldedShape.append({folded, columns, rows});
        SmallVector<OpFoldResult> unfoldedSizes;
        for (int64_t dim : llvm::seq<int64_t>(0, lead + 2))
          unfoldedSizes.push_back(sizeOf(*transposed, dim));
        unfoldedSizes.push_back(sizes[batch]);
        productShape.append({productOf({folded, columns}), rows});
        product = multiply(right, left, productShape, 1);
        if (failed(product))
          return failure();
        product = transposeMatrix(expandGroups(
            rewriter, loc, *product, unfoldedShape, rowGroups, unfoldedSizes));
        groups.push_back(fullRest);
        groups.push_back({batch});
        groups.push_back({batch + 1});
      }
    }
    if (failed(product))
      return failure();

    Value result = expandGroups(rewriter, loc, *product, full, groups, sizes);
    if (lhsVector || rhsVector) {
      Groups kept;
      for (int64_t axis : llvm::seq<int64_t>(0, batch))
        kept.push_back({axis});
      kept.push_back({batch, batch + 1});
      result = collapseGroups(rewriter, loc, result, kept);
    }
    if (result.getType() != resultType)
      result = tensor::CastOp::create(rewriter, loc, resultType, result);
    rewriter.replaceOp(op, result);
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
               MatmulBroadcastLowering<Torch::AtenMatmulOp>,
               DotLowering<Torch::AtenDotOp>, DotLowering<Torch::AtenMatmulOp>,
               MatmulBroadcastLowering<Torch::AtenMvOp>,
               MatmulLowering<Torch::AtenMmOp, 2>,
               MatmulLowering<Torch::AtenBmmOp, 3>>(converter,
                                                    patterns.getContext());
}
