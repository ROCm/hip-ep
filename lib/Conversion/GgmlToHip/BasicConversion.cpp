/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- BasicConversion.cpp - Basic direct GGML-to-HIP patterns -----------===//

#include "GgmlToHipUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

#include <limits>
#include <optional>

namespace mlir {
namespace hip {
namespace {

template <typename SourceOp, typename TargetOp>
struct BinaryElementwiseToHip final : OpRewritePattern<SourceOp> {
  using OpRewritePattern<SourceOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SourceOp op,
                                PatternRewriter &rewriter) const override {
    RankedTensorType lhsType = op.getLhs().getType();
    RankedTensorType rhsType = op.getRhs().getType();
    RankedTensorType resultType = op.getResult().getType();

    // GGML defines ADD, SUB, MUL and DIV as an elementwise operation over
    // the lhs shape.  The rhs may repeat whenever each of its dimensions
    // divides the corresponding lhs dimension.  hip's binary ops instead use
    // NumPy broadcasting, where a differing rhs dimension must be one.
    // Accept only the intersection of those contracts.  In particular,
    // do not silently translate a valid GGML 3 -> 6 repeat into an
    // incompatible HIP broadcast.
    if (resultType.getShape() != lhsType.getShape()) {
      return op.emitOpError(
                 "cannot lower to HIP NumPy broadcasting: result shape ")
             << resultType << " must match the GGML lhs shape " << lhsType;
    }
    for (int64_t dimension = 0; dimension < lhsType.getRank(); ++dimension) {
      if (lhsType.isDynamicDim(dimension) &&
          !haveEquivalentGgmlDimensionExtent(op.getLhs(), dimension,
                                             op.getResult(), dimension)) {
        return op.emitOpError(
                   "cannot lower to HIP NumPy broadcasting: lhs/result "
                   "dimension ")
               << dimension
               << " must be statically equal or carry identical GGML shape "
                  "provenance";
      }
    }
    if (rhsType.getRank() > lhsType.getRank()) {
      return op.emitOpError("cannot lower to HIP NumPy broadcasting: rhs rank ")
             << rhsType.getRank() << " exceeds lhs rank " << lhsType.getRank();
    }

    const int64_t rankOffset = lhsType.getRank() - rhsType.getRank();
    for (int64_t rhsDim = 0; rhsDim < rhsType.getRank(); ++rhsDim) {
      const int64_t lhsDim = rhsDim + rankOffset;
      const int64_t lhsExtent = lhsType.getDimSize(lhsDim);
      const int64_t rhsExtent = rhsType.getDimSize(rhsDim);
      const bool singletonRhs = rhsExtent == 1;
      if (!singletonRhs && !haveEquivalentGgmlDimensionExtent(
                               op.getLhs(), lhsDim, op.getRhs(), rhsDim)) {
        InFlightDiagnostic diagnostic =
            op.emitOpError("cannot lower GGML repeat semantics to HIP NumPy "
                           "broadcasting at aligned "
                           "dimension ");
        diagnostic << lhsDim << ": lhs extent is ";
        if (ShapedType::isDynamic(lhsExtent)) {
          diagnostic << "?";
        } else {
          diagnostic << lhsExtent;
        }
        diagnostic << " and rhs extent is ";
        if (ShapedType::isDynamic(rhsExtent)) {
          diagnostic << "?";
        } else {
          diagnostic << rhsExtent;
        }
        diagnostic << "; the rhs extent must be 1 or have matching static or "
                      "symbolic GGML shape provenance with the lhs";
        return failure();
      }
    }

    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context)) {
      return failure();
    }

    Value lhs = op.getLhs();
    Value rhs = op.getRhs();
    FailureOr<Value> init = createGgmlBroadcastEmptyTensor(
        rewriter, op.getLoc(), resultType, ValueRange{lhs, rhs});
    if (failed(init)) {
      return rewriter.notifyMatchFailure(
          op, "no ranked operand supplies a dynamic result dimension");
    }

    auto converted =
        TargetOp::create(rewriter, op.getLoc(), *context, lhs, rhs, *init);
    rewriter.replaceOp(op, converted.getResultTensors());
    return success();
  }
};

using AddToHip = BinaryElementwiseToHip<ggml::AddOp, hip::AddOp>;
using SubToHip = BinaryElementwiseToHip<ggml::SubOp, hip::SubOp>;
using MulToHip = BinaryElementwiseToHip<ggml::MulOp, hip::MulOp>;
using DivToHip = BinaryElementwiseToHip<ggml::DivOp, hip::DivOp>;

/// Validate and build the canonical GGML GET_ROWS output shape:
///
///   data    [batch_1, batch_0, rows, width]
///   indices [1,       batch_1, batch_0, selected_rows]
///   result  [batch_1, batch_0, selected_rows, width]
static FailureOr<SmallVector<Value>>
getGetRowsDynamicSizes(ggml::GetRowsOp op, PatternRewriter &rewriter,
                       RankedTensorType dataType, RankedTensorType indicesType,
                       RankedTensorType resultType) {
  if (dataType.getRank() != 4 || indicesType.getRank() != 4 ||
      resultType.getRank() != 4) {
    op.emitOpError("requires rank-4 data, indices, and result tensors");
    return failure();
  }

  if (indicesType.isDynamicDim(0) || indicesType.getDimSize(0) != 1) {
    op.emitOpError(
        "requires indices dimension 0 to be statically 1 in the raw GGML "
        "rank-4 carrier");
    return failure();
  }

  if (!haveEquivalentGgmlDimensionExtent(op.getData(), 0, op.getIndices(), 1) ||
      !haveEquivalentGgmlDimensionExtent(op.getData(), 0, op.getResult(), 0) ||
      !haveEquivalentGgmlDimensionExtent(op.getData(), 1, op.getIndices(), 2) ||
      !haveEquivalentGgmlDimensionExtent(op.getData(), 1, op.getResult(), 1) ||
      !haveEquivalentGgmlDimensionExtent(op.getIndices(), 3, op.getResult(),
                                         2) ||
      !haveEquivalentGgmlDimensionExtent(op.getData(), 3, op.getResult(), 3)) {
    op.emitOpError(
        "requires data [B1, B0, rows, width], indices [1, B1, B0, "
        "selected_rows], and result [B1, B0, selected_rows, width] with "
        "matching static or symbolic GGML shape provenance");
    return failure();
  }

  SmallVector<Value> dynamicSizes;
  for (int64_t dimension = 0; dimension < resultType.getRank(); ++dimension) {
    if (!resultType.isDynamicDim(dimension)) {
      continue;
    }
    Value source = dimension == 2 ? op.getIndices() : op.getData();
    const int64_t sourceDimension = dimension == 2 ? 3 : dimension;
    dynamicSizes.push_back(
        tensor::DimOp::create(rewriter, op.getLoc(), source, sourceDimension));
  }
  return dynamicSizes;
}

static bool hasSharedGetRowsIndexVector(RankedTensorType dataType,
                                        RankedTensorType indicesType,
                                        RankedTensorType resultType) {
  return dataType.getDimSize(0) == 1 && dataType.getDimSize(1) == 1 &&
         indicesType.getDimSize(0) == 1 && indicesType.getDimSize(1) == 1 &&
         indicesType.getDimSize(2) == 1 && resultType.getDimSize(0) == 1 &&
         resultType.getDimSize(1) == 1;
}

/// Move GGML's leading singleton index-carrier dimension to the innermost
/// position: [1, B1, B0, selected_rows] -> [B1, B0, selected_rows, 1].
static Value reshapeGetRowsIndices(ggml::GetRowsOp op,
                                   RankedTensorType indicesType,
                                   RankedTensorType resultType,
                                   PatternRewriter &rewriter) {
  SmallVector<int64_t> shape = {resultType.getDimSize(0),
                                resultType.getDimSize(1),
                                resultType.getDimSize(2), 1};
  auto reshapedType = RankedTensorType::get(shape, indicesType.getElementType(),
                                            indicesType.getEncoding());

  SmallVector<Value> dimensions;
  dimensions.reserve(4);
  for (int64_t dimension = 0; dimension < 4; ++dimension) {
    Value extent;
    if (ShapedType::isDynamic(shape[dimension])) {
      extent = tensor::DimOp::create(rewriter, op.getLoc(), op.getIndices(),
                                     dimension + 1);
    } else {
      extent = arith::ConstantIndexOp::create(rewriter, op.getLoc(),
                                              shape[dimension]);
    }
    dimensions.push_back(arith::IndexCastOp::create(
        rewriter, op.getLoc(), rewriter.getI64Type(), extent));
  }
  auto shapeType = RankedTensorType::get({4}, rewriter.getI64Type());
  Value shapeValue = tensor::FromElementsOp::create(rewriter, op.getLoc(),
                                                    shapeType, dimensions);
  return tensor::ReshapeOp::create(rewriter, op.getLoc(), reshapedType,
                                   op.getIndices(), shapeValue);
}

struct GetRowsToHip final : OpRewritePattern<ggml::GetRowsOp> {
  using OpRewritePattern::OpRewritePattern;

  /// The rows of one packed [N, K] table, one per index of a vector, as
  /// hip.kquant_get_rows.
  static LogicalResult lowerPackedRows(ggml::GetRowsOp op,
                                       PatternRewriter &rewriter, Value context,
                                       UnrealizedConversionCastOp cast,
                                       StringAttr encoding) {
    RankedTensorType dataType = op.getData().getType();
    RankedTensorType indicesType = op.getIndices().getType();
    RankedTensorType resultType = op.getResult().getType();
    std::optional<GgmlKQuantFormatInfo> format =
        getGgmlKQuantFormatInfo(encoding.getValue());
    Value bytes = cast.getInputs().front();
    auto bytesType = dyn_cast<RankedTensorType>(bytes.getType());
    const int64_t rows = dataType.getDimSize(2);
    const int64_t width = dataType.getDimSize(3);
    if (!format || !bytesType || !bytesType.hasStaticShape() ||
        !dataType.hasStaticShape() || dataType.getDimSize(0) != 1 ||
        dataType.getDimSize(1) != 1 || width % format->blockElements != 0 ||
        indicesType.getDimSize(0) != 1 || indicesType.getDimSize(1) != 1 ||
        indicesType.getDimSize(2) != 1 || !resultType.getElementType().isF32())
      return op.emitOpError("HIP lowering takes the rows of one packed table "
                            "of whole blocks, one per index of a vector");
    const Location loc = op.getLoc();
    Value table = tensor::CollapseShapeOp::create(
        rewriter, loc,
        RankedTensorType::get({bytesType.getNumElements()},
                              bytesType.getElementType()),
        bytes, SmallVector<ReassociationIndices>{{0, 1, 2, 3}});
    // The result's rows are the indices' innermost extent.
    if (resultType.getDimSize(0) != 1 || resultType.getDimSize(1) != 1 ||
        resultType.getDimSize(3) != width)
      return op.emitOpError("HIP lowering takes [1, 1, indices, K] rows");
    SmallVector<Value> dynamicSizes;
    if (resultType.isDynamicDim(2))
      dynamicSizes.push_back(
          tensor::DimOp::create(rewriter, loc, op.getIndices(), 3));
    Value init =
        tensor::EmptyOp::create(rewriter, loc, resultType.getShape(),
                                resultType.getElementType(), dynamicSizes);
    auto decoded = hip::KQuantGetRowsOp::create(
        rewriter, loc, TypeRange{resultType}, context, table, op.getIndices(),
        init, rewriter.getI64IntegerAttr(width),
        rewriter.getI64IntegerAttr(rows),
        rewriter.getStringAttr(kquant::getFormatName(format->format)));
    rewriter.replaceOp(op, decoded.getResultTensors());
    if (cast->use_empty())
      rewriter.eraseOp(cast);
    return success();
  }

  LogicalResult matchAndRewrite(ggml::GetRowsOp op,
                                PatternRewriter &rewriter) const override {
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context)) {
      return failure();
    }

    RankedTensorType dataType = op.getData().getType();
    RankedTensorType indicesType = op.getIndices().getType();
    RankedTensorType resultType = op.getResult().getType();
    if (!indicesType.getElementType().isInteger(32)) {
      return op.emitOpError(
          "requires i32 row indices, matching GGML semantics");
    }
    // A packed table's rows (lowerPackedRuntimeWeights), decoded.
    if (auto cast = op.getData().getDefiningOp<UnrealizedConversionCastOp>())
      if (auto encoding =
              cast->getAttrOfType<StringAttr>("ggml.source_encoding"))
        return lowerPackedRows(op, rewriter, *context, cast, encoding);
    // F32 rows, or I32 ones (positions kept with the rows a step keeps):
    // hip.gather moves elements of any width. F16 rows (a cache's) GGML
    // hands back as F32: gathered, then cast.
    const bool integerRows = dataType.getElementType().isInteger(32);
    const bool halfRows = dataType.getElementType().isF16();
    const bool widenHalfRows = halfRows && resultType.getElementType().isF32();
    if (!widenHalfRows &&
        ((!dataType.getElementType().isF32() && !halfRows && !integerRows) ||
         resultType.getElementType() != dataType.getElementType())) {
      return rewriter.notifyMatchFailure(op,
                                         "supports only f32, f16 or i32 rows");
    }

    FailureOr<SmallVector<Value>> dynamicSizes =
        getGetRowsDynamicSizes(op, rewriter, dataType, indicesType, resultType);
    if (failed(dynamicSizes)) {
      return failure();
    }
    if (!hasSharedGetRowsIndexVector(dataType, indicesType, resultType)) {
      if (integerRows || halfRows)
        return rewriter.notifyMatchFailure(
            op, "takes i32 and f16 rows only by one vector of indices");
      // GGML indexes a different row table for each [B1, B0] coordinate (a
      // token's routing weights among its experts'). Convert its
      // [1, B1, B0, selected_rows] carrier to [B1, B0, selected_rows, width],
      // then gather each element along the row axis while keeping its batch
      // and feature coordinates unchanged.
      Value elementIndices =
          reshapeGetRowsIndices(op, indicesType, resultType, rewriter);
      const int64_t width = dataType.getDimSize(3);
      if (ShapedType::isDynamic(width) || width <= 0) {
        return op.emitOpError(
            "batched HIP lowering requires a static positive row width");
      }
      if (width != 1) {
        auto expandedIndicesType = RankedTensorType::get(
            resultType.getShape(), indicesType.getElementType(),
            indicesType.getEncoding());
        auto repeatsType = RankedTensorType::get({4}, rewriter.getI64Type());
        Value repeats = arith::ConstantOp::create(
            rewriter, op.getLoc(), repeatsType,
            DenseIntElementsAttr::get(repeatsType,
                                      ArrayRef<int64_t>{1, 1, 1, width}));
        Value indicesInit = tensor::EmptyOp::create(
            rewriter, op.getLoc(), expandedIndicesType.getShape(),
            indicesType.getElementType(), *dynamicSizes);
        elementIndices =
            hip::TileOp::create(rewriter, op.getLoc(), *context, elementIndices,
                                repeats, indicesInit)
                .getResultTensors()
                .front();
      }
      Value gatherInit =
          tensor::EmptyOp::create(rewriter, op.getLoc(), resultType.getShape(),
                                  resultType.getElementType(), *dynamicSizes);
      auto gathered = hip::GatherElementsOp::create(
          rewriter, op.getLoc(), *context, op.getData(), elementIndices,
          gatherInit, rewriter.getI64IntegerAttr(/*axis=*/2));
      rewriter.replaceOp(op, gathered.getResultTensors());
      return success();
    }

    // hip.gather applies one flattened index vector to each outer data slice,
    // which is GGML GET_ROWS when both GGML batch dimensions are singleton.
    auto flattenedIndicesType = RankedTensorType::get(
        {indicesType.getDimSize(3)}, indicesType.getElementType());
    Value flattenedIndices = tensor::CollapseShapeOp::create(
        rewriter, op.getLoc(), flattenedIndicesType, op.getIndices(),
        SmallVector<ReassociationIndices>{{0, 1, 2, 3}});
    Value gatherInit =
        tensor::EmptyOp::create(rewriter, op.getLoc(), resultType.getShape(),
                                dataType.getElementType(), *dynamicSizes);
    Value gathered =
        hip::GatherOp::create(rewriter, op.getLoc(), *context, op.getData(),
                              flattenedIndices, gatherInit,
                              rewriter.getI64IntegerAttr(/*axis=*/2))
            .getResultTensors()
            .front();
    if (widenHalfRows)
      gathered = castTensor(rewriter, op.getLoc(), *context, gathered,
                            resultType.getElementType());
    rewriter.replaceOp(op, gathered);
    return success();
  }
};

/// The bias half of a mixture of experts' projection: each route of each
/// token plus the bias row of the expert it chose.
///
/// Before: %r = ggml.add_id(%x : 1xTxUxN, %bias : 1x1xExN, %ids : 1x1xTxU)
/// After:  %rows = hip.gather(%bias, collapse(%ids) : T*U, axis = 2)
///         %r    = hip.add(%x, reshape(%rows : 1x1x(T*U)xN to 1xTxUxN))
struct AddIdToHip final : OpRewritePattern<ggml::AddIdOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::AddIdOp op,
                                PatternRewriter &rewriter) const override {
    RankedTensorType inputType = op.getInput().getType();
    RankedTensorType biasType = op.getBias().getType();
    RankedTensorType indicesType = op.getIndices().getType();
    if (!inputType.getElementType().isF32() || inputType.getDimSize(0) != 1 ||
        biasType.getDimSize(0) != 1 || biasType.getDimSize(1) != 1 ||
        indicesType.getDimSize(0) != 1 || indicesType.getDimSize(1) != 1 ||
        ShapedType::isDynamic(biasType.getDimSize(3)) ||
        ShapedType::isDynamic(inputType.getDimSize(2)))
      return rewriter.notifyMatchFailure(
          op, "requires f32 rows of a static width, one bias table and one "
              "batch of indices");
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    Location loc = op.getLoc();
    const int64_t width = biasType.getDimSize(3);

    // The selected rows, as many as there are indices: static when they are.
    const int64_t count = indicesType.hasStaticShape()
                              ? indicesType.getNumElements()
                              : ShapedType::kDynamic;
    auto flatType =
        RankedTensorType::get({count}, indicesType.getElementType());
    Value flat = tensor::CollapseShapeOp::create(
        rewriter, loc, flatType, op.getIndices(),
        SmallVector<ReassociationIndices>{{0, 1, 2, 3}});
    auto rowsType =
        RankedTensorType::get({1, 1, count, width}, inputType.getElementType());
    SmallVector<Value> dynamicCount;
    if (ShapedType::isDynamic(count))
      dynamicCount.push_back(tensor::DimOp::create(rewriter, loc, flat, 0));
    Value rowsInit =
        tensor::EmptyOp::create(rewriter, loc, rowsType.getShape(),
                                rowsType.getElementType(), dynamicCount);
    Value rows =
        hip::GatherOp::create(rewriter, loc, *context, op.getBias(), flat,
                              rowsInit, rewriter.getI64IntegerAttr(/*axis=*/2))
            .getResultTensors()
            .front();
    Value bias =
        reshapeTensor(rewriter, loc, rows, inputType,
                      {rewriter.getIndexAttr(1),
                       tensor::getMixedSize(rewriter, loc, op.getInput(), 1),
                       rewriter.getIndexAttr(inputType.getDimSize(2)),
                       rewriter.getIndexAttr(width)});
    Value init = createGgmlEmptyTensor(rewriter, loc, inputType, op.getInput());
    if (!init)
      return failure();
    rewriter.replaceOp(op, hip::AddOp::create(rewriter, loc, *context,
                                              op.getInput(), bias, init)
                               .getResultTensors()
                               .front());
    return success();
  }
};

} // namespace

void populateGgmlBasicConversionPatterns(RewritePatternSet &patterns) {
  patterns
      .add<AddToHip, AddIdToHip, SubToHip, MulToHip, DivToHip, GetRowsToHip>(
          patterns.getContext());
}

} // namespace hip
} // namespace mlir
