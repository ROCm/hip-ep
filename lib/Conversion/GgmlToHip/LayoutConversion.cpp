/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- LayoutConversion.cpp - Lower GGML layout operations ---------------===//
//
// GGML numbers dimensions from the contiguous dimension (ne[0]) outwards. The
// frontend reverses them into conventional MLIR outermost-to-innermost order.
// This file proves and lowers the resulting layout operations.
//
// Reshape and the supported subsets of view are metadata changes. Dense,
// offset-zero reinterprets become tensor.reshape. Constant-offset rectangular
// views of dense storage become tensor.extract_slice plus legal rank
// reassociation. Permute changes logical indexing, so it becomes a
// materializing hip.transpose. Aliases and byte layouts remain explicit until
// the lowering proves that a standard tensor or HIP operation preserves them.
//
//===----------------------------------------------------------------------===//

#include "GgmlToHipUtils.h"
#include "hip/Dialect/Ggml/IR/GgmlSymbols.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>

namespace mlir::hip {
namespace {

constexpr int64_t kGgmlRank = 4;

static bool checkedMultiply(int64_t lhs, int64_t rhs, int64_t &result) {
  if (lhs < 0 || rhs < 0) {
    return false;
  }
  if (lhs != 0 && rhs > std::numeric_limits<int64_t>::max() / lhs) {
    return false;
  }
  result = lhs * rhs;
  return true;
}

/// A deliberately bounded affine form used by ggml shape and byte-offset
/// metadata.  Constants have a null symbol and coefficient zero.  Supporting
/// one symbol is sufficient for the current dynamic token axis while keeping
/// the proof below linear and inspectable.
struct OneSymbolAffine {
  StringAttr symbol;
  int64_t coefficient = 0;
  int64_t offset = 0;
};

struct SymbolBounds {
  int64_t minimum = 0;
  int64_t maximum = 0;
};

static bool checkedSignedAdd(int64_t lhs, int64_t rhs, int64_t &result) {
  return !llvm::AddOverflow(lhs, rhs, result);
}

static bool checkedSignedMultiply(int64_t lhs, int64_t rhs, int64_t &result) {
  return !llvm::MulOverflow(lhs, rhs, result);
}

static std::optional<OneSymbolAffine>
parseOneSymbolAffine(Attribute attribute) {
  std::optional<mlir::ggml::ShapeExprView> view =
      mlir::ggml::getShapeExprView(attribute);
  if (!view) {
    return std::nullopt;
  }
  if (view->isConstant()) {
    return OneSymbolAffine{/*symbol=*/{}, /*coefficient=*/0,
                           /*offset=*/view->offset};
  }
  std::optional<std::pair<llvm::StringRef, int64_t>> term =
      view->getSingleTerm();
  if (!term) {
    return std::nullopt;
  }
  return OneSymbolAffine{StringAttr::get(attribute.getContext(), term->first),
                         term->second, view->offset};
}

static bool sameExpression(const OneSymbolAffine &lhs,
                           const OneSymbolAffine &rhs) {
  return lhs.symbol == rhs.symbol && lhs.coefficient == rhs.coefficient &&
         lhs.offset == rhs.offset;
}

static std::optional<OneSymbolAffine> addExpressions(const OneSymbolAffine &lhs,
                                                     const OneSymbolAffine &rhs,
                                                     int64_t rhsScale = 1) {
  if (lhs.symbol && rhs.symbol && lhs.symbol != rhs.symbol) {
    return std::nullopt;
  }
  int64_t rhsCoefficient = 0;
  int64_t rhsOffset = 0;
  int64_t coefficient = 0;
  int64_t offset = 0;
  if (!checkedSignedMultiply(rhs.coefficient, rhsScale, rhsCoefficient) ||
      !checkedSignedMultiply(rhs.offset, rhsScale, rhsOffset) ||
      !checkedSignedAdd(lhs.coefficient, rhsCoefficient, coefficient) ||
      !checkedSignedAdd(lhs.offset, rhsOffset, offset)) {
    return std::nullopt;
  }
  StringAttr symbol = lhs.symbol ? lhs.symbol : rhs.symbol;
  if (coefficient == 0) {
    symbol = {};
  }
  return OneSymbolAffine{symbol, coefficient, offset};
}

static std::optional<OneSymbolAffine>
multiplyExpression(const OneSymbolAffine &expression, int64_t factor) {
  int64_t coefficient = 0;
  int64_t offset = 0;
  if (!checkedSignedMultiply(expression.coefficient, factor, coefficient) ||
      !checkedSignedMultiply(expression.offset, factor, offset)) {
    return std::nullopt;
  }
  return OneSymbolAffine{coefficient == 0 ? StringAttr{} : expression.symbol,
                         coefficient, offset};
}

static std::optional<OneSymbolAffine>
multiplyExpressions(const OneSymbolAffine &lhs, const OneSymbolAffine &rhs) {
  if (lhs.coefficient != 0 && rhs.coefficient != 0) {
    return std::nullopt;
  }
  if (lhs.coefficient == 0) {
    return multiplyExpression(rhs, lhs.offset);
  }
  return multiplyExpression(lhs, rhs.offset);
}

static std::optional<OneSymbolAffine>
divideExpressionExactly(const OneSymbolAffine &expression, int64_t divisor) {
  if (divisor <= 0 || expression.coefficient % divisor != 0 ||
      expression.offset % divisor != 0) {
    return std::nullopt;
  }
  const int64_t coefficient = expression.coefficient / divisor;
  return OneSymbolAffine{coefficient == 0 ? StringAttr{} : expression.symbol,
                         coefficient, expression.offset / divisor};
}

static std::optional<SymbolBounds> getSymbolBounds(Operation *op,
                                                   StringAttr symbol) {
  if (!symbol) {
    return SymbolBounds{};
  }
  auto module = op->getParentOfType<ModuleOp>();
  std::string reason;
  auto symbols = ggml::readSymbolDeclarations(
      module ? module->getAttr("ggml.symbols") : Attribute{}, reason);
  if (failed(symbols))
    return std::nullopt;
  const ggml::SymbolDeclaration *selected =
      ggml::findSymbolDeclaration(*symbols, symbol.getValue());
  if (!selected || !selected->minimum || !selected->maximum)
    return std::nullopt;
  return SymbolBounds{*selected->minimum, *selected->maximum};
}

static std::optional<std::pair<int64_t, int64_t>>
getExpressionBounds(const OneSymbolAffine &expression,
                    const SymbolBounds &bounds) {
  const auto evaluate = [&](int64_t symbolValue) -> std::optional<int64_t> {
    int64_t product = 0;
    int64_t result = 0;
    if (!checkedSignedMultiply(expression.coefficient, symbolValue, product) ||
        !checkedSignedAdd(product, expression.offset, result)) {
      return std::nullopt;
    }
    return result;
  };
  std::optional<int64_t> atMinimum = evaluate(bounds.minimum);
  std::optional<int64_t> atMaximum = evaluate(bounds.maximum);
  if (!atMinimum || !atMaximum) {
    return std::nullopt;
  }
  return std::minmax(*atMinimum, *atMaximum);
}

static bool isProvablyNonNegative(const OneSymbolAffine &expression,
                                  const SymbolBounds &bounds) {
  std::optional<std::pair<int64_t, int64_t>> range =
      getExpressionBounds(expression, bounds);
  return range && range->first >= 0;
}

static bool isProvablyAtMost(const OneSymbolAffine &lhs,
                             const OneSymbolAffine &rhs,
                             const SymbolBounds &bounds) {
  std::optional<OneSymbolAffine> difference = addExpressions(rhs, lhs, -1);
  return difference && isProvablyNonNegative(*difference, bounds);
}

static std::optional<OneSymbolAffine>
getDimensionExpression(Value value, RankedTensorType type, int64_t dimension) {
  Attribute expression =
      getGgmlDimensionExpression(value, dimension, type.getRank());
  if (expression) {
    return parseOneSymbolAffine(expression);
  }
  if (!type.isDynamicDim(dimension)) {
    return OneSymbolAffine{/*symbol=*/{}, /*coefficient=*/0,
                           /*offset=*/type.getDimSize(dimension)};
  }
  return std::nullopt;
}

static std::optional<SmallVector<OneSymbolAffine>>
getDimensionExpressions(Value value, RankedTensorType type) {
  SmallVector<OneSymbolAffine> result;
  result.reserve(type.getRank());
  for (int64_t dimension = 0; dimension < type.getRank(); ++dimension) {
    std::optional<OneSymbolAffine> expression =
        getDimensionExpression(value, type, dimension);
    if (!expression) {
      return std::nullopt;
    }
    result.push_back(*expression);
  }
  return result;
}

static std::optional<OneSymbolAffine>
getElementCountExpression(ArrayRef<OneSymbolAffine> dimensions) {
  OneSymbolAffine result{/*symbol=*/{}, /*coefficient=*/0, /*offset=*/1};
  for (const OneSymbolAffine &dimension : dimensions) {
    std::optional<OneSymbolAffine> product =
        multiplyExpressions(result, dimension);
    if (!product) {
      return std::nullopt;
    }
    result = *product;
  }
  return result;
}

static bool mergeExpressionSymbol(StringAttr &symbol,
                                  const OneSymbolAffine &expression) {
  if (!expression.symbol) {
    return true;
  }
  if (symbol && symbol != expression.symbol) {
    return false;
  }
  symbol = expression.symbol;
  return true;
}

/// Prove dense logical iteration for a GGML rank-4 tensor. Strides attached to
/// dimensions whose maximum extent is one are intentionally ignored: GGML is
/// free to retain a parent stride for a singleton view axis, and that stride is
/// never used to address a second element.
static bool hasAffineDenseByteStrides(ArrayRef<Attribute> byteStrides,
                                      ArrayRef<OneSymbolAffine> ggmlDimensions,
                                      int64_t elementBytes, StringAttr symbol,
                                      const SymbolBounds &bounds) {
  if (byteStrides.size() != kGgmlRank || ggmlDimensions.size() != kGgmlRank ||
      elementBytes <= 0) {
    return false;
  }

  OneSymbolAffine expected{/*symbol=*/{}, /*coefficient=*/0,
                           /*offset=*/elementBytes};
  for (int64_t dimension = 0; dimension < kGgmlRank; ++dimension) {
    std::optional<OneSymbolAffine> actual =
        parseOneSymbolAffine(byteStrides[dimension]);
    std::optional<std::pair<int64_t, int64_t>> dimensionRange =
        getExpressionBounds(ggmlDimensions[dimension], bounds);
    std::optional<std::pair<int64_t, int64_t>> strideRange =
        actual ? getExpressionBounds(*actual, bounds) : std::nullopt;
    if (!actual || !dimensionRange || !strideRange || strideRange->first < 0) {
      return false;
    }
    if ((actual->symbol && actual->symbol != symbol) ||
        (ggmlDimensions[dimension].symbol &&
         ggmlDimensions[dimension].symbol != symbol)) {
      return false;
    }
    if (dimensionRange->second > 1 && !sameExpression(*actual, expected)) {
      return false;
    }
    std::optional<OneSymbolAffine> next =
        multiplyExpressions(expected, ggmlDimensions[dimension]);
    if (!next) {
      return false;
    }
    expected = *next;
  }
  return true;
}

static Value materializeExpression(ConversionPatternRewriter &rewriter,
                                   Location location,
                                   const OneSymbolAffine &expression,
                                   Value symbolValue) {
  if (expression.coefficient == 0) {
    return arith::ConstantIndexOp::create(rewriter, location,
                                          expression.offset);
  }
  Value coefficient = arith::ConstantIndexOp::create(rewriter, location,
                                                     expression.coefficient);
  Value scaled =
      arith::MulIOp::create(rewriter, location, symbolValue, coefficient);
  if (expression.offset == 0) {
    return scaled;
  }
  Value offset =
      arith::ConstantIndexOp::create(rewriter, location, expression.offset);
  return arith::AddIOp::create(rewriter, location, scaled, offset);
}

static bool expressionsMatchTensorType(ArrayRef<OneSymbolAffine> dimensions,
                                       RankedTensorType type) {
  if (dimensions.size() != static_cast<size_t>(type.getRank())) {
    return false;
  }
  for (int64_t dimension = 0; dimension < type.getRank(); ++dimension) {
    const OneSymbolAffine &expression = dimensions[dimension];
    if (type.isDynamicDim(dimension)) {
      if (expression.coefficient == 0) {
        return false;
      }
      continue;
    }
    if (expression.coefficient != 0 ||
        expression.offset != type.getDimSize(dimension)) {
      return false;
    }
  }
  return true;
}

static SmallVector<OneSymbolAffine>
reverseDimensions(ArrayRef<OneSymbolAffine> dimensions) {
  return SmallVector<OneSymbolAffine>(dimensions.rbegin(), dimensions.rend());
}

static bool hasAffineDenseByteStrides(Operation *op, Value value,
                                      ArrayRef<Attribute> byteStrides,
                                      RankedTensorType type) {
  std::optional<SmallVector<OneSymbolAffine>> dimensions =
      getDimensionExpressions(value, type);
  if (!dimensions || !expressionsMatchTensorType(*dimensions, type)) {
    return false;
  }

  StringAttr symbol;
  for (const OneSymbolAffine &expression : *dimensions) {
    if (!mergeExpressionSymbol(symbol, expression)) {
      return false;
    }
  }
  std::optional<SymbolBounds> bounds = getSymbolBounds(op, symbol);
  Type elementType = type.getElementType();
  const unsigned bitWidth =
      elementType.isIntOrFloat() ? elementType.getIntOrFloatBitWidth() : 0;
  if (!bounds || bitWidth == 0 || bitWidth % 8 != 0) {
    return false;
  }
  SmallVector<OneSymbolAffine> ggmlDimensions = reverseDimensions(*dimensions);
  return hasAffineDenseByteStrides(byteStrides, ggmlDimensions, bitWidth / 8,
                                   symbol, *bounds);
}

/// Lower the bounded affine subset of dense GGML views as a contiguous slice
/// of flattened storage followed by a shape restoration.  The proof accepts a
/// single graph symbol with a finite declared range and covers prefix/suffix,
/// last-row, and fixed-plane views.  It deliberately rejects nonlinear shape
/// products, unbounded symbols, and partial writable aliases.
static LogicalResult
lowerAffineContiguousView(mlir::ggml::ViewOp op, Value input,
                          ConversionPatternRewriter &rewriter) {
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
  if (!inputType || !resultType || inputType.getRank() != kGgmlRank ||
      resultType.getRank() != kGgmlRank) {
    return op.emitOpError(
        "affine rectangular view lowering requires rank-4 tensors");
  }
  if (inputType.getElementType() != resultType.getElementType()) {
    return op.emitOpError(
        "affine rectangular view lowering requires matching element types");
  }
  if (!hasDenseInputEvidence(op.getInput()) || !hasDenseOutputEvidence(op)) {
    return op.emitOpError(
        "affine rectangular view lowering requires proven dense input and "
        "result layouts");
  }

  Type elementType = inputType.getElementType();
  const unsigned bitWidth =
      elementType.isIntOrFloat() ? elementType.getIntOrFloatBitWidth() : 0;
  if (bitWidth == 0 || bitWidth % 8 != 0) {
    return op.emitOpError(
        "affine rectangular view lowering requires byte-addressable integer "
        "or floating-point elements");
  }
  const int64_t elementBytes = bitWidth / 8;

  std::optional<SmallVector<OneSymbolAffine>> inputDimensions =
      getDimensionExpressions(op.getInput(), inputType);
  std::optional<SmallVector<OneSymbolAffine>> resultDimensions =
      getDimensionExpressions(op.getResult(), resultType);
  if (!inputDimensions || !resultDimensions ||
      !expressionsMatchTensorType(*inputDimensions, inputType) ||
      !expressionsMatchTensorType(*resultDimensions, resultType)) {
    return op.emitOpError(
        "affine rectangular view lowering requires complete shape-expression "
        "metadata consistent with the tensor types");
  }

  Attribute inputStorageOffsetAttribute = getConvertedGgmlOffset(op.getInput());
  Attribute resultStorageOffsetAttribute =
      getConvertedGgmlOffset(op.getResult());
  std::optional<OneSymbolAffine> inputStorageOffset =
      parseOneSymbolAffine(inputStorageOffsetAttribute);
  std::optional<OneSymbolAffine> resultStorageOffset =
      parseOneSymbolAffine(resultStorageOffsetAttribute);
  std::optional<OneSymbolAffine> byteOffset =
      parseOneSymbolAffine(getConvertedGgmlOffset(op.getResult()));
  Attribute storageLengthAttribute =
      ggml::getProvenanceAttr(op.getInput(), "ggml.storage_byte_length");
  std::optional<OneSymbolAffine> storageLength =
      storageLengthAttribute ? parseOneSymbolAffine(storageLengthAttribute)
                             : std::optional<OneSymbolAffine>{};
  // That the result shares the input's storage root is not asked: `ggml.view`
  // is view-like, so its result views its input by definition.
  if (!inputStorageOffset || !resultStorageOffset || !byteOffset ||
      !sameExpression(*byteOffset, *resultStorageOffset)) {
    return op.emitOpError(
        "affine rectangular view lowering requires matching one-symbol "
        "byte_offset and storage_offset metadata");
  }

  StringAttr symbol;
  for (const OneSymbolAffine &expression : *inputDimensions) {
    if (!mergeExpressionSymbol(symbol, expression)) {
      return op.emitOpError(
          "affine rectangular view lowering does not support multiple symbols");
    }
  }
  for (const OneSymbolAffine &expression : *resultDimensions) {
    if (!mergeExpressionSymbol(symbol, expression)) {
      return op.emitOpError(
          "affine rectangular view lowering does not support multiple symbols");
    }
  }
  if (!mergeExpressionSymbol(symbol, *inputStorageOffset) ||
      !mergeExpressionSymbol(symbol, *resultStorageOffset)) {
    return op.emitOpError(
        "affine rectangular view lowering does not support multiple symbols");
  }
  if (storageLengthAttribute &&
      (!storageLength || !mergeExpressionSymbol(symbol, *storageLength))) {
    return op.emitOpError(
        "affine rectangular view has invalid or multi-symbol storage bounds");
  }
  if (!symbol) {
    return op.emitOpError(
        "affine rectangular view lowering requires one dynamic symbol");
  }

  std::optional<SymbolBounds> bounds = getSymbolBounds(op, symbol);
  if (!bounds) {
    return op.emitOpError()
           << "affine rectangular view lowering requires finite minimum and "
              "maximum bounds for symbol '"
           << symbol.getValue() << "'";
  }
  if (!isProvablyNonNegative(*inputStorageOffset, *bounds) ||
      !isProvablyNonNegative(*resultStorageOffset, *bounds)) {
    return op.emitOpError(
        "affine rectangular view storage offset can become negative");
  }

  for (const OneSymbolAffine &expression : *inputDimensions) {
    if (!isProvablyNonNegative(expression, *bounds)) {
      return op.emitOpError(
          "affine rectangular view input extent can become negative");
    }
  }
  for (const OneSymbolAffine &expression : *resultDimensions) {
    if (!isProvablyNonNegative(expression, *bounds)) {
      return op.emitOpError(
          "affine rectangular view result extent can become negative");
    }
  }

  SmallVector<OneSymbolAffine> inputGgmlDimensions =
      reverseDimensions(*inputDimensions);
  SmallVector<OneSymbolAffine> resultGgmlDimensions =
      reverseDimensions(*resultDimensions);
  ArrayRef<Attribute> inputByteStrides = getConvertedGgmlStrides(op.getInput());
  if (!hasAffineDenseByteStrides(inputByteStrides, inputGgmlDimensions,
                                 elementBytes, symbol, *bounds) ||
      !hasAffineDenseByteStrides(getConvertedGgmlStrides(op.getResult()),
                                 resultGgmlDimensions, elementBytes, symbol,
                                 *bounds)) {
    return op.emitOpError(
        "affine rectangular view strides do not prove dense logical storage");
  }

  std::optional<OneSymbolAffine> relativeByteOffset =
      addExpressions(*resultStorageOffset, *inputStorageOffset, -1);
  std::optional<OneSymbolAffine> relativeElementOffset =
      relativeByteOffset
          ? divideExpressionExactly(*relativeByteOffset, elementBytes)
          : std::nullopt;
  std::optional<OneSymbolAffine> inputElementCount =
      getElementCountExpression(*inputDimensions);
  std::optional<OneSymbolAffine> resultElementCount =
      getElementCountExpression(*resultDimensions);
  if (!relativeElementOffset || !inputElementCount || !resultElementCount) {
    return op.emitOpError(
        "affine rectangular view requires linear, element-aligned offset and "
        "cardinality expressions");
  }
  if (storageLength) {
    std::optional<OneSymbolAffine> inputByteCount =
        multiplyExpression(*inputElementCount, elementBytes);
    std::optional<OneSymbolAffine> resultByteCount =
        multiplyExpression(*resultElementCount, elementBytes);
    std::optional<OneSymbolAffine> inputEnd =
        inputByteCount ? addExpressions(*inputStorageOffset, *inputByteCount)
                       : std::nullopt;
    std::optional<OneSymbolAffine> resultEnd =
        resultByteCount ? addExpressions(*resultStorageOffset, *resultByteCount)
                        : std::nullopt;
    if (!inputEnd || !resultEnd ||
        !isProvablyNonNegative(*storageLength, *bounds) ||
        !isProvablyAtMost(*inputEnd, *storageLength, *bounds) ||
        !isProvablyAtMost(*resultEnd, *storageLength, *bounds)) {
      return op.emitOpError(
          "affine rectangular view exceeds its storage-root bounds");
    }
  }
  std::optional<OneSymbolAffine> sliceEnd =
      addExpressions(*relativeElementOffset, *resultElementCount);
  if (!sliceEnd || !isProvablyNonNegative(*relativeElementOffset, *bounds) ||
      !isProvablyNonNegative(*resultElementCount, *bounds) ||
      !isProvablyAtMost(*sliceEnd, *inputElementCount, *bounds)) {
    return op.emitOpError(
        "affine rectangular view offset and extent are not provably within "
        "the input storage bounds");
  }

  // The symbol is read back off an input extent that is a multiple of it. A
  // unit multiple is preferred; a flat buffer packing several parts end to
  // end -- a scan's outputs ahead of its state -- has only a larger one.
  int64_t anchorDimension = -1;
  OneSymbolAffine anchorExpression;
  for (int64_t dimension = 0; dimension < inputType.getRank(); ++dimension) {
    const OneSymbolAffine &expression = (*inputDimensions)[dimension];
    if (!inputType.isDynamicDim(dimension) || expression.symbol != symbol ||
        expression.coefficient <= 0)
      continue;
    if (anchorDimension < 0 || expression.coefficient == 1) {
      anchorDimension = dimension;
      anchorExpression = expression;
    }
    if (expression.coefficient == 1)
      break;
  }
  // A slice of a fixed input as long as a symbol - a cache's first n_kv
  // rows - reads it off an argument of the function that carries it.
  Value anchorSource = input;
  if (anchorDimension < 0)
    if (auto function = op->getParentOfType<func::FuncOp>())
      for (BlockArgument argument : function.getArguments()) {
        auto argumentType = dyn_cast<RankedTensorType>(argument.getType());
        if (!argumentType || argumentType.getRank() != kGgmlRank)
          continue;
        std::optional<SmallVector<OneSymbolAffine>> dimensions =
            getDimensionExpressions(argument, argumentType);
        for (int64_t dimension = 0; dimensions && dimension < kGgmlRank;
             ++dimension)
          if (argumentType.isDynamicDim(dimension) &&
              (*dimensions)[dimension].symbol == symbol &&
              (*dimensions)[dimension].coefficient == 1) {
            anchorSource = argument;
            anchorDimension = dimension;
            anchorExpression = (*dimensions)[dimension];
            break;
          }
        if (anchorDimension >= 0)
          break;
      }
  if (anchorDimension < 0) {
    return op.emitOpError()
           << "affine rectangular view requires an input dimension anchoring "
              "symbol '"
           << symbol.getValue() << "'";
  }

  Value anchor = tensor::DimOp::create(rewriter, op.getLoc(), anchorSource,
                                       anchorDimension);
  Value anchorOffset = arith::ConstantIndexOp::create(rewriter, op.getLoc(),
                                                      anchorExpression.offset);
  Value symbolValue =
      arith::SubIOp::create(rewriter, op.getLoc(), anchor, anchorOffset);
  if (anchorExpression.coefficient != 1) {
    symbolValue = arith::DivUIOp::create(
        rewriter, op.getLoc(), symbolValue,
        arith::ConstantIndexOp::create(rewriter, op.getLoc(),
                                       anchorExpression.coefficient));
  }

  const int64_t flatInputExtent = inputElementCount->coefficient == 0
                                      ? inputElementCount->offset
                                      : ShapedType::kDynamic;
  auto flatInputType = RankedTensorType::get({flatInputExtent}, elementType);
  Value flatInput = tensor::CollapseShapeOp::create(
      rewriter, op.getLoc(), flatInputType, input,
      SmallVector<ReassociationIndices>{{0, 1, 2, 3}});

  const int64_t flatResultExtent = resultElementCount->coefficient == 0
                                       ? resultElementCount->offset
                                       : ShapedType::kDynamic;
  auto flatResultType = RankedTensorType::get({flatResultExtent}, elementType);
  SmallVector<OpFoldResult> flatOffsets = {
      relativeElementOffset->coefficient == 0
          ? OpFoldResult(rewriter.getIndexAttr(relativeElementOffset->offset))
          : OpFoldResult(materializeExpression(
                rewriter, op.getLoc(), *relativeElementOffset, symbolValue))};
  SmallVector<OpFoldResult> flatSizes = {
      resultElementCount->coefficient == 0
          ? OpFoldResult(rewriter.getIndexAttr(resultElementCount->offset))
          : OpFoldResult(materializeExpression(
                rewriter, op.getLoc(), *resultElementCount, symbolValue))};
  SmallVector<OpFoldResult> flatStrides = {rewriter.getIndexAttr(1)};
  Value slice = tensor::ExtractSliceOp::create(
      rewriter, op.getLoc(), flatResultType, flatInput, flatOffsets, flatSizes,
      flatStrides);

  SmallVector<Value> resultShapeValues;
  resultShapeValues.reserve(kGgmlRank);
  for (const OneSymbolAffine &expression : *resultDimensions) {
    Value extent =
        materializeExpression(rewriter, op.getLoc(), expression, symbolValue);
    resultShapeValues.push_back(arith::IndexCastOp::create(
        rewriter, op.getLoc(), rewriter.getI64Type(), extent));
  }
  auto shapeType = RankedTensorType::get({kGgmlRank}, rewriter.getI64Type());
  Value resultShape = tensor::FromElementsOp::create(
      rewriter, op.getLoc(), shapeType, resultShapeValues);
  auto reshaped = tensor::ReshapeOp::create(rewriter, op.getLoc(), resultType,
                                            slice, resultShape);
  copyGgmlResultProvenanceAttrs(op, reshaped);
  reshaped->setAttr("ggml.contiguous", rewriter.getBoolAttr(true));
  rewriter.replaceOp(op, reshaped.getResult());
  return success();
}

static std::optional<int64_t> getStaticDimensionProduct(RankedTensorType type) {
  if (llvm::is_contained(type.getShape(), 0)) {
    return 0;
  }
  int64_t product = 1;
  for (int64_t dim : type.getShape()) {
    if (ShapedType::isDynamic(dim)) {
      continue;
    }
    if (!checkedMultiply(product, dim, product)) {
      return std::nullopt;
    }
  }
  return product;
}

static SmallVector<int64_t> getDynamicDimensions(RankedTensorType type) {
  SmallVector<int64_t> dimensions;
  for (int64_t i = 0; i < type.getRank(); ++i) {
    if (type.isDynamicDim(i)) {
      dimensions.push_back(i);
    }
  }
  return dimensions;
}

/// Decode either the canonical affine-expression form or the legacy
/// one-symbol form when it denotes exactly `scale * symbol`.
static std::optional<std::pair<StringAttr, int64_t>>
getSingleSymbolicScale(Attribute attribute) {
  std::optional<mlir::ggml::ShapeExprView> view =
      mlir::ggml::getShapeExprView(attribute);
  if (!view || view->offset != 0) {
    return std::nullopt;
  }
  std::optional<std::pair<llvm::StringRef, int64_t>> term =
      view->getSingleTerm();
  if (!term) {
    return std::nullopt;
  }
  return std::make_pair(StringAttr::get(attribute.getContext(), term->first),
                        term->second);
}

/// Validate a GGML byte-stride array against a dense rank-4 result layout.
/// The array is in GGML ne/nb order, hence dimension `i` corresponds to MLIR
/// dimension `rank - 1 - i`.  Dynamic strides emitted by the frontend are
/// dictionaries of the form `{scale = N, symbol = "..."}`.
static bool hasDenseByteStrides(ArrayRef<Attribute> strides,
                                RankedTensorType resultType) {
  if (resultType.getRank() != kGgmlRank ||
      static_cast<int64_t>(strides.size()) != kGgmlRank) {
    return false;
  }

  Type elementType = resultType.getElementType();
  if (!elementType.isIntOrFloat()) {
    return false;
  }
  unsigned bitWidth = elementType.getIntOrFloatBitWidth();
  if (bitWidth == 0 || bitWidth % 8 != 0) {
    return false;
  }

  int64_t scale = bitWidth / 8;
  bool containsDynamicExtent = false;
  // Whether the stride after the dynamic extent is still to be read: that
  // extent may be a multiple of its symbol (four rows per image block), whose
  // factor the first stride over it carries.
  bool absorbFactor = false;
  StringAttr dynamicSymbol;

  for (int64_t ggmlDim = 0; ggmlDim < kGgmlRank; ++ggmlDim) {
    Attribute stride = strides[ggmlDim];
    if (!containsDynamicExtent) {
      auto integer = dyn_cast<IntegerAttr>(stride);
      if (!integer || integer.getInt() != scale) {
        return false;
      }
    } else {
      auto symbolic = getSingleSymbolicScale(stride);
      if (symbolic && absorbFactor && symbolic->second % scale == 0)
        scale = symbolic->second;
      absorbFactor = false;
      if (!symbolic || symbolic->second != scale) {
        return false;
      }
      if (dynamicSymbol && dynamicSymbol != symbolic->first) {
        return false;
      }
      dynamicSymbol = symbolic->first;
    }

    int64_t mlirDim = kGgmlRank - 1 - ggmlDim;
    int64_t extent = resultType.getDimSize(mlirDim);
    if (ShapedType::isDynamic(extent)) {
      // The compact symbolic format currently models one dynamic dimension.
      if (containsDynamicExtent) {
        return false;
      }
      containsDynamicExtent = true;
      absorbFactor = true;
      continue;
    }
    if (!checkedMultiply(scale, extent, scale)) {
      return false;
    }
  }
  return true;
}

/// Materialize a rank-4 shape tensor for a cardinality-preserving reshape.
///
/// Supported dynamic shapes contain one varying dimension on each side and
/// equal static products.  In that case the output dynamic extent is exactly
/// the input dynamic extent.  More general multi-dynamic factorizations are
/// left illegal until the frontend carries explicit dimension SSA values;
/// guessing them from anonymous `?` dimensions would be unsound.
static FailureOr<Value>
buildSafeReshapeShape(Operation *op, Value input, RankedTensorType inputType,
                      RankedTensorType resultType,
                      ConversionPatternRewriter &rewriter) {
  if (inputType.getRank() != kGgmlRank || resultType.getRank() != kGgmlRank) {
    return failure();
  }
  if (inputType.getElementType() != resultType.getElementType()) {
    return failure();
  }

  std::optional<int64_t> inputStaticProduct =
      getStaticDimensionProduct(inputType);
  std::optional<int64_t> resultStaticProduct =
      getStaticDimensionProduct(resultType);
  if (!inputStaticProduct || !resultStaticProduct) {
    return failure();
  }

  SmallVector<int64_t> inputDynamic = getDynamicDimensions(inputType);
  SmallVector<int64_t> resultDynamic = getDynamicDimensions(resultType);
  Value resultDynamicExtent;

  if (inputDynamic.empty() && resultDynamic.empty()) {
    if (*inputStaticProduct != *resultStaticProduct) {
      return failure();
    }
  } else if (inputDynamic.size() == 1 && resultDynamic.size() == 1 &&
             *inputStaticProduct == *resultStaticProduct &&
             *inputStaticProduct != 0 &&
             haveEquivalentGgmlDimensionExtent(
                 op->getOperand(0), inputDynamic.front(), op->getResult(0),
                 resultDynamic.front())) {
    resultDynamicExtent = tensor::DimOp::create(rewriter, op->getLoc(), input,
                                                inputDynamic.front());
  } else {
    return failure();
  }

  SmallVector<Value> dimensions;
  dimensions.reserve(kGgmlRank);
  for (int64_t i = 0; i < kGgmlRank; ++i) {
    Value extent;
    if (resultType.isDynamicDim(i)) {
      extent = resultDynamicExtent;
    } else {
      extent = arith::ConstantIndexOp::create(rewriter, op->getLoc(),
                                              resultType.getDimSize(i));
    }
    dimensions.push_back(arith::IndexCastOp::create(
        rewriter, op->getLoc(), rewriter.getI64Type(), extent));
  }

  auto shapeType = RankedTensorType::get({kGgmlRank}, rewriter.getI64Type());
  return tensor::FromElementsOp::create(rewriter, op->getLoc(), shapeType,
                                        dimensions)
      .getResult();
}

static LogicalResult lowerDenseReshape(Operation *op, Value input,
                                       ArrayRef<Attribute> byteStrides,
                                       ConversionPatternRewriter &rewriter) {
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!inputType || !resultType) {
    return rewriter.notifyMatchFailure(op, "expected ranked tensor types");
  }
  if (inputType.getRank() != kGgmlRank || resultType.getRank() != kGgmlRank) {
    return rewriter.notifyMatchFailure(op,
                                       "requires fixed rank-4 tensor types");
  }
  if (!hasDenseOutputEvidence(op)) {
    return rewriter.notifyMatchFailure(
        op, "requires unambiguous ggml.contiguous = true evidence");
  }
  if (!hasDenseInputEvidence(op->getOperand(0))) {
    return rewriter.notifyMatchFailure(
        op, "input is not proven to have a dense logical layout");
  }
  if (!hasDenseByteStrides(byteStrides, resultType)) {
    return rewriter.notifyMatchFailure(
        op, "GGML byte strides do not prove a dense result layout");
  }
  if (inputType == resultType) {
    rewriter.replaceOp(op, input);
    return success();
  }

  FailureOr<Value> shape =
      buildSafeReshapeShape(op, input, inputType, resultType, rewriter);
  if (failed(shape)) {
    return rewriter.notifyMatchFailure(
        op, "cannot prove element cardinality for a dense rank-4 reshape");
  }

  auto reshape = tensor::ReshapeOp::create(rewriter, op->getLoc(), resultType,
                                           input, *shape);
  // Retain the proof for a following GGML view if dialect conversion visits
  // the producer first and remaps the consumer operand to this standard op.
  reshape->setAttr("ggml.contiguous", rewriter.getBoolAttr(true));
  rewriter.replaceOp(op, reshape.getResult());
  return success();
}

struct ReshapeConversion final : OpConversionPattern<mlir::ggml::ReshapeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(mlir::ggml::ReshapeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    return lowerDenseReshape(op, adaptor.getInput(),
                             getConvertedGgmlStrides(op.getResult()), rewriter);
  }
};

static bool checkedAdd(int64_t lhs, int64_t rhs, int64_t &result) {
  return !llvm::AddOverflow(lhs, rhs, result);
}

static bool haveEquivalentByteStride(Attribute lhs, Attribute rhs) {
  if (lhs == rhs) {
    return true;
  }
  auto lhsSymbolic = getSingleSymbolicScale(lhs);
  auto rhsSymbolic = getSingleSymbolicScale(rhs);
  return lhsSymbolic && rhsSymbolic &&
         lhsSymbolic->first == rhsSymbolic->first &&
         lhsSymbolic->second == rhsSymbolic->second;
}

/// A view of a dense input that reads a rectangle of it (a mixture of
/// experts' plane of one route, a slot of each token): a slice from the
/// coordinate its offset names, the dimensions it walks matched to the input's
/// by their strides, expanded back to rank four.
///
/// GGML collapses view-of-view chains: `byte_offset` and
/// `ggml.storage_offset` are absolute offsets from the storage root, while the
/// SSA operand is the immediate graph input. Therefore the slice origin must
/// be computed from the difference between the result and `source` storage
/// offsets. Using `byte_offset` directly would miscompile a nested view.
/// `source` is the GGML value the view reads, its operand or a value of the
/// operand's view chain, and `input` its converted value.
static LogicalResult
lowerStaticRectangularView(mlir::ggml::ViewOp op, Value source, Value input,
                           ConversionPatternRewriter &rewriter) {
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
  if (!inputType || !resultType || inputType.getRank() != kGgmlRank ||
      resultType.getRank() != kGgmlRank) {
    return op.emitOpError(
        "rectangular HIP view lowering requires rank-4 tensors");
  }
  if (inputType.getElementType() != resultType.getElementType()) {
    return op.emitOpError(
        "rectangular HIP view lowering requires matching element types");
  }
  if (!haveEquivalentGgmlDynamicExtent(op, source, inputType, resultType)) {
    return op.emitOpError("rectangular HIP view lowering requires equivalent "
                          "input and result dynamic shape expressions");
  }

  Type elementType = inputType.getElementType();
  const unsigned bitWidth =
      elementType.isIntOrFloat() ? elementType.getIntOrFloatBitWidth() : 0;
  if (bitWidth == 0 || bitWidth % 8 != 0) {
    return op.emitOpError(
        "rectangular HIP view lowering requires byte-addressable integer or "
        "floating-point elements");
  }
  const int64_t elementBytes = bitWidth / 8;

  Attribute resultOffset = getConvertedGgmlOffset(op.getResult());
  if (!resultOffset)
    resultOffset = op.getByteOffsetAttr();
  auto byteOffset = dyn_cast_or_null<IntegerAttr>(resultOffset);
  if (!byteOffset) {
    return op.emitOpError(
        "HIP lowering does not support symbolic GGML view byte offsets");
  }
  Attribute inputOffset = getConvertedGgmlOffset(source);
  // Legacy modules omitted the redundant zero storage offset on allocation
  // roots. Do not make the same assumption for a view-like source (a view, or
  // a reshape or permute of one) whose own provenance was dropped: it needs
  // its explicit absolute offset. `source` may be an ancestor of the operand
  // when the view chain was walked back to a dense value.
  if (!inputOffset &&
      !isa_and_nonnull<ViewLikeOpInterface>(source.getDefiningOp()))
    inputOffset = rewriter.getI64IntegerAttr(0);
  std::optional<int64_t> inputStorageOffset =
      mlir::ggml::getShapeExprConstant(inputOffset);
  std::optional<int64_t> resultStorageOffset =
      mlir::ggml::getShapeExprConstant(resultOffset);
  if (!inputStorageOffset || !resultStorageOffset) {
    return op.emitOpError(
        "rectangular HIP view lowering requires static input and result "
        "storage provenance");
  }
  // Sharing a storage root is not asked: `ggml.view` is view-like, so its
  // result views its input by definition.

  const int64_t inputAbsoluteOffset = *inputStorageOffset;
  const int64_t resultAbsoluteOffset = *resultStorageOffset;
  if (inputAbsoluteOffset < 0 || resultAbsoluteOffset < 0) {
    return op.emitOpError(
        "rectangular HIP view lowering requires non-negative storage "
        "offsets");
  }
  if (byteOffset.getInt() != resultAbsoluteOffset) {
    return op.emitOpError(
        "byte_offset must match the captured result storage offset");
  }
  if (resultAbsoluteOffset < inputAbsoluteOffset) {
    return op.emitOpError(
        "result storage offset precedes the immediate input storage offset");
  }

  const int64_t relativeByteOffset = resultAbsoluteOffset - inputAbsoluteOffset;
  if (relativeByteOffset % elementBytes != 0) {
    return op.emitOpError(
        "relative storage offset is not aligned to the element byte width");
  }

  ArrayRef<Attribute> inputByteStrides = getConvertedGgmlStrides(source);
  if (!hasDenseInputEvidence(source) ||
      !hasDenseByteStrides(inputByteStrides, inputType)) {
    return op.emitOpError(
        "rectangular HIP view lowering requires a proven dense input "
        "layout");
  }
  ArrayRef<Attribute> resultByteStrides =
      getConvertedGgmlStrides(op.getResult());
  if (resultByteStrides.empty() && op.getByteStrides()) {
    resultByteStrides = op.getByteStrides()->getValue();
  }
  if (static_cast<int64_t>(resultByteStrides.size()) != kGgmlRank) {
    return op.emitOpError(
        "rectangular HIP view lowering requires the result's byte strides");
  }
  if (resultType.hasStaticShape() && resultType.getNumElements() == 0) {
    std::optional<int64_t> inputElements = getStaticDimensionProduct(inputType);
    int64_t inputBytes = 0;
    if (!inputElements ||
        !checkedMultiply(*inputElements, elementBytes, inputBytes) ||
        relativeByteOffset > inputBytes) {
      return op.emitOpError(
          "empty view starts outside the immediate input tensor bounds");
    }
    Value empty =
        tensor::EmptyOp::create(rewriter, op.getLoc(), resultType.getShape(),
                                elementType, ValueRange{});
    rewriter.replaceOp(op, empty);
    return success();
  }

  // Decode the relative byte delta into a source coordinate. Work from the
  // innermost MLIR dimension outwards so offsets wholly contained in static
  // inner dimensions remain provable even when an outer dimension is dynamic.
  int64_t remainingElements = relativeByteOffset / elementBytes;
  SmallVector<int64_t> sourceOffsets(kGgmlRank, 0);
  for (int64_t dimension = kGgmlRank - 1; dimension >= 0; --dimension) {
    if (remainingElements == 0) {
      break;
    }
    const int64_t extent = inputType.getDimSize(dimension);
    if (ShapedType::isDynamic(extent)) {
      return op.emitOpError(
          "relative storage offset crosses a dynamic input dimension");
    }
    if (extent <= 0) {
      return op.emitOpError(
          "relative storage offset is outside the input tensor bounds");
    }
    sourceOffsets[dimension] = remainingElements % extent;
    remainingElements /= extent;
  }
  if (remainingElements != 0) {
    return op.emitOpError(
        "relative storage offset is outside the input tensor bounds");
  }

  // Prove that the decoded coordinate denotes the captured byte address. Any
  // nonzero coordinate must have a static source stride; otherwise equality
  // would depend on a runtime symbol and this bounded lowering must reject it.
  int64_t reconstructedOffset = 0;
  for (int64_t dimension : llvm::seq<int64_t>(kGgmlRank)) {
    const int64_t coordinate = sourceOffsets[dimension];
    if (coordinate == 0) {
      continue;
    }
    auto stride =
        dyn_cast<IntegerAttr>(inputByteStrides[kGgmlRank - 1 - dimension]);
    int64_t contribution = 0;
    if (!stride ||
        !checkedMultiply(coordinate, stride.getInt(), contribution) ||
        !checkedAdd(reconstructedOffset, contribution, reconstructedOffset)) {
      return op.emitOpError(
          "cannot statically prove the relative view byte address");
    }
  }
  if (reconstructedOffset != relativeByteOffset) {
    return op.emitOpError(
        "relative storage offset does not match the dense input layout");
  }

  // Match every varying result dimension to a source dimension with the same
  // captured byte stride, preserving dimension order. Unmatched source
  // dimensions are fixed at one element; a smaller matched extent is a prefix
  // slice. This covers both a mixture of experts' planes and a sort's prefix
  // without encoding either model or operation names. Static result
  // dimensions that each step by the next one's whole span read one source
  // dimension together (heads of a fused projection's row), and match it as
  // one.
  const auto resultStrideOf = [&](int64_t resultDimension) {
    return resultByteStrides[kGgmlRank - 1 - resultDimension];
  };
  const auto matchInputDimension = [&](int64_t resultExtent,
                                       Attribute resultStride,
                                       int64_t firstInputDimension) {
    for (int64_t inputDimension = firstInputDimension;
         inputDimension < kGgmlRank; ++inputDimension) {
      const int64_t inputExtent = inputType.getDimSize(inputDimension);
      if (inputExtent == 1 ||
          !haveEquivalentByteStride(
              resultStride, inputByteStrides[kGgmlRank - 1 - inputDimension])) {
        continue;
      }

      const bool resultDynamic = ShapedType::isDynamic(resultExtent);
      const bool inputDynamic = ShapedType::isDynamic(inputExtent);
      if (resultDynamic != inputDynamic) {
        continue;
      }
      if (!resultDynamic && resultExtent > inputExtent) {
        continue;
      }
      if (inputDynamic && sourceOffsets[inputDimension] != 0) {
        continue;
      }

      int64_t end = 0;
      if (!inputDynamic &&
          (!checkedAdd(sourceOffsets[inputDimension], resultExtent, end) ||
           end > inputExtent)) {
        continue;
      }
      return inputDimension;
    }
    return int64_t{-1};
  };

  SmallVector<int64_t> varyingResultDimensions;
  for (int64_t resultDimension = 0; resultDimension < kGgmlRank;
       ++resultDimension) {
    const int64_t resultExtent = resultType.getDimSize(resultDimension);
    if (resultExtent == 0) {
      return op.emitOpError(
          "rectangular HIP view lowering does not support empty results");
    }
    if (resultExtent != 1) {
      varyingResultDimensions.push_back(resultDimension);
    }
  }

  // Each matched group of result dimensions: its first and last dimension and
  // the extent of the source dimension it reads.
  struct MatchedGroup {
    int64_t first;
    int64_t last;
    int64_t extent;
  };
  SmallVector<MatchedGroup> matchedGroups;
  SmallVector<int64_t> sliceShape(kGgmlRank, 1);
  int64_t nextInputDimension = 0;
  for (size_t index = 0; index < varyingResultDimensions.size(); ++index) {
    const int64_t first = varyingResultDimensions[index];
    int64_t extent = resultType.getDimSize(first);
    int64_t matched =
        matchInputDimension(extent, resultStrideOf(first), nextInputDimension);
    size_t last = index;
    while (matched < 0 && last + 1 < varyingResultDimensions.size()) {
      const int64_t outer = varyingResultDimensions[last];
      const int64_t inner = varyingResultDimensions[last + 1];
      auto outerStride = dyn_cast<IntegerAttr>(resultStrideOf(outer));
      auto innerStride = dyn_cast<IntegerAttr>(resultStrideOf(inner));
      const int64_t innerExtent = resultType.getDimSize(inner);
      int64_t span = 0;
      if (ShapedType::isDynamic(extent) || ShapedType::isDynamic(innerExtent) ||
          !outerStride || !innerStride ||
          !checkedMultiply(innerStride.getInt(), innerExtent, span) ||
          span != outerStride.getInt() ||
          !checkedMultiply(extent, innerExtent, extent)) {
        break;
      }
      ++last;
      matched = matchInputDimension(extent, innerStride, nextInputDimension);
    }
    if (matched < 0) {
      return op.emitOpError(
          "view strides do not describe an order-preserving rectangular "
          "slice of the input");
    }

    sliceShape[matched] = extent;
    matchedGroups.push_back({first, varyingResultDimensions[last], extent});
    nextInputDimension = matched + 1;
    index = last;
  }

  // Check every fixed and varying source dimension. A dynamic source
  // dimension must be carried through in full; selecting one element from an
  // unconstrained dynamic extent would not have a static bounds proof.
  for (int64_t dimension : llvm::seq<int64_t>(kGgmlRank)) {
    const int64_t inputExtent = inputType.getDimSize(dimension);
    const int64_t sliceExtent = sliceShape[dimension];
    if (ShapedType::isDynamic(inputExtent)) {
      if (!ShapedType::isDynamic(sliceExtent) ||
          sourceOffsets[dimension] != 0) {
        return op.emitOpError(
            "cannot statically prove rectangular view bounds for a dynamic "
            "input dimension");
      }
      continue;
    }
    int64_t end = 0;
    if (inputExtent <= 0 ||
        !checkedAdd(sourceOffsets[dimension], sliceExtent, end) ||
        end > inputExtent) {
      return op.emitOpError("rectangular view exceeds the input tensor bounds");
    }
  }

  SmallVector<OpFoldResult> offsets;
  SmallVector<OpFoldResult> sizes;
  SmallVector<OpFoldResult> strides(kGgmlRank, rewriter.getIndexAttr(1));
  offsets.reserve(kGgmlRank);
  sizes.reserve(kGgmlRank);
  for (int64_t dimension : llvm::seq<int64_t>(kGgmlRank)) {
    offsets.push_back(rewriter.getIndexAttr(sourceOffsets[dimension]));
    if (ShapedType::isDynamic(sliceShape[dimension])) {
      sizes.push_back(
          tensor::DimOp::create(rewriter, op.getLoc(), input, dimension)
              .getResult());
    } else {
      sizes.push_back(rewriter.getIndexAttr(sliceShape[dimension]));
    }
  }

  // Rank-reduce all fixed unit dimensions directly in extract_slice. This
  // avoids collapsing a potentially strided plane after extraction. Expand
  // the logical dimensions back to GGML's rank-4 result using groups that each
  // contain exactly one matched group of dimensions.
  if (matchedGroups.empty()) {
    rewriter.replaceOpWithNewOp<tensor::ExtractSliceOp>(
        op, resultType, input, offsets, sizes, strides);
    return success();
  }

  SmallVector<int64_t> reducedShape;
  reducedShape.reserve(matchedGroups.size());
  for (const MatchedGroup &group : matchedGroups) {
    reducedShape.push_back(group.extent);
  }
  auto reducedType =
      RankedTensorType::get(reducedShape, resultType.getElementType());
  Value slice = tensor::ExtractSliceOp::create(
      rewriter, op.getLoc(), reducedType, input, offsets, sizes, strides);
  if (reducedType == resultType) {
    rewriter.replaceOp(op, slice);
    return success();
  }

  SmallVector<ReassociationIndices> reassociation;
  reassociation.reserve(matchedGroups.size());
  SmallVector<OpFoldResult> outputShape(kGgmlRank);
  int64_t groupStart = 0;
  for (size_t index : llvm::seq<size_t>(matchedGroups.size())) {
    const int64_t groupEnd = index + 1 < matchedGroups.size()
                                 ? matchedGroups[index + 1].first - 1
                                 : kGgmlRank - 1;
    ReassociationIndices group;
    for (int64_t dimension :
         llvm::seq_inclusive<int64_t>(groupStart, groupEnd)) {
      group.push_back(dimension);
      // A dynamic dimension is a group of its own: its extent is the slice's.
      outputShape[dimension] =
          resultType.isDynamicDim(dimension)
              ? OpFoldResult(
                    tensor::DimOp::create(rewriter, op.getLoc(), slice, index)
                        .getResult())
              : OpFoldResult(
                    rewriter.getIndexAttr(resultType.getDimSize(dimension)));
    }
    reassociation.push_back(std::move(group));
    groupStart = groupEnd + 1;
  }

  Value expanded = tensor::ExpandShapeOp::create(
      rewriter, op.getLoc(), resultType, slice, reassociation, outputShape);
  rewriter.replaceOp(op, expanded);
  return success();
}

/// Whether a view of fewer elements than its input reads the input's leading
/// rows whole: every dimension it shortens has only whole dimensions inside it.
static bool readsContiguousLeadingBlock(RankedTensorType inputType,
                                        RankedTensorType resultType) {
  if (inputType.getRank() != resultType.getRank()) {
    return false;
  }
  for (int64_t dimension = 0; dimension < inputType.getRank(); ++dimension) {
    const int64_t inputExtent = inputType.getDimSize(dimension);
    const int64_t resultExtent = resultType.getDimSize(dimension);
    if (ShapedType::isDynamic(inputExtent) ||
        ShapedType::isDynamic(resultExtent) || resultExtent == inputExtent) {
      continue;
    }
    // MLIR reverses GGML's dimension order, so inner dimensions follow this
    // one.
    for (int64_t inner = dimension + 1; inner < inputType.getRank(); ++inner) {
      if (inputType.getDimSize(inner) != resultType.getDimSize(inner)) {
        return false;
      }
    }
  }
  return true;
}

/// A view from the input's first element, walking the input's own strides
/// (a sort's first k indices of each row): a slice of the input from zero.
static Value tryLowerPrefixSlice(mlir::ggml::ViewOp op, Value input,
                                 RankedTensorType inputType,
                                 RankedTensorType resultType,
                                 ConversionPatternRewriter &rewriter) {
  if (inputType == resultType || inputType.getRank() != kGgmlRank ||
      resultType.getRank() != kGgmlRank ||
      inputType.getElementType() != resultType.getElementType() ||
      !hasDenseInputEvidence(op.getInput()))
    return {};
  ArrayRef<Attribute> strides = getConvertedGgmlStrides(op.getResult());
  if (!hasDenseByteStrides(strides, inputType) &&
      !(hasDenseByteStrides(strides, resultType) &&
        readsContiguousLeadingBlock(inputType, resultType)))
    return {};
  SmallVector<OpFoldResult> offsets(kGgmlRank, rewriter.getIndexAttr(0));
  SmallVector<OpFoldResult> sizes;
  SmallVector<OpFoldResult> unitStrides(kGgmlRank, rewriter.getIndexAttr(1));
  for (int64_t dimension = 0; dimension < kGgmlRank; ++dimension) {
    const int64_t inputExtent = inputType.getDimSize(dimension);
    const int64_t resultExtent = resultType.getDimSize(dimension);
    if (ShapedType::isDynamic(resultExtent)) {
      if (!ShapedType::isDynamic(inputExtent))
        return {};
      sizes.push_back(
          tensor::DimOp::create(rewriter, op.getLoc(), input, dimension)
              .getResult());
      continue;
    }
    if (!ShapedType::isDynamic(inputExtent) && resultExtent > inputExtent)
      return {};
    sizes.push_back(rewriter.getIndexAttr(resultExtent));
  }
  return tensor::ExtractSliceOp::create(rewriter, op.getLoc(), resultType,
                                        input, offsets, sizes, unitStrides);
}

/// Whether a view's varying dimensions read its input's dimensions in order:
/// each as one input dimension of its stride and at least its extent, or,
/// with the dimensions inside it that it steps over whole (heads of one
/// row), as one together - what a rectangle of the input is.
static bool stepsAsInputDimensions(mlir::ggml::ViewOp op,
                                   RankedTensorType inputType,
                                   RankedTensorType resultType) {
  ArrayRef<Attribute> inputStrides = getConvertedGgmlStrides(op.getInput());
  ArrayRef<Attribute> resultStrides = getConvertedGgmlStrides(op.getResult());
  if (inputStrides.size() != kGgmlRank || resultStrides.size() != kGgmlRank)
    return true;
  SmallVector<int64_t> varying;
  for (int64_t dimension = 0; dimension < kGgmlRank; ++dimension)
    if (resultType.getDimSize(dimension) != 1)
      varying.push_back(dimension);
  const auto strideOf = [&](int64_t dimension) {
    return resultStrides[kGgmlRank - 1 - dimension];
  };
  const auto matches = [&](int64_t extent, Attribute stride) {
    for (int64_t input = 0; input < kGgmlRank; ++input) {
      const int64_t inputExtent = inputType.getDimSize(input);
      if (inputExtent == 1 ||
          !haveEquivalentByteStride(stride,
                                    inputStrides[kGgmlRank - 1 - input]))
        continue;
      if (ShapedType::isDynamic(extent) || ShapedType::isDynamic(inputExtent))
        return ShapedType::isDynamic(extent) ==
               ShapedType::isDynamic(inputExtent);
      return extent <= inputExtent;
    }
    return false;
  };
  for (size_t index = 0; index < varying.size(); ++index) {
    int64_t extent = resultType.getDimSize(varying[index]);
    bool found = matches(extent, strideOf(varying[index]));
    size_t last = index;
    while (!found && last + 1 < varying.size()) {
      auto outer = dyn_cast<IntegerAttr>(strideOf(varying[last]));
      auto inner = dyn_cast<IntegerAttr>(strideOf(varying[last + 1]));
      const int64_t innerExtent = resultType.getDimSize(varying[last + 1]);
      if (!outer || !inner || ShapedType::isDynamic(extent) ||
          ShapedType::isDynamic(innerExtent) ||
          outer.getInt() != inner.getInt() * innerExtent)
        break;
      extent *= innerExtent;
      ++last;
      found = matches(extent, strideOf(varying[last]));
    }
    if (!found)
      return false;
    index = last;
  }
  return true;
}

/// A dense view of a dense input at a fixed offset (the states a gated delta
/// rule's packed result holds after its attention rows): the input's
/// elements from there on, as many as the view holds, in the view's extents.
static Value tryLowerContiguousRange(mlir::ggml::ViewOp op, Value input,
                                     ConversionPatternRewriter &rewriter) {
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
  if (!inputType || !resultType || inputType.getRank() != kGgmlRank ||
      resultType.getRank() != kGgmlRank || !resultType.hasStaticShape() ||
      inputType.getElementType() != resultType.getElementType() ||
      !hasDenseInputEvidence(op.getInput()) ||
      !hasDenseByteStrides(getConvertedGgmlStrides(op.getInput()), inputType) ||
      !hasDenseByteStrides(getConvertedGgmlStrides(op.getResult()),
                           resultType))
    return {};
  Type element = inputType.getElementType();
  const unsigned bitWidth =
      element.isIntOrFloat() ? element.getIntOrFloatBitWidth() : 0;
  if (bitWidth == 0 || bitWidth % 8 != 0)
    return {};
  const int64_t elementBytes = bitWidth / 8;
  std::optional<int64_t> inputOffset =
      mlir::ggml::getShapeExprConstant(getConvertedGgmlOffset(op.getInput()));
  if (!inputOffset && !op.getInput().getDefiningOp<mlir::ggml::ViewOp>())
    inputOffset = 0;
  std::optional<int64_t> resultOffset =
      mlir::ggml::getShapeExprConstant(getConvertedGgmlOffset(op.getResult()));
  if (!inputOffset || !resultOffset || *resultOffset < *inputOffset ||
      (*resultOffset - *inputOffset) % elementBytes != 0)
    return {};
  const int64_t offset = (*resultOffset - *inputOffset) / elementBytes;
  const int64_t elements = resultType.getNumElements();
  std::optional<int64_t> inputElements = getStaticDimensionProduct(inputType);
  if (!inputType.hasStaticShape() || !inputElements ||
      offset + elements > *inputElements)
    return {};
  const Location loc = op.getLoc();
  Value flat = tensor::CollapseShapeOp::create(
      rewriter, loc, RankedTensorType::get({*inputElements}, element), input,
      SmallVector<ReassociationIndices>{{0, 1, 2, 3}});
  Value range = tensor::ExtractSliceOp::create(
      rewriter, loc, RankedTensorType::get({elements}, element), flat,
      ArrayRef<OpFoldResult>{rewriter.getIndexAttr(offset)},
      ArrayRef<OpFoldResult>{rewriter.getIndexAttr(elements)},
      ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1)});
  return tensor::ExpandShapeOp::create(
      rewriter, loc, resultType, range,
      SmallVector<ReassociationIndices>{{0, 1, 2, 3}});
}

/// A view of a dense input at a fixed offset whose strides nest - each a
/// multiple of the next smaller one (a head's query, the first half of each
/// head's interleaved query and gate) - as a rectangle of the input's
/// elements laid out by those strides: the elements flattened, split by the
/// strides, sliced. The outermost split may be as long as a dynamic extent of
/// the input, which the view's outermost dimension then is.
static Value tryLowerNestedStrideView(mlir::ggml::ViewOp op, Value input,
                                      ConversionPatternRewriter &rewriter) {
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
  if (!inputType || !resultType || inputType.getRank() != kGgmlRank ||
      resultType.getRank() != kGgmlRank ||
      inputType.getElementType() != resultType.getElementType() ||
      !hasDenseInputEvidence(op.getInput()) ||
      !hasDenseByteStrides(getConvertedGgmlStrides(op.getInput()), inputType))
    return {};
  Type element = inputType.getElementType();
  const unsigned bitWidth =
      element.isIntOrFloat() ? element.getIntOrFloatBitWidth() : 0;
  if (bitWidth == 0 || bitWidth % 8 != 0)
    return {};
  const int64_t elementBytes = bitWidth / 8;
  std::optional<int64_t> inputOffset =
      mlir::ggml::getShapeExprConstant(getConvertedGgmlOffset(op.getInput()));
  if (!inputOffset && !op.getInput().getDefiningOp<mlir::ggml::ViewOp>())
    inputOffset = 0;
  std::optional<int64_t> resultOffset =
      mlir::ggml::getShapeExprConstant(getConvertedGgmlOffset(op.getResult()));
  if (!inputOffset || !resultOffset || *resultOffset < *inputOffset ||
      (*resultOffset - *inputOffset) % elementBytes != 0)
    return {};
  int64_t offset = (*resultOffset - *inputOffset) / elementBytes;

  // The varying dimensions, outermost first, and their element strides.
  ArrayRef<Attribute> resultStrides = getConvertedGgmlStrides(op.getResult());
  if (resultStrides.size() != kGgmlRank)
    return {};
  SmallVector<int64_t> dimensions, strides;
  for (int64_t dimension = 0; dimension < kGgmlRank; ++dimension) {
    if (resultType.getDimSize(dimension) == 1)
      continue;
    auto stride =
        dyn_cast<IntegerAttr>(resultStrides[kGgmlRank - 1 - dimension]);
    if (!stride || stride.getInt() <= 0 || stride.getInt() % elementBytes)
      return {};
    dimensions.push_back(dimension);
    strides.push_back(stride.getInt() / elementBytes);
  }
  if (dimensions.empty())
    return {};
  for (size_t i = 1; i < strides.size(); ++i)
    if (strides[i] >= strides[i - 1] || strides[i - 1] % strides[i] != 0)
      return {};
  // Only the outermost varying dimension may vary with the request.
  for (size_t i = 1; i < dimensions.size(); ++i)
    if (resultType.isDynamicDim(dimensions[i]))
      return {};

  // The input's elements: a static part, times the one dynamic extent.
  int64_t staticElements = 1;
  int64_t dynamicDimension = -1;
  for (int64_t dimension = 0; dimension < kGgmlRank; ++dimension) {
    if (inputType.isDynamicDim(dimension)) {
      if (dynamicDimension >= 0)
        return {};
      dynamicDimension = dimension;
      continue;
    }
    if (!checkedMultiply(staticElements, inputType.getDimSize(dimension),
                         staticElements))
      return {};
  }
  // The splits: the outermost as many as the outermost stride goes into the
  // elements, then each stride into the one above it, then the elements
  // below the smallest stride.
  SmallVector<int64_t> radices{ShapedType::kDynamic};
  for (size_t i = 1; i < strides.size(); ++i)
    radices.push_back(strides[i - 1] / strides[i]);
  const bool below = strides.back() > 1;
  if (below)
    radices.push_back(strides.back());
  const Location loc = op.getLoc();
  Value outer;
  if (dynamicDimension >= 0) {
    // The outermost split is the dynamic extent itself, which the view's
    // outermost dimension carries whole.
    if (staticElements != strides.front() || offset >= strides.front() ||
        !resultType.isDynamicDim(dimensions.front()) ||
        !haveEquivalentGgmlDimensionExtent(op.getInput(), dynamicDimension,
                                           op.getResult(), dimensions.front()))
      return {};
    outer = tensor::DimOp::create(rewriter, loc, input, dynamicDimension);
  } else {
    if (staticElements % strides.front() != 0 ||
        resultType.isDynamicDim(dimensions.front()))
      return {};
    radices.front() = staticElements / strides.front();
  }

  // The offset's coordinate in each split, and the view's extent there.
  SmallVector<int64_t> coordinates(radices.size()), extents(radices.size(), 1);
  int64_t remaining = offset;
  if (below) {
    coordinates.back() = remaining % strides.back();
    remaining /= strides.back();
  }
  for (size_t i = strides.size(); i-- > 0;) {
    const int64_t radix = radices[i];
    coordinates[i] = i == 0 ? remaining : remaining % radix;
    remaining = i == 0 ? 0 : remaining / radix;
    extents[i] = resultType.getDimSize(dimensions[i]);
    if (!ShapedType::isDynamic(radix) &&
        (coordinates[i] + extents[i] > radix))
      return {};
  }
  if (dynamicDimension >= 0 && coordinates.front() != 0)
    return {};

  // input -> [elements] -> the splits -> the slice -> the view's extents.
  ReassociationIndices all;
  for (int64_t dimension = 0; dimension < kGgmlRank; ++dimension)
    all.push_back(dimension);
  Value flat = tensor::CollapseShapeOp::create(
      rewriter, loc,
      RankedTensorType::get(
          {dynamicDimension >= 0 ? ShapedType::kDynamic : staticElements},
          element),
      input, SmallVector<ReassociationIndices>{all});
  ReassociationIndices splitAll;
  SmallVector<OpFoldResult> splitShape;
  for (size_t i = 0; i < radices.size(); ++i) {
    splitAll.push_back(static_cast<int64_t>(i));
    splitShape.push_back(ShapedType::isDynamic(radices[i])
                             ? OpFoldResult(outer)
                             : OpFoldResult(rewriter.getIndexAttr(radices[i])));
  }
  Value split = tensor::ExpandShapeOp::create(
      rewriter, loc, RankedTensorType::get(radices, element), flat,
      SmallVector<ReassociationIndices>{splitAll}, splitShape);
  SmallVector<int64_t> sliceShape;
  SmallVector<OpFoldResult> offsets, sizes;
  for (size_t i = 0; i < radices.size(); ++i) {
    offsets.push_back(rewriter.getIndexAttr(coordinates[i]));
    sizes.push_back(ShapedType::isDynamic(extents[i])
                        ? OpFoldResult(outer)
                        : OpFoldResult(rewriter.getIndexAttr(extents[i])));
    if (i < strides.size())
      sliceShape.push_back(extents[i]);
  }
  Value slice = tensor::ExtractSliceOp::create(
      rewriter, loc, RankedTensorType::get(sliceShape, element), split,
      offsets, sizes,
      SmallVector<OpFoldResult>(radices.size(), rewriter.getIndexAttr(1)));
  // Each varying dimension takes the unit dimensions before it, the last
  // also those after it.
  SmallVector<ReassociationIndices> groups;
  SmallVector<OpFoldResult> resultShape;
  int64_t next = 0;
  for (size_t i = 0; i < dimensions.size(); ++i) {
    const int64_t end =
        i + 1 < dimensions.size() ? dimensions[i] : kGgmlRank - 1;
    ReassociationIndices group;
    for (; next <= end; ++next)
      group.push_back(next);
    groups.push_back(std::move(group));
  }
  for (int64_t dimension = 0; dimension < kGgmlRank; ++dimension)
    resultShape.push_back(
        resultType.isDynamicDim(dimension)
            ? OpFoldResult(outer)
            : OpFoldResult(
                  rewriter.getIndexAttr(resultType.getDimSize(dimension))));
  return tensor::ExpandShapeOp::create(rewriter, loc, resultType, slice, groups,
                                       resultShape);
}

/// A view of overlapping windows along the rows of a dense input [1, 1, C,
/// L] (llama.cpp keeping a convolution's state after each of a step's last
/// tokens): GGML [n, W, C, 1] where both the n columns of a window and the W
/// windows step by one element - window w is columns start + w ... start +
/// w + n - 1. Each column of the windows is a slice of the rows; the n
/// slices stacked. The windows begin at a fixed column, or end at the rows'
/// end.
static Value tryLowerWindowView(mlir::ggml::ViewOp op, Value input,
                                ConversionPatternRewriter &rewriter) {
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
  if (!inputType || !resultType || inputType.getRank() != kGgmlRank ||
      resultType.getRank() != kGgmlRank ||
      inputType.getElementType() != resultType.getElementType() ||
      inputType.getDimSize(0) != 1 || inputType.getDimSize(1) != 1 ||
      resultType.getDimSize(0) != 1 || !hasDenseInputEvidence(op.getInput()))
    return {};
  const int64_t columns = resultType.getDimSize(3);
  const int64_t windows = resultType.getDimSize(2);
  const int64_t channels = resultType.getDimSize(1);
  if (ShapedType::isDynamic(columns) || columns <= 0 ||
      (!ShapedType::isDynamic(windows) && windows <= 0) ||
      channels != inputType.getDimSize(2) || ShapedType::isDynamic(channels))
    return {};
  Type element = inputType.getElementType();
  const unsigned bitWidth =
      element.isIntOrFloat() ? element.getIntOrFloatBitWidth() : 0;
  if (bitWidth == 0 || bitWidth % 8 != 0)
    return {};
  const int64_t elementBytes = bitWidth / 8;
  ArrayRef<Attribute> inputStrides = getConvertedGgmlStrides(op.getInput());
  ArrayRef<Attribute> resultStrides = getConvertedGgmlStrides(op.getResult());
  if (inputStrides.size() != kGgmlRank || resultStrides.size() != kGgmlRank)
    return {};
  auto columnStride = dyn_cast<IntegerAttr>(resultStrides[0]);
  auto windowStride = dyn_cast<IntegerAttr>(resultStrides[1]);
  if (!columnStride || !windowStride ||
      columnStride.getInt() != elementBytes ||
      windowStride.getInt() != elementBytes ||
      !haveEquivalentByteStride(resultStrides[2], inputStrides[1]))
    return {};
  // Where the windows begin, in elements of a row.
  std::optional<OneSymbolAffine> inputOffset =
      parseOneSymbolAffine(getConvertedGgmlOffset(op.getInput()));
  if (!inputOffset && !op.getInput().getDefiningOp<mlir::ggml::ViewOp>())
    inputOffset = OneSymbolAffine{};
  std::optional<OneSymbolAffine> resultOffset =
      parseOneSymbolAffine(getConvertedGgmlOffset(op.getResult()));
  std::optional<OneSymbolAffine> relativeBytes =
      inputOffset && resultOffset
          ? addExpressions(*resultOffset, *inputOffset, -1)
          : std::nullopt;
  std::optional<OneSymbolAffine> start =
      relativeBytes ? divideExpressionExactly(*relativeBytes, elementBytes)
                    : std::nullopt;
  std::optional<SmallVector<OneSymbolAffine>> inputDimensions =
      getDimensionExpressions(op.getInput(), inputType);
  if (!start || !inputDimensions)
    return {};
  const Location loc = op.getLoc();
  // As many windows as the request makes: those that end at the rows' end,
  // from a fixed column.
  std::optional<SmallVector<OneSymbolAffine>> resultDimensions =
      getDimensionExpressions(op.getResult(), resultType);
  if (ShapedType::isDynamic(windows)) {
    std::optional<OneSymbolAffine> toEnd =
        addExpressions(inputDimensions->back(),
                       OneSymbolAffine{StringAttr(), 0,
                                       start->offset + columns - 1},
                       -1);
    if (start->symbol || !resultDimensions || !toEnd ||
        !sameExpression((*resultDimensions)[2], *toEnd))
      return {};
  }
  const OpFoldResult windowCount =
      ShapedType::isDynamic(windows)
          ? OpFoldResult(arith::SubIOp::create(
                             rewriter, loc,
                             tensor::DimOp::create(rewriter, loc, input, 3),
                             arith::ConstantIndexOp::create(
                                 rewriter, loc, start->offset + columns - 1))
                             .getResult())
          : OpFoldResult(rewriter.getIndexAttr(windows));
  Value first;
  const int64_t span = ShapedType::isDynamic(windows) ? 0
                                                      : windows + columns - 1;
  if (!start->symbol) {
    if (start->offset < 0 ||
        (span > 0 && !inputType.isDynamicDim(3) &&
         start->offset + span > inputType.getDimSize(3)))
      return {};
    first = arith::ConstantIndexOp::create(rewriter, loc, start->offset);
  } else {
    if (span == 0)
      return {};
    // Ending at the rows' end: the first column is their length less the span.
    std::optional<OneSymbolAffine> fromEnd =
        addExpressions(inputDimensions->back(),
                       OneSymbolAffine{StringAttr(), 0, span}, -1);
    if (!fromEnd || !sameExpression(*fromEnd, *start))
      return {};
    first = arith::SubIOp::create(
        rewriter, loc, tensor::DimOp::create(rewriter, loc, input, 3),
        arith::ConstantIndexOp::create(rewriter, loc, span));
  }
  auto sliceType = RankedTensorType::get({channels, windows}, element);
  auto columnType = RankedTensorType::get({1, channels, windows, 1}, element);
  SmallVector<Value> parts;
  for (int64_t column = 0; column < columns; ++column) {
    Value at = arith::AddIOp::create(
        rewriter, loc, first,
        arith::ConstantIndexOp::create(rewriter, loc, column));
    Value slice = tensor::ExtractSliceOp::create(
        rewriter, loc, sliceType, input,
        SmallVector<OpFoldResult>{rewriter.getIndexAttr(0),
                                  rewriter.getIndexAttr(0),
                                  rewriter.getIndexAttr(0), OpFoldResult(at)},
        SmallVector<OpFoldResult>{rewriter.getIndexAttr(1),
                                  rewriter.getIndexAttr(1),
                                  rewriter.getIndexAttr(channels), windowCount},
        SmallVector<OpFoldResult>(kGgmlRank, rewriter.getIndexAttr(1)));
    parts.push_back(tensor::ExpandShapeOp::create(
        rewriter, loc, columnType, slice,
        SmallVector<ReassociationIndices>{{0, 1}, {2, 3}},
        SmallVector<OpFoldResult>{rewriter.getIndexAttr(1),
                                  rewriter.getIndexAttr(channels), windowCount,
                                  rewriter.getIndexAttr(1)}));
  }
  if (parts.size() == 1)
    return parts.front();
  return tensor::ConcatOp::create(rewriter, loc, resultType, /*dim=*/3, parts);
}

/// The value of `symbol` at run time, read off an argument of the function
/// one of whose extents is it.
static Value readSymbolFromArguments(Operation *op, StringAttr symbol,
                                     ConversionPatternRewriter &rewriter) {
  auto function = op->getParentOfType<func::FuncOp>();
  if (!function)
    return {};
  for (BlockArgument argument : function.getArguments()) {
    auto argumentType = dyn_cast<RankedTensorType>(argument.getType());
    if (!argumentType || argumentType.getRank() != kGgmlRank)
      continue;
    std::optional<SmallVector<OneSymbolAffine>> dimensions =
        getDimensionExpressions(argument, argumentType);
    for (int64_t dimension = 0; dimensions && dimension < kGgmlRank;
         ++dimension) {
      const OneSymbolAffine &expression = (*dimensions)[dimension];
      if (!argumentType.isDynamicDim(dimension) ||
          expression.symbol != symbol || expression.coefficient != 1)
        continue;
      Value extent =
          tensor::DimOp::create(rewriter, op->getLoc(), argument, dimension);
      return arith::SubIOp::create(
          rewriter, op->getLoc(), extent,
          arith::ConstantIndexOp::create(rewriter, op->getLoc(),
                                         expression.offset));
    }
  }
  return {};
}

/// A view of the last elements of a dense one-row input of a fixed size,
/// as many as the request makes (the slots of a step's snapshots, the last
/// of a fixed number): a slice from the input's length less that many.
static Value tryLowerSymbolicTail(mlir::ggml::ViewOp op, Value input,
                                  ConversionPatternRewriter &rewriter) {
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
  if (!inputType || !resultType || inputType.getRank() != kGgmlRank ||
      resultType.getRank() != kGgmlRank || !inputType.hasStaticShape() ||
      inputType.getElementType() != resultType.getElementType() ||
      !hasDenseInputEvidence(op.getInput()))
    return {};
  for (int64_t dimension = 0; dimension < kGgmlRank - 1; ++dimension)
    if (inputType.getDimSize(dimension) != 1 ||
        resultType.getDimSize(dimension) != 1)
      return {};
  std::optional<SmallVector<OneSymbolAffine>> resultDimensions =
      getDimensionExpressions(op.getResult(), resultType);
  if (!resultDimensions)
    return {};
  const OneSymbolAffine &length = resultDimensions->back();
  if (!length.symbol || length.coefficient != 1)
    return {};
  Type element = inputType.getElementType();
  const unsigned bitWidth =
      element.isIntOrFloat() ? element.getIntOrFloatBitWidth() : 0;
  ArrayRef<Attribute> resultStrides = getConvertedGgmlStrides(op.getResult());
  auto stride = resultStrides.empty()
                    ? IntegerAttr()
                    : dyn_cast<IntegerAttr>(resultStrides[0]);
  std::optional<OneSymbolAffine> offset =
      parseOneSymbolAffine(getConvertedGgmlOffset(op.getResult()));
  std::optional<int64_t> inputOffset =
      mlir::ggml::getShapeExprConstant(getConvertedGgmlOffset(op.getInput()));
  if (!inputOffset && !op.getInput().getDefiningOp<mlir::ggml::ViewOp>())
    inputOffset = 0;
  if (bitWidth == 0 || bitWidth % 8 != 0 || !stride ||
      stride.getInt() != bitWidth / 8 || !offset || !inputOffset)
    return {};
  // It ends where the input does: begins its length before the end.
  const int64_t elementBytes = bitWidth / 8;
  const int64_t total = inputType.getDimSize(3);
  std::optional<OneSymbolAffine> expected = addExpressions(
      OneSymbolAffine{StringAttr(), 0, (*inputOffset / elementBytes) + total},
      length, -1);
  std::optional<OneSymbolAffine> begins =
      divideExpressionExactly(*offset, elementBytes);
  if (!expected || !begins || !sameExpression(*expected, *begins))
    return {};
  Value symbolValue = readSymbolFromArguments(op, length.symbol, rewriter);
  if (!symbolValue)
    return {};
  const Location loc = op.getLoc();
  Value size = arith::AddIOp::create(
      rewriter, loc, symbolValue,
      arith::ConstantIndexOp::create(rewriter, loc, length.offset));
  Value start = arith::SubIOp::create(
      rewriter, loc, arith::ConstantIndexOp::create(rewriter, loc, total),
      size);
  SmallVector<OpFoldResult> offsets(kGgmlRank - 1, rewriter.getIndexAttr(0));
  offsets.push_back(start);
  SmallVector<OpFoldResult> sizes(kGgmlRank - 1, rewriter.getIndexAttr(1));
  sizes.push_back(size);
  return tensor::ExtractSliceOp::create(
      rewriter, loc, resultType, input, offsets, sizes,
      SmallVector<OpFoldResult>(kGgmlRank, rewriter.getIndexAttr(1)));
}

/// A view of the last columns of each row of a dense input, walking its
/// strides (llama.cpp publishing a convolution's state: the last K - 1 of
/// T + K - 1 columns, at an offset as varying as T): a slice from the
/// columns before them.
static Value tryLowerTrailingSlice(mlir::ggml::ViewOp op, Value input,
                                   ConversionPatternRewriter &rewriter) {
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
  if (!inputType || !resultType || inputType.getRank() != kGgmlRank ||
      resultType.getRank() != kGgmlRank ||
      inputType.getElementType() != resultType.getElementType() ||
      !hasDenseInputEvidence(op.getInput()))
    return {};
  Type element = inputType.getElementType();
  const unsigned bitWidth =
      element.isIntOrFloat() ? element.getIntOrFloatBitWidth() : 0;
  if (bitWidth == 0 || bitWidth % 8 != 0)
    return {};
  std::optional<SmallVector<OneSymbolAffine>> inputDimensions =
      getDimensionExpressions(op.getInput(), inputType);
  std::optional<SmallVector<OneSymbolAffine>> resultDimensions =
      getDimensionExpressions(op.getResult(), resultType);
  if (!inputDimensions || !resultDimensions)
    return {};
  for (int64_t dimension = 0; dimension < kGgmlRank - 1; ++dimension)
    if (!sameExpression((*inputDimensions)[dimension],
                        (*resultDimensions)[dimension]))
      return {};
  const OneSymbolAffine &columns = resultDimensions->back();
  if (columns.coefficient != 0 || columns.offset <= 0)
    return {};
  ArrayRef<Attribute> inputStrides = getConvertedGgmlStrides(op.getInput());
  ArrayRef<Attribute> resultStrides = getConvertedGgmlStrides(op.getResult());
  if (inputStrides.size() != kGgmlRank || resultStrides.size() != kGgmlRank)
    return {};
  for (int64_t dimension = 0; dimension < kGgmlRank; ++dimension)
    if (!haveEquivalentByteStride(inputStrides[dimension],
                                  resultStrides[dimension]))
      return {};
  std::optional<OneSymbolAffine> inputOffset =
      parseOneSymbolAffine(getConvertedGgmlOffset(op.getInput()));
  std::optional<OneSymbolAffine> resultOffset =
      parseOneSymbolAffine(getConvertedGgmlOffset(op.getResult()));
  if (!inputOffset || !resultOffset)
    return {};
  std::optional<OneSymbolAffine> relativeBytes =
      addExpressions(*resultOffset, *inputOffset, -1);
  std::optional<OneSymbolAffine> relative =
      relativeBytes ? divideExpressionExactly(*relativeBytes, bitWidth / 8)
                    : std::nullopt;
  std::optional<OneSymbolAffine> skipped =
      addExpressions(inputDimensions->back(), columns, -1);
  if (!relative || !skipped || !sameExpression(*relative, *skipped))
    return {};
  const Location loc = op.getLoc();
  SmallVector<OpFoldResult> offsets(kGgmlRank - 1, rewriter.getIndexAttr(0));
  Value inputColumns = tensor::DimOp::create(rewriter, loc, input, 3);
  offsets.push_back(arith::SubIOp::create(
                        rewriter, loc, inputColumns,
                        arith::ConstantIndexOp::create(rewriter, loc,
                                                       columns.offset))
                        .getResult());
  SmallVector<OpFoldResult> sizes;
  for (int64_t dimension = 0; dimension < kGgmlRank - 1; ++dimension)
    sizes.push_back(
        resultType.isDynamicDim(dimension)
            ? OpFoldResult(
                  tensor::DimOp::create(rewriter, loc, input, dimension)
                      .getResult())
            : OpFoldResult(
                  rewriter.getIndexAttr(resultType.getDimSize(dimension))));
  sizes.push_back(rewriter.getIndexAttr(columns.offset));
  return tensor::ExtractSliceOp::create(
      rewriter, loc, resultType, input, offsets, sizes,
      SmallVector<OpFoldResult>(kGgmlRank, rewriter.getIndexAttr(1)));
}

struct ViewConversion final : OpConversionPattern<mlir::ggml::ViewOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(mlir::ggml::ViewOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Attribute resultOffset = getConvertedGgmlOffset(op.getResult());
    if (!resultOffset)
      resultOffset = op.getByteOffsetAttr();
    auto byteOffset = dyn_cast_or_null<IntegerAttr>(resultOffset);
    auto inputType = dyn_cast<RankedTensorType>(adaptor.getInput().getType());
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    const bool hasEquivalentDynamicExtent =
        inputType && resultType &&
        haveEquivalentGgmlDynamicExtent(op, op.getInput(), inputType,
                                        resultType);
    if ((!byteOffset || !hasEquivalentDynamicExtent) &&
        hasDenseInputEvidence(op.getInput()) && hasDenseOutputEvidence(op)) {
      return lowerAffineContiguousView(op, adaptor.getInput(), rewriter);
    }
    if (!byteOffset) {
      if (Value window =
              tryLowerWindowView(op, adaptor.getInput(), rewriter)) {
        rewriter.replaceOp(op, window);
        return success();
      }
      if (Value tail =
              tryLowerSymbolicTail(op, adaptor.getInput(), rewriter)) {
        rewriter.replaceOp(op, tail);
        return success();
      }
      if (Value suffix = tryLowerTrailingSlice(op, adaptor.getInput(),
                                               rewriter)) {
        rewriter.replaceOp(op, suffix);
        return success();
      }
      return op.emitOpError(
          "HIP lowering does not support symbolic GGML view byte offsets");
    }
    if (byteOffset.getInt() == 0 && inputType && resultType &&
        hasEquivalentDynamicExtent) {
      if (Value prefix = tryLowerPrefixSlice(op, adaptor.getInput(), inputType,
                                             resultType, rewriter)) {
        rewriter.replaceOp(op, prefix);
        return success();
      }
    }
    // A dense window of fewer elements than its input (a cache's first rows)
    // is no reshape of it.
    const bool window =
        inputType && resultType && inputType.hasStaticShape() &&
        resultType.hasStaticShape() &&
        inputType.getNumElements() != resultType.getNumElements();
    if (Value window = tryLowerWindowView(op, adaptor.getInput(), rewriter)) {
      rewriter.replaceOp(op, window);
      return success();
    }
    if (inputType && resultType &&
        !stepsAsInputDimensions(op, inputType, resultType)) {
      if (Value range =
              tryLowerContiguousRange(op, adaptor.getInput(), rewriter)) {
        rewriter.replaceOp(op, range);
        return success();
      }
      if (Value nested =
              tryLowerNestedStrideView(op, adaptor.getInput(), rewriter)) {
        rewriter.replaceOp(op, nested);
        return success();
      }
    }
    if (byteOffset.getInt() != 0 || !hasDenseOutputEvidence(op) || window) {
      // A view of a strided view reads the bytes the chain's root holds,
      // where GGML measures both from: it is a rectangle of the nearest
      // dense value of the chain (a row's slice of a fused projection's).
      Value source = op.getInput();
      Value input = adaptor.getInput();
      while (!hasDenseInputEvidence(source)) {
        auto inner = source.getDefiningOp<mlir::ggml::ViewOp>();
        Value remapped =
            inner ? rewriter.getRemappedValue(inner.getInput()) : Value();
        if (!remapped)
          break;
        source = inner.getInput();
        input = remapped;
      }
      return lowerStaticRectangularView(op, source, input, rewriter);
    }
    return lowerDenseReshape(op, adaptor.getInput(),
                             getConvertedGgmlStrides(op.getResult()), rewriter);
  }
};

/// GGML's CONCAT as `tensor.concat` along the joined dimension, every other
/// extent proven equal and the joined one proven the operands' sum.
struct ConcatConversion final : OpConversionPattern<mlir::ggml::ConcatOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(mlir::ggml::ConcatOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!resultType || resultType.getRank() != kGgmlRank)
      return op.emitOpError("HIP lowering requires rank-4 tensors");
    const int64_t dimension = op.getDimension();
    if (dimension < 0 || dimension >= kGgmlRank)
      return op.emitOpError("requires a GGML dimension in [0, 4)");
    // The tensor type spells GGML's dimensions outermost first.
    const int64_t axis = kGgmlRank - 1 - dimension;
    auto lhsType = dyn_cast<RankedTensorType>(op.getLhs().getType());
    auto rhsType = dyn_cast<RankedTensorType>(op.getRhs().getType());
    if (!lhsType || !rhsType || lhsType.getRank() != kGgmlRank ||
        rhsType.getRank() != kGgmlRank)
      return op.emitOpError("HIP lowering requires rank-4 tensor operands");
    for (int64_t current : llvm::seq<int64_t>(kGgmlRank)) {
      if (current != axis) {
        if (!haveEquivalentGgmlDimensionExtent(op.getLhs(), current,
                                               op.getRhs(), current) ||
            !haveEquivalentGgmlDimensionExtent(op.getLhs(), current,
                                               op.getResult(), current)) {
          return op.emitOpError()
                 << "cannot prove matching non-concatenated GGML dimension "
                 << current;
        }
        continue;
      }
      // The joined extent: one operand's static extent added to the other's.
      const int64_t lhsExtent = lhsType.getDimSize(current);
      const int64_t rhsExtent = rhsType.getDimSize(current);
      bool proven = false;
      if (!ShapedType::isDynamic(lhsExtent))
        proven = haveGgmlDimensionExtentWithOffset(
            op.getRhs(), current, op.getResult(), current, lhsExtent);
      else if (!ShapedType::isDynamic(rhsExtent))
        proven = haveGgmlDimensionExtentWithOffset(
            op.getLhs(), current, op.getResult(), current, rhsExtent);
      if (!proven) {
        return op.emitOpError()
               << "cannot prove concatenated GGML dimension " << current
               << " from one dynamic operand plus one static operand";
      }
    }
    rewriter.replaceOpWithNewOp<tensor::ConcatOp>(
        op, resultType, axis, ValueRange{adaptor.getLhs(), adaptor.getRhs()});
    return success();
  }
};

/// Check the intersection of scalar conversions implemented by pinned GGML
/// CPY and the current HIP cast runtime. Equal-type CPY is a byte-preserving
/// materialization and is supported for every scalar type known to hip.cast.
static bool isSupportedCpyCast(Type source, Type destination) {
  if (!getHipCastElementTypeCode(source) ||
      !getHipCastElementTypeCode(destination)) {
    return false;
  }
  if (source == destination) {
    return true;
  }

  return (source.isF32() &&
          (destination.isF16() || destination.isInteger(32))) ||
         (destination.isF32() && (source.isF16() || source.isInteger(32)));
}

static bool isStaticallyEmpty(RankedTensorType type) {
  return llvm::is_contained(type.getShape(), 0);
}

/// GGML CPY walks the source and destination in their respective logical
/// element orders. Prove that those walks have the same length before lowering
/// to a pointer-only HIP operation. Anonymous MLIR dynamic dimensions are not
/// sufficient evidence: the GGUF frontend's symbolic shape expressions must
/// also agree.
static bool hasProvenCpyCardinality(mlir::ggml::CpyOp op, Value source,
                                    RankedTensorType sourceType,
                                    RankedTensorType resultType) {
  const bool sourceEmpty = isStaticallyEmpty(sourceType);
  const bool resultEmpty = isStaticallyEmpty(resultType);
  if (sourceEmpty || resultEmpty) {
    return sourceEmpty && resultEmpty;
  }

  if (sourceType.getRank() == resultType.getRank() &&
      sourceType.getShape() == resultType.getShape()) {
    for (int64_t dimension = 0; dimension < sourceType.getRank(); ++dimension) {
      if (!haveEquivalentGgmlDimensionExtent(source, dimension, op.getResult(),
                                             dimension)) {
        return false;
      }
    }
    return true;
  }

  std::optional<int64_t> sourceStaticProduct =
      getStaticDimensionProduct(sourceType);
  std::optional<int64_t> resultStaticProduct =
      getStaticDimensionProduct(resultType);
  if (!sourceStaticProduct || !resultStaticProduct ||
      *sourceStaticProduct != *resultStaticProduct) {
    return false;
  }

  SmallVector<int64_t> sourceDynamic = getDynamicDimensions(sourceType);
  SmallVector<int64_t> resultDynamic = getDynamicDimensions(resultType);
  if (sourceDynamic.empty() && resultDynamic.empty()) {
    return true;
  }
  return sourceDynamic.size() == 1 && resultDynamic.size() == 1 &&
         haveEquivalentGgmlDynamicExtent(op, source, sourceType, resultType);
}

/// The functional GGML IR represents CPY as a fresh result while retaining the
/// destination as a layout/state prototype: the region's new contents. Where
/// it is part of a state, the emitter writes it back into the whole
/// (ggml.store).
static bool hasProvenDenseCpyDestination(Value destination) {
  if (std::optional<mlir::ggml::Contiguity> derived =
          deriveConvertedContiguity(destination)) {
    return *derived == mlir::ggml::Contiguity::Dense;
  }
  if (Attribute contiguous =
          ggml::getProvenanceAttr(destination, "ggml.contiguous")) {
    auto flag = dyn_cast<BoolAttr>(contiguous);
    return flag && flag.getValue();
  }

  // The production pipeline assigns identity layouts at function boundaries.
  // Fresh tensor allocations are likewise dense. Other standard tensor
  // producers (notably extract_slice) may bufferize to an offset or strided
  // descriptor and are not safe as pointer-only HIP outputs without proof.
  return isa<BlockArgument>(destination) ||
         isa_and_nonnull<tensor::EmptyOp, bufferization::AllocTensorOp>(
             destination.getDefiningOp());
}

static LogicalResult
verifyCpyDestinationLayout(mlir::ggml::CpyOp op,
                           RankedTensorType destinationType) {
  Value destination = op.getDestination();
  if (!destination) {
    return success();
  }
  if (!hasProvenDenseCpyDestination(destination)) {
    return op.emitOpError(
        "HIP lowering requires a dense explicit destination layout");
  }

  if (ArrayRef<Attribute> byteStrides = getConvertedGgmlStrides(destination);
      !byteStrides.empty() &&
      !hasAffineDenseByteStrides(op, destination, byteStrides,
                                 destinationType)) {
    return op.emitOpError(
        "HIP lowering requires dense explicit destination byte strides");
  }


  if (deriveConvertedContiguity(op.getResult()) ==
      mlir::ggml::Contiguity::Strided) {
    return op.emitOpError("HIP lowering requires a dense CPY result layout");
  }
  if (ArrayRef<Attribute> byteStrides = getConvertedGgmlStrides(op.getResult());
      !byteStrides.empty() &&
      !hasAffineDenseByteStrides(op, op.getResult(), byteStrides,
                                 destinationType)) {
    return op.emitOpError("HIP lowering requires dense CPY result byte "
                          "strides");
  }
  return success();
}

struct CpyConversion final : OpConversionPattern<mlir::ggml::CpyOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(mlir::ggml::CpyOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto sourceType = dyn_cast<RankedTensorType>(adaptor.getSource().getType());
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!sourceType || !resultType || sourceType.getRank() != kGgmlRank ||
        resultType.getRank() != kGgmlRank || sourceType.getEncoding() ||
        resultType.getEncoding()) {
      return op.emitOpError(
          "HIP lowering requires dense rank-4 source and result tensors");
    }

    Type sourceElementType = sourceType.getElementType();
    Type resultElementType = resultType.getElementType();
    if (!isSupportedCpyCast(sourceElementType, resultElementType)) {
      return op.emitOpError("HIP lowering does not support GGML CPY element "
                            "conversion from ")
             << sourceElementType << " to " << resultElementType;
    }
    if (!hasProvenCpyCardinality(op, op.getSource(), sourceType, resultType)) {
      return op.emitOpError(
          "HIP lowering cannot prove equal source and result element counts");
    }

    Value destination = adaptor.getDestination();
    if (destination) {
      auto destinationType = dyn_cast<RankedTensorType>(destination.getType());
      if (!destinationType || destinationType != resultType) {
        return op.emitOpError(
            "HIP lowering requires the explicit destination and result to "
            "have identical tensor types");
      }
      if (!hasProvenCpyCardinality(op, op.getDestination(), destinationType,
                                   resultType)) {
        return op.emitOpError(
            "HIP lowering cannot prove that the explicit destination and "
            "result have equal dynamic element counts");
      }
    }

    // A copy between two statically empty tensors performs no memory access.
    // Avoid routing it through wrap_cast, whose runtime ABI requires non-null
    // pointers even when the element count is zero.
    if (isStaticallyEmpty(sourceType) && isStaticallyEmpty(resultType)) {
      if (destination) {
        rewriter.replaceOp(op, destination);
      } else {
        rewriter.replaceOpWithNewOp<tensor::EmptyOp>(
            op, resultType.getShape(), resultElementType, ValueRange{});
      }
      return success();
    }

    if (destination && failed(verifyCpyDestinationLayout(op, resultType))) {
      return failure();
    }

    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context)) {
      return failure();
    }

    Value copyInput = adaptor.getSource();
    if (sourceType.getShape() != resultType.getShape()) {
      // tensor.reshape may reinterpret an already-dense source directly. A
      // source without that proof still needs an identity transpose to
      // materialize dense logical order. The hip.cast below remains the CPY
      // materialization and preserves a distinct result/state buffer.
      if (!hasDenseInputEvidence(op.getSource())) {
        Value denseInit = createGgmlEmptyTensor(
            rewriter, op.getLoc(), sourceType, adaptor.getSource());
        if (!denseInit) {
          return failure();
        }
        SmallVector<int64_t> identityPermutation;
        identityPermutation.reserve(sourceType.getRank());
        for (int64_t dimension = 0; dimension < sourceType.getRank();
             ++dimension) {
          identityPermutation.push_back(dimension);
        }
        auto materialized = hip::TransposeOp::create(
            rewriter, op.getLoc(), TypeRange{sourceType}, *context,
            adaptor.getSource(), denseInit,
            rewriter.getI64ArrayAttr(identityPermutation));
        materialized->setAttr("ggml.contiguous", rewriter.getBoolAttr(true));
        copyInput = materialized.getResultTensors().front();
      }

      auto reshapedSourceType =
          RankedTensorType::get(resultType.getShape(), sourceElementType);
      FailureOr<Value> shape = buildSafeReshapeShape(
          op, copyInput, sourceType, reshapedSourceType, rewriter);
      if (failed(shape)) {
        return op.emitOpError(
            "HIP lowering cannot materialize the requested CPY result shape");
      }
      copyInput = tensor::ReshapeOp::create(
          rewriter, op.getLoc(), reshapedSourceType, copyInput, *shape);
    }

    Value output =
        createGgmlEmptyTensor(rewriter, op.getLoc(), resultType, copyInput);
    if (!output) {
      return failure();
    }

    // hip.cast is intentionally used even when the element types match. GGML
    // CPY always materializes a new functional result; forwarding the source
    // would erase the copy and allow later state aliases to observe stale data.
    auto copied =
        hip::CastOp::create(rewriter, op.getLoc(), TypeRange{resultType},
                            *context, copyInput, output,
                            rewriter.getI64IntegerAttr(
                                *getHipCastElementTypeCode(resultElementType)));
    copied->setAttr("ggml.contiguous", rewriter.getBoolAttr(true));
    if (copied.getResultTensors().size() != 1) {
      return op.emitOpError(
          "hip.cast materialization produced an unexpected result count");
    }
    rewriter.replaceOp(op, copied.getResultTensors());
    return success();
  }
};

struct PermuteConversion final : OpConversionPattern<mlir::ggml::PermuteOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(mlir::ggml::PermuteOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto inputType = dyn_cast<RankedTensorType>(adaptor.getInput().getType());
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!inputType || !resultType) {
      return rewriter.notifyMatchFailure(op, "expected ranked tensor types");
    }
    if (inputType.getRank() != kGgmlRank || resultType.getRank() != kGgmlRank) {
      return rewriter.notifyMatchFailure(op,
                                         "requires fixed rank-4 tensor types");
    }
    if (inputType.getElementType() != resultType.getElementType()) {
      return rewriter.notifyMatchFailure(op, "element type mismatch");
    }

    ArrayAttr axes = op.getAxes();
    if (static_cast<int64_t>(axes.size()) != kGgmlRank) {
      return rewriter.notifyMatchFailure(op,
                                         "expected four GGML permutation axes");
    }

    SmallVector<int64_t> ggmlAxes;
    ggmlAxes.reserve(kGgmlRank);
    SmallVector<bool> seen(kGgmlRank, false);
    for (Attribute axisAttribute : axes) {
      auto axis = dyn_cast<IntegerAttr>(axisAttribute);
      if (!axis) {
        return rewriter.notifyMatchFailure(op,
                                           "GGML permutation axis is not i64");
      }
      int64_t value = axis.getInt();
      if (value < 0 || value >= kGgmlRank || seen[value]) {
        return rewriter.notifyMatchFailure(
            op, "GGML axes must be a permutation of [0, 4)");
      }
      seen[value] = true;
      ggmlAxes.push_back(value);
    }

    // ggml_permute interprets axes as a source-to-output map:
    //   dst.ne[ggmlAxes[g]] = src.ne[g].
    // hip.transpose instead wants an output-to-input map, and MLIR reverses
    // GGML's dimension order. If inverseAxes[dst] = src, then:
    //   mlirPerm[m] = 3 - inverseAxes[3-m].
    SmallVector<int64_t> inverseAxes(kGgmlRank);
    for (int64_t ggmlInputDim = 0; ggmlInputDim < kGgmlRank; ++ggmlInputDim) {
      inverseAxes[ggmlAxes[ggmlInputDim]] = ggmlInputDim;
    }
    SmallVector<int64_t> mlirPermutation(kGgmlRank);
    for (int64_t mlirDim = 0; mlirDim < kGgmlRank; ++mlirDim) {
      mlirPermutation[mlirDim] =
          kGgmlRank - 1 - inverseAxes[kGgmlRank - 1 - mlirDim];
    }

    for (int64_t outputDim = 0; outputDim < kGgmlRank; ++outputDim) {
      int64_t inputDim = mlirPermutation[outputDim];
      int64_t inputExtent = inputType.getDimSize(inputDim);
      int64_t resultExtent = resultType.getDimSize(outputDim);
      if (!haveEquivalentGgmlDimensionExtent(op.getInput(), inputDim,
                                             op.getResult(), outputDim)) {
        return op.emitOpError()
               << "result dimension " << outputDim << " and mapped input "
               << "dimension " << inputDim
               << " lack matching static or symbolic GGML shape provenance";
      }
    }

    bool isIdentity = true;
    for (int64_t i = 0; i < kGgmlRank; ++i) {
      isIdentity &= mlirPermutation[i] == i;
    }
    if (isIdentity) {
      rewriter.replaceOp(op, adaptor.getInput());
      return success();
    }

    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context)) {
      return failure();
    }

    SmallVector<Value> dynamicSizes;
    for (int64_t outputDim = 0; outputDim < kGgmlRank; ++outputDim) {
      if (!resultType.isDynamicDim(outputDim)) {
        continue;
      }
      dynamicSizes.push_back(tensor::DimOp::create(rewriter, op->getLoc(),
                                                   adaptor.getInput(),
                                                   mlirPermutation[outputDim]));
    }
    Value output =
        tensor::EmptyOp::create(rewriter, op->getLoc(), resultType.getShape(),
                                resultType.getElementType(), dynamicSizes);
    auto transpose = mlir::hip::TransposeOp::create(
        rewriter, op->getLoc(), *context, adaptor.getInput(), output,
        rewriter.getI64ArrayAttr(mlirPermutation));
    // The transpose keeps the conclusion: after conversion its extents and
    // strides are gone, and a later reader still has to know whether these
    // bytes are dense.
    if (std::optional<mlir::ggml::Contiguity> derived =
            deriveConvertedContiguity(op.getResult())) {
      transpose->setAttr(
          "ggml.contiguous",
          rewriter.getBoolAttr(*derived == mlir::ggml::Contiguity::Dense));
    }
    rewriter.replaceOp(op, transpose->getResult(0));
    return success();
  }
};

} // namespace

void populateGgmlLayoutConversionPatterns(RewritePatternSet &patterns) {
  patterns.add<ConcatConversion, CpyConversion, PermuteConversion,
               ReshapeConversion, ViewConversion>(
      patterns.getContext());
}

} // namespace mlir::hip
