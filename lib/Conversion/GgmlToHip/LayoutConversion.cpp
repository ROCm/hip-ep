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
// Reshape is a metadata change: a dense reinterpret becomes tensor.reshape. A
// view is a strided read of the nearest dense value of its chain: a slice
// where its strides nest, a gather (hip.strided_gather) where they do not.
// Permute changes logical indexing, so it becomes a materializing
// hip.transpose. Aliases and byte layouts remain explicit until the lowering
// proves that a standard tensor or HIP operation preserves them.
//
//===----------------------------------------------------------------------===//

#include "GgmlToHipUtils.h"
#include "hip/Dialect/Ggml/IR/GgmlSymbols.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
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
  for (int64_t i : llvm::seq<int64_t>(type.getRank())) {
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

  for (int64_t ggmlDim : llvm::seq<int64_t>(kGgmlRank)) {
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

/// The multiples of one symbol the input's and the result's varying extents
/// are, when they are.
static std::optional<std::pair<int64_t, int64_t>>
dynamicExtentMultiples(Operation *op, int64_t inputDimension,
                       int64_t resultDimension) {
  std::optional<mlir::ggml::ShapeExprView> input = mlir::ggml::getShapeExprView(
      getGgmlDimensionExpression(op->getOperand(0), inputDimension, kGgmlRank));
  std::optional<mlir::ggml::ShapeExprView> result =
      mlir::ggml::getShapeExprView(getGgmlDimensionExpression(
          op->getResult(0), resultDimension, kGgmlRank));
  if (!input || !result || input->offset != 0 || result->offset != 0)
    return std::nullopt;
  std::optional<std::pair<StringRef, int64_t>> inputTerm =
      input->getSingleTerm();
  std::optional<std::pair<StringRef, int64_t>> resultTerm =
      result->getSingleTerm();
  if (!inputTerm || !resultTerm || inputTerm->first != resultTerm->first ||
      inputTerm->second <= 0 || resultTerm->second <= 0)
    return std::nullopt;
  return std::make_pair(inputTerm->second, resultTerm->second);
}

/// Materialize a rank-4 shape tensor for a cardinality-preserving reshape.
///
/// Supported dynamic shapes contain one varying dimension on each side and
/// equal static products.  In that case the output dynamic extent is exactly
/// the input dynamic extent - or, where one is a multiple of the other (one
/// symbol's both), that part or multiple of it.  More general multi-dynamic
/// factorizations are left illegal until the frontend carries explicit
/// dimension SSA values; guessing them from anonymous `?` dimensions would be
/// unsound.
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
  int64_t scaledStaticProduct = 0;
  // Each varying extent of the result one of the input's, matched one to
  // one (a [1, B, N, 1] table read as [1, 1, B, N]): the input's extents.
  SmallVector<std::optional<int64_t>, 4> matched(kGgmlRank);
  const auto matchVarying = [&]() {
    if (inputDynamic.size() != resultDynamic.size() ||
        *inputStaticProduct != *resultStaticProduct || *inputStaticProduct == 0)
      return false;
    SmallVector<bool, 4> used(inputDynamic.size(), false);
    for (int64_t result : resultDynamic) {
      bool found = false;
      for (auto [index, source] : llvm::enumerate(inputDynamic)) {
        if (used[index] ||
            !haveEquivalentGgmlDimensionExtent(op->getOperand(0), source,
                                               op->getResult(0), result))
          continue;
        used[index] = true;
        matched[result] = source;
        found = true;
        break;
      }
      if (!found) {
        matched.assign(kGgmlRank, std::nullopt);
        return false;
      }
    }
    return true;
  };

  // Each varying extent of the result as its layout states it, in the
  // request's symbols (an image's tokens, its columns times its rows; its
  // columns and rows again): what the symbolizer derived, which keeps the
  // elements.
  SmallVector<OpFoldResult, 4> stated(kGgmlRank);
  const auto stateVarying = [&]() {
    SymbolValues symbols(op, rewriter);
    for (int64_t dimension : resultDynamic) {
      std::optional<mlir::ggml::ShapeExprView> extent =
          mlir::ggml::getShapeExprView(getGgmlDimensionExpression(
              op->getResult(0), dimension, kGgmlRank));
      if (!extent || extent->isConstant())
        return false;
      stated[dimension] = symbols.materializeSize(*extent);
      if (!stated[dimension])
        return false;
    }
    return true;
  };

  if (inputDynamic.empty() && resultDynamic.empty()) {
    if (*inputStaticProduct != *resultStaticProduct) {
      return failure();
    }
  } else if (!resultDynamic.empty() && matchVarying()) {
    // Read below, dimension by dimension.
  } else if (std::optional<std::pair<int64_t, int64_t>> multiples =
                 inputDynamic.size() == 1 && resultDynamic.size() == 1
                     ? dynamicExtentMultiples(op, inputDynamic.front(),
                                              resultDynamic.front())
                     : std::nullopt;
             multiples && multiples->first > multiples->second &&
             multiples->first % multiples->second == 0 &&
             *inputStaticProduct != 0 &&
             checkedMultiply(*inputStaticProduct,
                             multiples->first / multiples->second,
                             scaledStaticProduct) &&
             scaledStaticProduct == *resultStaticProduct) {
    // A varying extent split in two, a number of its elements a row (a run
    // of rows into blocks of them): the varying part is the input's over
    // the factor.
    Value extent = tensor::DimOp::create(rewriter, op->getLoc(), input,
                                         inputDynamic.front());
    resultDynamicExtent = arith::DivUIOp::create(
        rewriter, op->getLoc(), extent,
        arith::ConstantIndexOp::create(rewriter, op->getLoc(),
                                       multiples->first / multiples->second));
  } else if (multiples && multiples->second > multiples->first &&
             multiples->second % multiples->first == 0 &&
             *resultStaticProduct != 0 &&
             checkedMultiply(*resultStaticProduct,
                             multiples->second / multiples->first,
                             scaledStaticProduct) &&
             scaledStaticProduct == *inputStaticProduct) {
    // Two extents merged into a varying one (blocks of rows run together
    // into rows): the varying part is the input's times the factor.
    Value extent = tensor::DimOp::create(rewriter, op->getLoc(), input,
                                         inputDynamic.front());
    resultDynamicExtent = arith::MulIOp::create(
        rewriter, op->getLoc(), extent,
        arith::ConstantIndexOp::create(rewriter, op->getLoc(),
                                       multiples->second / multiples->first));
  } else if (resultDynamic.empty() ||
             (inputDynamic.size() == 1 && resultDynamic.size() == 1) ||
             !stateVarying()) {
    return failure();
  }

  SmallVector<Value> dimensions;
  dimensions.reserve(kGgmlRank);
  for (int64_t i : llvm::seq<int64_t>(kGgmlRank)) {
    Value extent;
    if (matched[i]) {
      extent =
          tensor::DimOp::create(rewriter, op->getLoc(), input, *matched[i]);
    } else if (stated[i]) {
      extent =
          getValueOrCreateConstantIndexOp(rewriter, op->getLoc(), stated[i]);
    } else if (resultType.isDynamicDim(i)) {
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
  // The same extents (two that vary, which the dense byte-stride check below
  // does not model): the same elements.
  if (inputType == resultType &&
      llvm::all_of(llvm::seq<int64_t>(0, kGgmlRank), [&](int64_t dimension) {
        return haveEquivalentGgmlDimensionExtent(op->getOperand(0), dimension,
                                                 op->getResult(0), dimension);
      })) {
    rewriter.replaceOp(op, input);
    return success();
  }
  // The byte strides prove a layout of one varying extent; a layout the
  // result still states proves its own, whatever its varying extents.
  if (!deriveConvertedContiguity(op->getResult(0)) &&
      !hasDenseByteStrides(byteStrides, resultType)) {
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

//===----------------------------------------------------------------------===//
// Views
//
// Every GGML view reads the bytes of its storage root, and GGML measures its
// offset from there whatever chain of views led to it. So any view - of a
// view, of a permutation, at an offset that varies with the request - is one
// strided read of the nearest dense value of its chain:
//
//   view[i0, i1, i2, i3] = root[offset + i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3]
//
// counting the root's elements in order. Where the strides nest, each a
// multiple of the next, the read is a rectangle of the root's elements laid
// out by those strides, and a slice reads it without a copy; otherwise the
// elements are gathered.
//===----------------------------------------------------------------------===//

using Expr = mlir::ggml::shape_expr::Expr;

static bool sameExpr(const Expr &lhs, const Expr &rhs) {
  return lhs.terms == rhs.terms && lhs.offset == rhs.offset;
}

static bool isUnit(const Expr &extent) {
  return extent.isConstant() && extent.offset == 1;
}

/// `numerator` over `denominator` when it is exact: one where the two are
/// alike, whatever their constant terms.
static std::optional<Expr>
divideExactly(mlir::ggml::shape_expr::Arithmetic &arithmetic,
              const Expr &numerator, const Expr &denominator) {
  if (sameExpr(numerator, denominator) && !denominator.isConstant())
    return mlir::ggml::shape_expr::constant(1);
  return arithmetic.quotient(numerator, denominator);
}

static std::optional<int64_t> getElementBytes(Type element) {
  const unsigned bits =
      element.isIntOrFloat() ? element.getIntOrFloatBitWidth() : 0;
  if (bits == 0 || bits % 8 != 0)
    return std::nullopt;
  return bits / 8;
}

/// The extents of a rank-4 value, outermost first.
static std::optional<SmallVector<Expr, 4>> getExtentExprs(Value value) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || type.getRank() != kGgmlRank)
    return std::nullopt;
  SmallVector<Expr, 4> extents;
  for (int64_t dimension : llvm::seq<int64_t>(kGgmlRank)) {
    if (Attribute attribute =
            getGgmlDimensionExpression(value, dimension, kGgmlRank)) {
      std::optional<Expr> extent = mlir::ggml::getShapeExprView(attribute);
      if (!extent)
        return std::nullopt;
      extents.push_back(*extent);
      continue;
    }
    if (type.isDynamicDim(dimension))
      return std::nullopt;
    extents.push_back(
        mlir::ggml::shape_expr::constant(type.getDimSize(dimension)));
  }
  return extents;
}

/// Where `value` begins in its storage root, in bytes.
static std::optional<Expr> getStorageOffsetExpr(Value value) {
  Attribute offset = getConvertedGgmlOffset(value);
  // Legacy modules omitted the redundant zero offset of a root. A view-like
  // value's own (a view, or a reshape or permute of one) may not be assumed:
  // its provenance may have been dropped, so it needs its explicit offset.
  if (!offset)
    return isa_and_nonnull<ViewLikeOpInterface>(value.getDefiningOp())
               ? std::nullopt
               : std::optional<Expr>(mlir::ggml::shape_expr::constant(0));
  return mlir::ggml::getShapeExprView(offset);
}

/// A view as a strided read of a dense value of its chain: element
/// (i0, ..., i3) is element `offset + sum(i_d * strides[d])` of `root`.
/// Everything outermost first and counted in elements.
struct StridedRead {
  Value root;
  Value converted;
  SmallVector<Expr, 4> rootExtents;
  Expr offset;
  SmallVector<Expr, 4> extents;
  SmallVector<Expr, 4> strides;
};

/// The ways a view reads a dense value of its chain, nearest first.
static SmallVector<StridedRead, 2>
describeView(mlir::ggml::ViewOp op, Value input,
             ConversionPatternRewriter &rewriter, int64_t elementBytes) {
  std::optional<SmallVector<Expr, 4>> extents = getExtentExprs(op.getResult());
  ArrayRef<Attribute> byteStrides = getConvertedGgmlStrides(op.getResult());
  // A result whose strides were not converted reads with the view's own.
  if (byteStrides.empty() && op.getByteStrides())
    byteStrides = op.getByteStrides()->getValue();
  std::optional<Expr> byteOffset = getStorageOffsetExpr(op.getResult());
  if (!byteOffset)
    byteOffset = mlir::ggml::getShapeExprView(op.getByteOffsetAttr());
  if (!extents || byteStrides.size() != kGgmlRank || !byteOffset)
    return {};

  mlir::ggml::shape_expr::Arithmetic arithmetic;
  SmallVector<Expr, 4> strides;
  for (int64_t dimension : llvm::seq<int64_t>(kGgmlRank)) {
    std::optional<Expr> stride =
        mlir::ggml::getShapeExprView(byteStrides[kGgmlRank - 1 - dimension]);
    std::optional<Expr> elements =
        stride ? divideExactly(arithmetic, *stride,
                               mlir::ggml::shape_expr::constant(elementBytes))
               : std::nullopt;
    // A dimension of one element steps nowhere, whatever its stride says.
    if (isUnit((*extents)[dimension]))
      elements = mlir::ggml::shape_expr::constant(0);
    if (!elements)
      return {};
    strides.push_back(*elements);
  }

  SmallVector<StridedRead, 2> reads;
  Value source = op.getInput();
  Value converted = input;
  while (source && converted) {
    std::optional<SmallVector<Expr, 4>> rootExtents = getExtentExprs(source);
    std::optional<Expr> rootOffset = getStorageOffsetExpr(source);
    if (hasDenseInputEvidence(source) && rootExtents && rootOffset) {
      std::optional<Expr> offset = divideExactly(
          arithmetic,
          arithmetic.add(*byteOffset, arithmetic.scale(*rootOffset, -1)),
          mlir::ggml::shape_expr::constant(elementBytes));
      if (offset && !arithmetic.hasFailure())
        reads.push_back(
            {source, converted, *rootExtents, *offset, *extents, strides});
      arithmetic.clearFailure();
    }
    // Up through what only reads its operand's bytes otherwise; a copy or a
    // fill is a write into them, whose operand holds what was there before.
    Operation *producer = source.getDefiningOp();
    if (!isa_and_nonnull<mlir::ggml::ViewOp, mlir::ggml::ReshapeOp,
                         mlir::ggml::PermuteOp>(producer))
      break;
    source = cast<ViewLikeOpInterface>(producer).getViewSource();
    converted = rewriter.getRemappedValue(source);
  }
  return reads;
}

/// The product of `extents`, or nullopt when it is no affine expression.
static std::optional<Expr> getProduct(const SymbolValues &symbols,
                                      ArrayRef<Expr> extents) {
  mlir::ggml::shape_expr::Arithmetic arithmetic = symbols.makeArithmetic();
  Expr product = arithmetic.product(extents);
  if (arithmetic.hasFailure())
    return std::nullopt;
  return product;
}

/// How many times `stride` goes into the root's elements: the root's outer
/// extents where it is the span of the inner ones, so that two varying
/// extents need not be multiplied (a mask as wide as the cache and as tall
/// as the step, read by rows).
static std::optional<Expr> getRowCount(const SymbolValues &symbols,
                                       ArrayRef<Expr> rootExtents,
                                       const Expr &stride) {
  for (size_t outer : llvm::seq<size_t>(rootExtents.size() + 1)) {
    std::optional<Expr> inner =
        getProduct(symbols, rootExtents.drop_front(outer));
    if (inner && sameExpr(*inner, stride))
      return getProduct(symbols, rootExtents.take_front(outer));
  }
  std::optional<Expr> total = getProduct(symbols, rootExtents);
  if (!total)
    return std::nullopt;
  mlir::ggml::shape_expr::Arithmetic arithmetic = symbols.makeArithmetic();
  std::optional<Expr> rows = divideExactly(arithmetic, *total, stride);
  if (arithmetic.hasFailure())
    return std::nullopt;
  return rows;
}

/// Dimensions of a read: its own of more than one element, those that run end
/// to end read as one (a row's heads), outermost first.
struct ReadDimension {
  /// The result's dimensions it is, outermost first.
  SmallVector<int64_t, 4> members;
  Expr extent;
  Expr stride;
};

static SmallVector<ReadDimension, 4>
getReadDimensions(const StridedRead &read, const SymbolValues &symbols) {
  using mlir::ggml::shape_expr::constant;
  SmallVector<ReadDimension, 4> dimensions;
  for (int64_t dimension : llvm::seq<int64_t>(kGgmlRank)) {
    const Expr &extent = read.extents[dimension];
    const Expr &stride = read.strides[dimension];
    if (isUnit(extent))
      continue;
    if (!dimensions.empty()) {
      ReadDimension &outer = dimensions.back();
      mlir::ggml::shape_expr::Arithmetic arithmetic = symbols.makeArithmetic();
      const Expr span = arithmetic.multiply(stride, extent);
      const Expr joined = arithmetic.multiply(outer.extent, extent);
      if (!arithmetic.hasFailure() && sameExpr(span, outer.stride)) {
        outer.members.push_back(dimension);
        outer.extent = joined;
        outer.stride = stride;
        continue;
      }
    }
    dimensions.push_back({{dimension}, extent, stride});
  }
  // One element: a row of one.
  if (dimensions.empty())
    dimensions.push_back({{kGgmlRank - 1}, constant(1), constant(1)});
  return dimensions;
}

/// A read whose strides nest, as a slice: its root (or the root's elements,
/// flattened) split into `radices`, `splits` saying which of them each of its
/// dimensions becomes; the slice at `coordinates` of `sizes`, which is the
/// read's dimensions with the others, of one element, dropped.
struct RectangularRead {
  bool flatten = false;
  SmallVector<ReassociationIndices> splits;
  SmallVector<Expr, 8> radices;
  SmallVector<Expr, 8> coordinates;
  SmallVector<Expr, 8> sizes;
  /// The root dimension a radix is whole, where it is one.
  SmallVector<std::optional<int64_t>, 8> rootDimension;
};

/// The coordinate along `stride` of `remaining`, which keeps what is left
/// below it: zero where it is provably short of the stride, else its exact
/// quotient, else, for a constant stride, the quotient of each term.
static std::optional<Expr> splitOffset(Expr &remaining, const Expr &stride,
                                       const SymbolValues &symbols) {
  using mlir::ggml::shape_expr::constant;
  mlir::ggml::shape_expr::Arithmetic arithmetic = symbols.makeArithmetic();
  if (symbols.isNonNegative(remaining) &&
      symbols.isAtMost(arithmetic.add(remaining, constant(1)), stride))
    return constant(0);
  if (std::optional<Expr> quotient =
          divideExactly(arithmetic, remaining, stride)) {
    remaining = constant(0);
    return quotient;
  }
  if (!stride.isConstant() || stride.offset <= 0)
    return std::nullopt;
  const int64_t divisor = stride.offset;
  Expr whole = constant(llvm::divideFloorSigned(remaining.offset, divisor));
  for (auto [name, coefficient] : remaining.terms) {
    if (coefficient % divisor != 0)
      return std::nullopt;
    whole = arithmetic.add(
        whole, arithmetic.normalize({{name, coefficient / divisor}}, 0));
  }
  remaining = constant(remaining.offset - whole.offset * divisor);
  if (arithmetic.hasFailure())
    return std::nullopt;
  return whole;
}

/// Whether each coordinate and the extent from it fit the radix.
static bool fitsRadices(const RectangularRead &plan,
                        const SymbolValues &symbols) {
  mlir::ggml::shape_expr::Arithmetic arithmetic = symbols.makeArithmetic();
  for (auto [radix, coordinate, size] :
       llvm::zip_equal(plan.radices, plan.coordinates, plan.sizes))
    if (!symbols.isNonNegative(coordinate) ||
        !symbols.isAtMost(arithmetic.add(coordinate, size), radix))
      return false;
  return !arithmetic.hasFailure();
}

/// The read as a slice of its root's own dimensions, each split where a
/// dimension of the read steps inside it (the heads of a row): a mixture of
/// experts' plane of one route, a cache's first rows, a row's columns.
static std::optional<RectangularRead>
planAlignedRead(const StridedRead &read, ArrayRef<ReadDimension> dimensions,
                const SymbolValues &symbols) {
  using mlir::ggml::shape_expr::constant;
  mlir::ggml::shape_expr::Arithmetic arithmetic = symbols.makeArithmetic();
  // The root's dense strides, innermost up.
  SmallVector<std::optional<Expr>, 4> rootStrides(kGgmlRank);
  Expr span = constant(1);
  for (int64_t dimension = kGgmlRank - 1; dimension >= 0; --dimension) {
    rootStrides[dimension] = span;
    span = arithmetic.multiply(span, read.rootExtents[dimension]);
    if (arithmetic.hasFailure())
      break;
  }
  arithmetic.clearFailure();

  // Each dimension of the read inside the outermost root dimension left
  // whose stride divides its own, by how many of those steps.
  SmallVector<SmallVector<std::pair<size_t, Expr>, 2>, 4> inside(kGgmlRank);
  int64_t next = 0;
  for (auto [index, dimension] : llvm::enumerate(dimensions)) {
    bool placed = false;
    for (int64_t root = next; root < kGgmlRank && !placed; ++root) {
      if (isUnit(read.rootExtents[root]) || !rootStrides[root])
        continue;
      std::optional<Expr> steps =
          divideExactly(arithmetic, dimension.stride, *rootStrides[root]);
      if (!steps || !symbols.isAtMost(constant(1), *steps) ||
          (!isUnit(*steps) &&
           !symbols.isAtMost(arithmetic.add(*steps, constant(1)),
                             read.rootExtents[root])))
        continue;
      inside[root].push_back({index, *steps});
      next = root;
      placed = true;
    }
    if (!placed)
      return std::nullopt;
  }

  // Each root dimension's radices: its extent split at those steps.
  RectangularRead plan;
  SmallVector<std::optional<Expr>, 8> strides;
  SmallVector<std::optional<size_t>, 8> owner;
  for (int64_t root : llvm::seq<int64_t>(kGgmlRank)) {
    ReassociationIndices split;
    const Expr &extent = read.rootExtents[root];
    if (isUnit(extent) || !rootStrides[root]) {
      if (!isUnit(extent))
        return std::nullopt;
      split.push_back(plan.radices.size());
      plan.radices.push_back(constant(1));
      plan.rootDimension.push_back(root);
      strides.push_back(std::nullopt);
      owner.push_back(std::nullopt);
      plan.splits.push_back(std::move(split));
      continue;
    }
    SmallVector<std::pair<std::optional<size_t>, Expr>, 3> steps;
    for (const auto &[index, step] : inside[root])
      steps.push_back({index, step});
    if (steps.empty() || !isUnit(steps.back().second))
      steps.push_back({std::nullopt, constant(1)});
    for (auto [index, step] : llvm::enumerate(steps)) {
      std::optional<Expr> radix =
          index == 0
              ? divideExactly(arithmetic, extent, step.second)
              : divideExactly(arithmetic, steps[index - 1].second, step.second);
      if (!radix)
        return std::nullopt;
      split.push_back(plan.radices.size());
      plan.radices.push_back(*radix);
      plan.rootDimension.push_back(
          steps.size() == 1 ? std::optional<int64_t>(root) : std::nullopt);
      strides.push_back(arithmetic.multiply(step.second, *rootStrides[root]));
      owner.push_back(step.first);
    }
    plan.splits.push_back(std::move(split));
  }
  if (arithmetic.hasFailure())
    return std::nullopt;

  Expr remaining = read.offset;
  for (auto [stride, reader] : llvm::zip_equal(strides, owner)) {
    std::optional<Expr> coordinate =
        stride ? splitOffset(remaining, *stride, symbols)
               : std::optional<Expr>(constant(0));
    if (!coordinate)
      return std::nullopt;
    plan.coordinates.push_back(*coordinate);
    plan.sizes.push_back(reader ? dimensions[*reader].extent : constant(1));
  }
  if (!sameExpr(remaining, constant(0)) || !fitsRadices(plan, symbols))
    return std::nullopt;
  return plan;
}

/// The read as a slice of its root's elements, split by its own strides:
/// where they nest but not inside the root's dimensions (the states a scan
/// packs after its rows, read as heads).
static std::optional<RectangularRead>
planFlatRead(const StridedRead &read, ArrayRef<ReadDimension> dimensions,
             const SymbolValues &symbols) {
  using mlir::ggml::shape_expr::constant;
  RectangularRead plan;
  plan.flatten = true;
  for (const ReadDimension &dimension : dimensions)
    if (!symbols.isAtMost(constant(1), dimension.stride))
      return std::nullopt;

  mlir::ggml::shape_expr::Arithmetic arithmetic = symbols.makeArithmetic();
  std::optional<Expr> rows =
      getRowCount(symbols, read.rootExtents, dimensions.front().stride);
  if (!rows)
    return std::nullopt;
  plan.radices.push_back(*rows);
  for (size_t i : llvm::seq<size_t>(1, dimensions.size())) {
    std::optional<Expr> radix = divideExactly(
        arithmetic, dimensions[i - 1].stride, dimensions[i].stride);
    if (!radix)
      return std::nullopt;
    plan.radices.push_back(*radix);
  }
  const bool below = !isUnit(dimensions.back().stride);
  if (below)
    plan.radices.push_back(dimensions.back().stride);
  plan.rootDimension.assign(plan.radices.size(), std::nullopt);
  plan.splits.push_back(
      llvm::to_vector(llvm::seq<int64_t>(plan.radices.size())));

  Expr remaining = read.offset;
  for (const ReadDimension &dimension : dimensions) {
    std::optional<Expr> coordinate =
        splitOffset(remaining, dimension.stride, symbols);
    if (!coordinate)
      return std::nullopt;
    plan.coordinates.push_back(*coordinate);
    plan.sizes.push_back(dimension.extent);
  }
  if (below) {
    plan.coordinates.push_back(remaining);
    plan.sizes.push_back(constant(1));
  } else if (!sameExpr(remaining, constant(0))) {
    return std::nullopt;
  }
  if (arithmetic.hasFailure() || !fitsRadices(plan, symbols))
    return std::nullopt;
  return plan;
}

static Value emitRectangularRead(mlir::ggml::ViewOp op, const StridedRead &read,
                                 ArrayRef<ReadDimension> dimensions,
                                 const RectangularRead &plan,
                                 SymbolValues &symbols,
                                 ConversionPatternRewriter &rewriter) {
  const Location loc = op.getLoc();
  auto resultType = cast<RankedTensorType>(op.getResult().getType());
  Type element = resultType.getElementType();
  const auto staticSize = [](const Expr &expression) {
    return expression.isConstant() ? expression.offset : ShapedType::kDynamic;
  };
  // A size a root dimension is whole is read off the root, the rest off the
  // request's symbols.
  const auto sizeOf = [&](const Expr &expression,
                          std::optional<int64_t> root) -> OpFoldResult {
    if (!expression.isConstant() && root &&
        sameExpr(expression, read.rootExtents[*root]))
      return tensor::DimOp::create(rewriter, loc, read.converted, *root)
          .getResult();
    return symbols.materializeSize(expression);
  };

  Value split = read.converted;
  if (plan.flatten) {
    std::optional<Expr> total = getProduct(symbols, read.rootExtents);
    split = tensor::CollapseShapeOp::create(
        rewriter, loc,
        RankedTensorType::get(
            {total ? staticSize(*total) : ShapedType::kDynamic}, element),
        split, SmallVector<ReassociationIndices>{{0, 1, 2, 3}});
  }
  SmallVector<int64_t> radixShape;
  for (const Expr &radix : plan.radices)
    radixShape.push_back(staticSize(radix));
  if (plan.radices.size() != plan.splits.size()) {
    SmallVector<OpFoldResult> radices;
    for (auto [radix, root] :
         llvm::zip_equal(plan.radices, plan.rootDimension)) {
      radices.push_back(sizeOf(radix, root));
      if (!radices.back())
        return {};
    }
    split = tensor::ExpandShapeOp::create(
        rewriter, loc, RankedTensorType::get(radixShape, element), split,
        plan.splits, radices);
  }

  // The slice, of the read's dimensions.
  SmallVector<int64_t> sliceShape;
  for (const ReadDimension &dimension : dimensions)
    sliceShape.push_back(staticSize(dimension.extent));
  const bool whole = llvm::all_of(
      llvm::zip_equal(plan.radices, plan.coordinates, plan.sizes),
      [](auto entry) {
        auto [radix, coordinate, size] = entry;
        return sameExpr(coordinate, mlir::ggml::shape_expr::constant(0)) &&
               sameExpr(size, radix);
      });
  Value slice = split;
  if (!whole || plan.radices.size() != dimensions.size()) {
    SmallVector<OpFoldResult> offsets, sizes;
    for (auto [coordinate, size, root] :
         llvm::zip_equal(plan.coordinates, plan.sizes, plan.rootDimension)) {
      offsets.push_back(symbols.materializeSize(coordinate));
      sizes.push_back(sizeOf(size, root));
      if (!offsets.back() || !sizes.back())
        return {};
    }
    slice = tensor::ExtractSliceOp::create(
        rewriter, loc, RankedTensorType::get(sliceShape, element), split,
        offsets, sizes,
        SmallVector<OpFoldResult>(plan.radices.size(),
                                  rewriter.getIndexAttr(1)));
  }
  if (cast<RankedTensorType>(slice.getType()) == resultType)
    return slice;

  // Each dimension of the read is its own dimensions and the unit ones
  // before them, the last also those after.
  SmallVector<ReassociationIndices> groups;
  int64_t next = 0;
  for (auto [index, dimension] : llvm::enumerate(dimensions)) {
    const int64_t end = index + 1 < dimensions.size() ? dimension.members.back()
                                                      : kGgmlRank - 1;
    ReassociationIndices group;
    for (; next <= end; ++next)
      group.push_back(next);
    groups.push_back(std::move(group));
  }
  SmallVector<OpFoldResult> resultShape;
  for (const Expr &extent : read.extents) {
    resultShape.push_back(symbols.materializeSize(extent));
    if (!resultShape.back())
      return {};
  }
  return tensor::ExpandShapeOp::create(rewriter, loc, resultType, slice, groups,
                                       resultShape);
}

/// Whether every element a read names lies inside its root.
static bool isGatherInBounds(const StridedRead &read,
                             const SymbolValues &symbols) {
  using mlir::ggml::shape_expr::constant;
  mlir::ggml::shape_expr::Arithmetic arithmetic = symbols.makeArithmetic();
  Expr last = read.offset;
  for (auto [extent, stride] : llvm::zip_equal(read.extents, read.strides)) {
    if (isUnit(extent))
      continue;
    if (!symbols.isNonNegative(stride))
      return false;
    last = arithmetic.add(
        last,
        arithmetic.multiply(arithmetic.add(extent, constant(-1)), stride));
  }
  std::optional<Expr> total = getProduct(symbols, read.rootExtents);
  if (arithmetic.hasFailure() || !symbols.isNonNegative(read.offset))
    return false;
  const Expr end = arithmetic.add(last, constant(1));
  if (total && symbols.isAtMost(end, *total))
    return true;
  // The source's elements are at least the product of each extent's least
  // value, and of one where that is less: GGML builds a view only inside a
  // source it has elements of (a window's columns, `ggml_view_4d`), so every
  // extent of it is at least one whatever the request.
  int64_t least = 1;
  for (const Expr &extent : read.rootExtents) {
    std::optional<std::pair<int64_t, int64_t>> bounds = symbols.range(extent);
    if (llvm::MulOverflow(
            least, std::max<int64_t>(1, bounds ? bounds->first : 1), least))
      return false;
  }
  std::optional<std::pair<int64_t, int64_t>> reach = symbols.range(end);
  return reach && reach->second <= least;
}

static Value emitGather(mlir::ggml::ViewOp op, const StridedRead &read,
                        SymbolValues &symbols,
                        ConversionPatternRewriter &rewriter) {
  const Location loc = op.getLoc();
  auto resultType = cast<RankedTensorType>(op.getResult().getType());
  FailureOr<Value> context = getHipContext(op, rewriter);
  if (failed(context))
    return {};
  SmallVector<Value> dynamicSizes, strides;
  for (int64_t dimension : llvm::seq<int64_t>(kGgmlRank)) {
    if (resultType.isDynamicDim(dimension))
      dynamicSizes.push_back(symbols.materialize(read.extents[dimension]));
    strides.push_back(symbols.materialize(read.strides[dimension]));
  }
  Value offset = symbols.materialize(read.offset);
  if (!offset || llvm::is_contained(dynamicSizes, Value()) ||
      llvm::is_contained(strides, Value()))
    return {};
  Value output =
      tensor::EmptyOp::create(rewriter, loc, resultType.getShape(),
                              resultType.getElementType(), dynamicSizes);
  auto gather = hip::StridedGatherOp::create(
      rewriter, loc, TypeRange{resultType}, *context, read.converted, offset,
      strides, output);
  return gather.getResultTensors().front();
}

struct ViewConversion final : OpConversionPattern<mlir::ggml::ViewOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(mlir::ggml::ViewOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!resultType || resultType.getRank() != kGgmlRank)
      return op.emitOpError("HIP lowering requires a rank-4 view");
    std::optional<int64_t> elementBytes =
        getElementBytes(resultType.getElementType());
    if (!elementBytes)
      return op.emitOpError("HIP lowering requires a view of whole-byte "
                            "integer or floating-point elements");
    if (resultType.hasStaticShape() && resultType.getNumElements() == 0) {
      rewriter.replaceOpWithNewOp<tensor::EmptyOp>(
          op, resultType.getShape(), resultType.getElementType(), ValueRange{});
      return success();
    }

    SmallVector<StridedRead, 2> reads =
        describeView(op, adaptor.getInput(), rewriter, *elementBytes);
    if (reads.empty())
      return op.emitOpError("HIP lowering requires a view of a dense value "
                            "whose extents, strides and offset are affine");
    SymbolValues symbols(op, rewriter);
    Value lowered;
    for (const StridedRead &read : reads) {
      SmallVector<ReadDimension, 4> dimensions =
          getReadDimensions(read, symbols);
      std::optional<RectangularRead> plan =
          planAlignedRead(read, dimensions, symbols);
      if (!plan)
        plan = planFlatRead(read, dimensions, symbols);
      if (plan) {
        lowered =
            emitRectangularRead(op, read, dimensions, *plan, symbols, rewriter);
        break;
      }
    }
    if (!lowered) {
      const StridedRead *inBounds =
          llvm::find_if(reads, [&](const StridedRead &read) {
            return isGatherInBounds(read, symbols);
          });
      if (inBounds == reads.end())
        return op.emitOpError("HIP lowering cannot prove that the view "
                              "stays inside its storage");
      lowered = emitGather(op, *inBounds, symbols, rewriter);
    }
    if (!lowered)
      return op.emitOpError("HIP lowering cannot read the request's sizes "
                            "the view depends on at run time");
    if (Operation *producer = lowered.getDefiningOp())
      copyGgmlResultProvenanceAttrs(op, producer);
    rewriter.replaceOp(op, lowered);
    return success();
  }
};

/// GGML's CONCAT as `tensor.concat` along the joined dimension, every other
/// extent proven equal and the joined one proven the operands' sum - a
/// number added to the other's, or two extents that vary added.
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
      else
        proven = haveGgmlDimensionExtentSum(op.getLhs(), op.getRhs(),
                                            op.getResult(), current);
      if (!proven) {
        return op.emitOpError() << "cannot prove concatenated GGML dimension "
                                << current << " the operands' sum";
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

  // (I64 to I32: a state write's row indices read back by GET_ROWS.)
  return (source.isF32() &&
          (destination.isF16() || destination.isInteger(32))) ||
         (destination.isF32() && (source.isF16() || source.isInteger(32))) ||
         (source.isInteger(64) && destination.isInteger(32));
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
    for (int64_t dimension : llvm::seq<int64_t>(sourceType.getRank())) {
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

/// Whether `byteStrides` are the dense ones of `value`'s extents. A dimension
/// of one element steps nowhere, so its stride is not asked.
static bool hasDenseStrideExprs(Value value, ArrayRef<Attribute> byteStrides) {
  using mlir::ggml::shape_expr::constant;
  auto type = dyn_cast<RankedTensorType>(value.getType());
  std::optional<SmallVector<Expr, 4>> extents = getExtentExprs(value);
  std::optional<int64_t> elementBytes =
      type ? getElementBytes(type.getElementType()) : std::nullopt;
  if (!extents || !elementBytes || byteStrides.size() != kGgmlRank)
    return false;
  mlir::ggml::shape_expr::Arithmetic arithmetic;
  mlir::ggml::declareModuleProducts(mlir::ggml::getScope(value), arithmetic);
  Expr expected = constant(*elementBytes);
  for (int64_t dimension : llvm::seq<int64_t>(kGgmlRank)) {
    const Expr &extent = (*extents)[kGgmlRank - 1 - dimension];
    if (isUnit(extent))
      continue;
    std::optional<Expr> stride =
        mlir::ggml::getShapeExprView(byteStrides[dimension]);
    if (arithmetic.hasFailure() || !stride || !sameExpr(*stride, expected))
      return false;
    expected = arithmetic.multiply(expected, extent);
  }
  return true;
}

static LogicalResult verifyCpyDestinationLayout(mlir::ggml::CpyOp op) {
  Value destination = op.getDestination();
  if (!destination) {
    return success();
  }
  if (!hasProvenDenseCpyDestination(destination)) {
    return op.emitOpError(
        "HIP lowering requires a dense explicit destination layout");
  }

  if (ArrayRef<Attribute> byteStrides = getConvertedGgmlStrides(destination);
      !byteStrides.empty() && !hasDenseStrideExprs(destination, byteStrides)) {
    return op.emitOpError(
        "HIP lowering requires dense explicit destination byte strides");
  }

  if (deriveConvertedContiguity(op.getResult()) ==
      mlir::ggml::Contiguity::Strided) {
    return op.emitOpError("HIP lowering requires a dense CPY result layout");
  }
  if (ArrayRef<Attribute> byteStrides = getConvertedGgmlStrides(op.getResult());
      !byteStrides.empty() &&
      !hasDenseStrideExprs(op.getResult(), byteStrides)) {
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

    if (destination && failed(verifyCpyDestinationLayout(op))) {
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
    for (int64_t ggmlInputDim : llvm::seq<int64_t>(kGgmlRank)) {
      inverseAxes[ggmlAxes[ggmlInputDim]] = ggmlInputDim;
    }
    SmallVector<int64_t> mlirPermutation(kGgmlRank);
    for (int64_t mlirDim : llvm::seq<int64_t>(kGgmlRank)) {
      mlirPermutation[mlirDim] =
          kGgmlRank - 1 - inverseAxes[kGgmlRank - 1 - mlirDim];
    }

    for (int64_t outputDim : llvm::seq<int64_t>(kGgmlRank)) {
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
    for (int64_t i : llvm::seq<int64_t>(kGgmlRank)) {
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
    for (int64_t outputDim : llvm::seq<int64_t>(kGgmlRank)) {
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
               ReshapeConversion, ViewConversion>(patterns.getContext());
}

} // namespace mlir::hip
