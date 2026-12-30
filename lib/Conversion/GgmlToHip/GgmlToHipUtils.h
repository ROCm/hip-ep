/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- GgmlToHipUtils.h - Shared GGML-to-HIP helpers -----*- C++ -*-===//
//
// This header is deliberately independent of the ONNX frontend. It contains
// only utilities shared by direct conversions from registered ggml operations
// to HIP and standard MLIR operations.
//
//===----------------------------------------------------------------------===//

#ifndef HIP_CONVERSION_GGMLTOHIP_GGMLTOHIPUTILS_H
#define HIP_CONVERSION_GGMLTOHIP_GGMLTOHIPUTILS_H

#include "hip/Conversion/GgmlToHip/Passes.h"
#include "hip/Dialect/Ggml/IR/GgmlLayout.h"
#include "hip/Dialect/Ggml/IR/GgmlOps.h"
#include "hip/Dialect/Ggml/IR/GgmlProvenance.h"
#include "hip/Dialect/Ggml/IR/GgmlShapeExpr.h"
#include "hip/Dialect/Ggml/IR/GgmlSymbols.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/IR/HipKQuant.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/MathExtras.h"

#include <limits>
#include <optional>
#include <string>
#include <tuple>

namespace mlir {
namespace hip {

struct GgmlKQuantFormatInfo {
  kquant::Format format;
  int64_t blockElements;
  int64_t blockBytes;
};

/// Return the ONNX TensorProto numeric code used by hip.cast's `to`
/// attribute.
inline std::optional<int64_t> getHipCastElementTypeCode(Type type) {
  if (type.isF32())
    return 1;
  if (type.isInteger(8))
    return 3;
  if (type.isInteger(16))
    return 5;
  if (type.isInteger(32))
    return 6;
  if (type.isInteger(64))
    return 7;
  if (type.isF16())
    return 10;
  if (type.isF64())
    return 11;
  if (type.isBF16())
    return 16;
  return std::nullopt;
}

/// The weight formats the native kernels read where llama.cpp loaded them.
inline std::optional<GgmlKQuantFormatInfo>
getGgmlKQuantFormatInfo(StringRef encoding) {
  std::optional<kquant::Format> format = kquant::parseGgmlTypeName(encoding);
  if (!format)
    return std::nullopt;
  return GgmlKQuantFormatInfo{*format, kquant::getBlockElements(*format),
                              kquant::getBlockBytes(*format)};
}

/// Return the runtime context threaded through argument zero by
/// `hip-add-context-arg`.
inline FailureOr<Value> getHipContext(Operation *op, PatternRewriter &) {
  auto function = op->getParentOfType<func::FuncOp>();
  if (!function) {
    return op->emitOpError("is not inside func.func");
  }
  if (function.isDeclaration() ||
      function.getBody().front().getNumArguments() == 0) {
    return op->emitOpError(
        "requires a parent function with an argument zero; run "
        "hip-add-context-arg first");
  }

  Value context = function.getBody().front().getArgument(0);
  if (!isa<hip::ContextType>(context.getType())) {
    return op->emitOpError(
        "requires function argument zero to be !hip.context; run "
        "hip-add-context-arg first");
  }
  return context;
}

/// Whether `quantize` quantizes its activation as it is: no scale, activation
/// or gate on the way.
inline bool isPlainQuantize(QuantizeQ8_1Op quantize) {
  return !quantize.getGate() && quantize.getInputActivation() == "none" &&
         quantize.getInputScale().convertToFloat() == 1.0f;
}

/// The product of `type`'s static extents.
inline int64_t staticProduct(RankedTensorType type) {
  int64_t product = 1;
  for (int64_t extent : type.getShape())
    if (!ShapedType::isDynamic(extent))
      product *= extent;
  return product;
}

/// The element count of `value`, a ranked tensor.
inline Value elementCount(OpBuilder &builder, Location loc, Value value) {
  auto type = cast<RankedTensorType>(value.getType());
  Value elements =
      arith::ConstantIndexOp::create(builder, loc, staticProduct(type));
  for (int64_t i : llvm::seq<int64_t>(type.getRank()))
    if (type.isDynamicDim(i))
      elements = arith::MulIOp::create(
          builder, loc, tensor::DimOp::create(builder, loc, value, i),
          elements);
  return elements;
}

/// `source`'s elements as `type` (one dynamic extent at most, then their
/// count over `type`'s static extents): a collapse to one extent and an
/// expand, which keep the elements' order.
inline Value reshapeElementsTo(OpBuilder &builder, Location loc, Value source,
                               RankedTensorType type) {
  if (source.getType() == type)
    return source;
  auto sourceType = cast<RankedTensorType>(source.getType());
  Value elements = elementCount(builder, loc, source);
  ReassociationIndices all;
  for (int64_t i : llvm::seq<int64_t>(sourceType.getRank()))
    all.push_back(i);
  Value flat = tensor::CollapseShapeOp::create(
      builder, loc, source, ArrayRef<ReassociationIndices>{all});
  SmallVector<OpFoldResult> extents;
  for (int64_t extent : type.getShape())
    extents.push_back(ShapedType::isDynamic(extent)
                          ? OpFoldResult(arith::DivUIOp::create(
                                builder, loc, elements,
                                arith::ConstantIndexOp::create(
                                    builder, loc, staticProduct(type))))
                          : OpFoldResult(builder.getIndexAttr(extent)));
  ReassociationIndices group;
  for (int64_t i : llvm::seq<int64_t>(type.getRank()))
    group.push_back(i);
  return tensor::ExpandShapeOp::create(
      builder, loc, type, flat, ArrayRef<ReassociationIndices>{group}, extents);
}

/// Create a DPS tensor.empty whose dynamic extents are taken positionally
/// from a same-rank shaped value.
inline Value createGgmlEmptyTensor(OpBuilder &builder, Location loc,
                                   RankedTensorType resultType,
                                   Value shapeSource) {
  auto sourceType = dyn_cast<RankedTensorType>(shapeSource.getType());
  if (!sourceType) {
    emitError(loc) << "cannot materialize a dynamic tensor shape from "
                   << shapeSource.getType() << "; expected a ranked tensor";
    return {};
  }
  if (sourceType.getRank() != resultType.getRank()) {
    emitError(loc) << "cannot materialize rank-" << resultType.getRank()
                   << " tensor shape from rank-" << sourceType.getRank()
                   << " shape source";
    return {};
  }

  SmallVector<Value> dynamicSizes;
  for (int64_t dimension : llvm::seq<int64_t>(resultType.getRank())) {
    if (resultType.isDynamicDim(dimension)) {
      dynamicSizes.push_back(
          tensor::DimOp::create(builder, loc, shapeSource, dimension));
    }
  }
  auto empty =
      tensor::EmptyOp::create(builder, loc, resultType.getShape(),
                              resultType.getElementType(), dynamicSizes);
  return empty.getResult();
}

/// A DPS tensor.empty for a GGML matrix product: the input's rows and
/// batches, the weight's output width.
inline Value createGgmlMatmulEmptyTensor(OpBuilder &builder, Location loc,
                                         RankedTensorType resultType,
                                         Value input, Value weight) {
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  auto weightType = dyn_cast<RankedTensorType>(weight.getType());
  if (!inputType || !weightType || resultType.getRank() != 4 ||
      inputType.getRank() != 4 || weightType.getRank() != 4) {
    emitError(loc) << "cannot materialize a matmul result shape from "
                   << input.getType() << " and " << weight.getType();
    return {};
  }
  SmallVector<Value> dynamicSizes;
  for (int64_t dimension : llvm::seq<int64_t>(4)) {
    if (resultType.isDynamicDim(dimension)) {
      dynamicSizes.push_back(
          dimension < 3 ? tensor::DimOp::create(builder, loc, input, dimension)
                        : tensor::DimOp::create(builder, loc, weight, 2));
    }
  }
  return tensor::EmptyOp::create(builder, loc, resultType.getShape(),
                                 resultType.getElementType(), dynamicSizes)
      .getResult();
}

/// Create a DPS tensor.empty for a NumPy-style broadcast result. Each dynamic
/// extent is read from the first operand that contributes a non-unit dimension
/// at the corresponding right-aligned axis.
inline FailureOr<Value>
createGgmlBroadcastEmptyTensor(OpBuilder &builder, Location loc,
                               RankedTensorType resultType,
                               ValueRange operands) {
  const int64_t resultRank = resultType.getRank();
  SmallVector<Value> dynamicSizes;
  for (int64_t resultDim : llvm::seq<int64_t>(resultRank)) {
    if (!resultType.isDynamicDim(resultDim)) {
      continue;
    }

    Value chosen;
    int64_t chosenDim = -1;
    Value fallback;
    int64_t fallbackDim = -1;
    for (Value operand : operands) {
      auto operandType = dyn_cast<RankedTensorType>(operand.getType());
      if (!operandType) {
        continue;
      }
      const int64_t rankOffset = resultRank - operandType.getRank();
      if (rankOffset < 0 || resultDim < rankOffset) {
        continue;
      }
      const int64_t operandDim = resultDim - rankOffset;
      if (!fallback) {
        fallback = operand;
        fallbackDim = operandDim;
      }
      if (!operandType.isDynamicDim(operandDim) &&
          operandType.getDimSize(operandDim) == 1) {
        continue;
      }
      chosen = operand;
      chosenDim = operandDim;
      break;
    }
    if (!chosen) {
      chosen = fallback;
      chosenDim = fallbackDim;
    }
    if (!chosen) {
      return failure();
    }
    dynamicSizes.push_back(
        tensor::DimOp::create(builder, loc, chosen, chosenDim));
  }

  return Value(tensor::EmptyOp::create(builder, loc, resultType.getShape(),
                                       resultType.getElementType(),
                                       dynamicSizes));
}

/// The extents a value's layout says, innermost first, whether or not it still
/// has one.
///
/// A conversion replaces producers as it goes, so by the time a pattern asks,
/// an operand may already be the `hip` operation that replaced it -- whose type
/// belongs to a dialect that carries no layout, and which was handed the
/// extents as attributes instead. Both are read here so that no pattern has to
/// know which of the two it is looking at.
inline ArrayRef<Attribute> getConvertedGgmlExtents(Value value) {
  if (mlir::ggml::LayoutAttr layout = mlir::ggml::getGgmlLayout(value))
    return layout.getExtents();
  if (auto extents = dyn_cast_or_null<ArrayAttr>(
          ggml::getProvenanceAttr(value, "ggml.ne"))) {
    return extents.getValue();
  }
  return {};
}

/// The byte strides a value's layout says, read the same way.
inline ArrayRef<Attribute> getConvertedGgmlStrides(Value value) {
  if (mlir::ggml::LayoutAttr layout = mlir::ggml::getGgmlLayout(value))
    return layout.getStrides();
  if (auto strides = dyn_cast_or_null<ArrayAttr>(
          ggml::getProvenanceAttr(value, "ggml.nb"))) {
    return strides.getValue();
  }
  return {};
}

/// Where a value begins in its buffer, read the same way, or null when it says
/// nothing about that.
inline Attribute getConvertedGgmlOffset(Value value) {
  if (mlir::ggml::LayoutAttr layout = mlir::ggml::getGgmlLayout(value))
    return layout.getOffset();
  return ggml::getProvenanceAttr(value, "ggml.storage_offset");
}

/// Whether reading `value` linearly walks its elements in order, answered from
/// wherever its layout currently is.
inline std::optional<mlir::ggml::Contiguity>
deriveConvertedContiguity(Value value) {
  ArrayRef<Attribute> extents = getConvertedGgmlExtents(value);
  ArrayRef<Attribute> strides = getConvertedGgmlStrides(value);
  if (extents.empty() || strides.empty())
    return std::nullopt;
  std::optional<mlir::ggml::BlockLayout> layout =
      mlir::ggml::getStorageLayout(value);
  if (!layout)
    return mlir::ggml::Contiguity::Varies;
  return mlir::ggml::deriveContiguity(extents, strides, *layout,
                                      mlir::ggml::getScope(value));
}

/// Return true when every captured execution mode proves that an operation
/// result has canonical dense storage.
inline bool hasDenseOutputEvidence(Operation *op) {
  if (op->getNumResults() == 1) {
    if (std::optional<mlir::ggml::Contiguity> derived =
            deriveConvertedContiguity(op->getResult(0))) {
      return *derived == mlir::ggml::Contiguity::Dense;
    }
  }
  auto contiguous = op->getAttrOfType<BoolAttr>("ggml.contiguous");
  return contiguous && contiguous.getValue();
}

/// Return true when reading `value` linearly preserves its logical tensor
/// semantics. Standard tensor values are dense by construction; live GGML
/// producers require explicit positive capture evidence.
inline bool hasDenseInputEvidence(Value value) {
  // A value that still states its GGML layout answers for itself; one that
  // carries only the conclusion was produced by a conversion that derived it
  // while the layout was still there.
  if (std::optional<mlir::ggml::Contiguity> derived =
          deriveConvertedContiguity(value)) {
    return *derived == mlir::ggml::Contiguity::Dense;
  }
  Attribute contiguous = ggml::getProvenanceAttr(value, "ggml.contiguous");
  if (auto flag = dyn_cast_or_null<BoolAttr>(contiguous))
    return flag.getValue();
  if (contiguous)
    return false;

  Operation *producer = value.getDefiningOp();
  return !producer || producer->getName().getDialectNamespace() != "ggml";
}

/// Retain result/storage identity on a replacement producer while a full
/// conversion still contains GGML users. Control metadata describes the source
/// operation itself and must not be copied, and neither must the operation's
/// own name: the target is not that operation.
inline void copyGgmlResultProvenanceAttrs(Operation *source,
                                          Operation *target) {
  for (StringRef name :
       {"ggml.storage_byte_length", "ggml.value_id", "ggml.source_name"}) {
    if (Attribute attribute = source->getAttr(name))
      target->setAttr(name, attribute);
  }
  if (source->getNumResults() != 1)
    return;
  OpBuilder builder(source);

  // The layout is the source's type, and the target's type belongs to a dialect
  // that does not carry one, so what is still needed of it travels as
  // attributes: the extents and strides for the readers that walk them, and
  // whether the bytes are dense for the readers that only want the conclusion.
  for (StringRef name : {"ggml.ne", "ggml.nb", "ggml.storage_offset"}) {
    if (Attribute attribute = source->getAttr(name))
      target->setAttr(name, attribute);
  }
  if (std::optional<mlir::ggml::Contiguity> derived =
          deriveConvertedContiguity(source->getResult(0))) {
    target->setAttr(
        "ggml.contiguous",
        builder.getBoolAttr(*derived == mlir::ggml::Contiguity::Dense));
  }
}

/// The graph-declared expression for one MLIR tensor dimension.
inline Attribute getGgmlDimensionExpression(Value value, int64_t dimension,
                                            int64_t rank) {
  ArrayRef<Attribute> extents = getConvertedGgmlExtents(value);
  if (extents.size() == static_cast<size_t>(rank))
    return extents[rank - 1 - dimension];

  // Modules written before #ggml.layout was introduced carry shape
  // expressions in MLIR dimension order; keep that representation readable.
  // Static dimensions need no attribute fallback because the caller can read
  // them from the ranked tensor type.
  if (auto shape = dyn_cast_or_null<ArrayAttr>(
          ggml::getProvenanceAttr(value, "ggml.shape_expr"))) {
    if (shape.size() == static_cast<size_t>(rank))
      return shape[dimension];
  }
  return {};
}

/// Prove that two tensor dimensions have the same runtime extent. Static
/// dimensions compare directly. Dynamic dimensions must carry identical GGML
/// shape expressions because RankedTensorType represents every symbolic extent
/// as the same anonymous `?`.
inline bool haveEquivalentGgmlDimensionExtent(Value lhs, int64_t lhsDimension,
                                              Value rhs, int64_t rhsDimension) {
  auto lhsType = dyn_cast<RankedTensorType>(lhs.getType());
  auto rhsType = dyn_cast<RankedTensorType>(rhs.getType());
  if (!lhsType || !rhsType || lhsDimension < 0 || rhsDimension < 0 ||
      lhsDimension >= lhsType.getRank() || rhsDimension >= rhsType.getRank()) {
    return false;
  }

  const int64_t lhsExtent = lhsType.getDimSize(lhsDimension);
  const int64_t rhsExtent = rhsType.getDimSize(rhsDimension);
  const bool lhsDynamic = ShapedType::isDynamic(lhsExtent);
  const bool rhsDynamic = ShapedType::isDynamic(rhsExtent);
  if (!lhsDynamic && !rhsDynamic) {
    return lhsExtent == rhsExtent;
  }
  if (lhsDynamic != rhsDynamic) {
    return false;
  }

  Attribute lhsExpression =
      getGgmlDimensionExpression(lhs, lhsDimension, lhsType.getRank());
  Attribute rhsExpression =
      getGgmlDimensionExpression(rhs, rhsDimension, rhsType.getRank());
  return lhsExpression && rhsExpression && lhsExpression == rhsExpression;
}

/// Prove that `result == input + constant` for one tensor dimension: GGML's
/// CONCAT where exactly one operand contributes a dynamic extent.
inline bool haveGgmlDimensionExtentWithOffset(Value input,
                                              int64_t inputDimension,
                                              Value result,
                                              int64_t resultDimension,
                                              int64_t constant) {
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  auto resultType = dyn_cast<RankedTensorType>(result.getType());
  if (!inputType || !resultType || inputDimension < 0 || resultDimension < 0 ||
      inputDimension >= inputType.getRank() ||
      resultDimension >= resultType.getRank() || constant < 0) {
    return false;
  }
  const int64_t inputExtent = inputType.getDimSize(inputDimension);
  const int64_t resultExtent = resultType.getDimSize(resultDimension);
  const bool inputDynamic = ShapedType::isDynamic(inputExtent);
  const bool resultDynamic = ShapedType::isDynamic(resultExtent);
  if (!inputDynamic && !resultDynamic) {
    return inputExtent <= std::numeric_limits<int64_t>::max() - constant &&
           inputExtent + constant == resultExtent;
  }
  if (!inputDynamic || !resultDynamic)
    return false;
  std::optional<mlir::ggml::ShapeExprView> inputView =
      mlir::ggml::getShapeExprView(getGgmlDimensionExpression(
          input, inputDimension, inputType.getRank()));
  std::optional<mlir::ggml::ShapeExprView> resultView =
      mlir::ggml::getShapeExprView(getGgmlDimensionExpression(
          result, resultDimension, resultType.getRank()));
  if (!inputView || !resultView)
    return false;
  // The two extents differ by `constant` exactly when they vary with the
  // request identically and their offsets differ by it.
  return inputView->hasSameTerms(*resultView) &&
         inputView->offset <= std::numeric_limits<int64_t>::max() - constant &&
         inputView->offset + constant == resultView->offset;
}

/// One tensor dimension's extent as an expression: its number where the type
/// states one, else the graph-declared expression.
inline std::optional<mlir::ggml::ShapeExprView>
getGgmlDimensionView(Value value, int64_t dimension) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || dimension < 0 || dimension >= type.getRank())
    return std::nullopt;
  if (!type.isDynamicDim(dimension)) {
    mlir::ggml::ShapeExprView view;
    view.offset = type.getDimSize(dimension);
    return view;
  }
  return mlir::ggml::getShapeExprView(
      getGgmlDimensionExpression(value, dimension, type.getRank()));
}

/// Prove that `result == lhs + rhs` for one tensor dimension: GGML's CONCAT
/// of operands whose joined extents both vary (a window's past rows and the
/// step's new ones).
inline bool haveGgmlDimensionExtentSum(Value lhs, Value rhs, Value result,
                                       int64_t dimension) {
  std::optional<mlir::ggml::ShapeExprView> a =
      getGgmlDimensionView(lhs, dimension);
  std::optional<mlir::ggml::ShapeExprView> b =
      getGgmlDimensionView(rhs, dimension);
  std::optional<mlir::ggml::ShapeExprView> sum =
      getGgmlDimensionView(result, dimension);
  if (!a || !b || !sum)
    return false;
  llvm::SmallDenseMap<StringRef, int64_t, 4> coefficients;
  for (const auto &[name, coefficient] : a->terms)
    coefficients[name] += coefficient;
  for (const auto &[name, coefficient] : b->terms)
    coefficients[name] += coefficient;
  for (const auto &[name, coefficient] : sum->terms)
    coefficients[name] -= coefficient;
  int64_t offset = 0;
  if (llvm::AddOverflow(a->offset, b->offset, offset))
    return false;
  return offset == sum->offset &&
         llvm::all_of(coefficients,
                      [](const auto &entry) { return entry.second == 0; });
}

/// Prove that the sole dynamic input/result dimensions carry the same
/// graph-declared expression. Ranked tensor types erase symbolic identity to
/// anonymous `?`, so type equality alone cannot distinguish T from T-1.
inline bool haveEquivalentGgmlDynamicExtent(Operation *op, Value input,
                                            RankedTensorType inputType,
                                            RankedTensorType resultType) {
  SmallVector<int64_t> inputDynamic;
  SmallVector<int64_t> resultDynamic;
  for (int64_t dim = 0; dim < inputType.getRank(); ++dim) {
    if (inputType.isDynamicDim(dim)) {
      inputDynamic.push_back(dim);
    }
  }
  for (int64_t dim = 0; dim < resultType.getRank(); ++dim) {
    if (resultType.isDynamicDim(dim)) {
      resultDynamic.push_back(dim);
    }
  }
  if (inputDynamic.empty() && resultDynamic.empty()) {
    return true;
  }
  if (inputDynamic.size() != 1 || resultDynamic.size() != 1 ||
      inputType.getRank() != resultType.getRank()) {
    return false;
  }

  return haveEquivalentGgmlDimensionExtent(
      input, inputDynamic.front(), op->getResult(0), resultDynamic.front());
}

/// The request's sizes as the module names them (`ggml.symbols`): what is
/// known of each at compile time, and its value at run time.
///
/// A symbol's value is read off an argument of the function an extent of
/// which is a multiple of it, plus a constant (a symbol enters at the
/// runtime inputs); a declared product off its factors, a factor off the
/// product and the other factor. Every value is built at the builder's
/// insertion point when first asked for, so the reader must ask where all
/// its uses are dominated.
class SymbolValues {
public:
  using Expr = mlir::ggml::shape_expr::Expr;

  SymbolValues(Operation *op, OpBuilder &builder)
      : op(op), builder(builder), loc(op->getLoc()) {
    mlir::ggml::declareModuleProducts(op, arithmetic);
    auto module = op->getParentOfType<ModuleOp>();
    std::string reason;
    auto symbols = mlir::ggml::readSymbolDeclarations(
        module ? module->getAttr("ggml.symbols") : Attribute{}, reason);
    if (succeeded(symbols))
      declarations = std::move(*symbols);
    for (const mlir::ggml::SymbolDeclaration &declaration : declarations) {
      auto factors = declaration.attributes.getAs<ArrayAttr>("product");
      auto a = factors && factors.size() == 2 ? dyn_cast<StringAttr>(factors[0])
                                              : StringAttr();
      auto b = factors && factors.size() == 2 ? dyn_cast<StringAttr>(factors[1])
                                              : StringAttr();
      if (a && b)
        products.push_back(
            {declaration.name.getValue(), a.getValue(), b.getValue()});
    }
  }

  /// Arithmetic that may multiply the module's declared products.
  mlir::ggml::shape_expr::Arithmetic makeArithmetic() const {
    return arithmetic;
  }

  /// The least and greatest value `expression` takes over the declared
  /// ranges, or nullopt when a symbol it names has none.
  std::optional<std::pair<int64_t, int64_t>>
  range(const Expr &expression) const {
    int64_t least = expression.offset, most = expression.offset;
    for (auto [name, coefficient] : expression.terms) {
      std::optional<std::pair<int64_t, int64_t>> bounds = symbolRange(name);
      if (!bounds)
        return std::nullopt;
      int64_t low = 0, high = 0;
      if (llvm::MulOverflow(coefficient, bounds->first, low) ||
          llvm::MulOverflow(coefficient, bounds->second, high))
        return std::nullopt;
      if (low > high)
        std::swap(low, high);
      if (llvm::AddOverflow(least, low, least) ||
          llvm::AddOverflow(most, high, most))
        return std::nullopt;
    }
    return std::make_pair(least, most);
  }

  /// Whether `expression` is at least zero for every request.
  bool isNonNegative(const Expr &expression) const {
    std::optional<std::pair<int64_t, int64_t>> bounds = range(expression);
    return bounds && bounds->first >= 0;
  }

  /// Whether `lhs` is at most `rhs` for every request.
  bool isAtMost(const Expr &lhs, const Expr &rhs) const {
    mlir::ggml::shape_expr::Arithmetic local = arithmetic;
    Expr difference = local.add(rhs, local.scale(lhs, -1));
    return !local.hasFailure() && isNonNegative(difference);
  }

  /// `expression` as an index, or null when a symbol it names cannot be
  /// read.
  Value materialize(const Expr &expression) {
    Value total;
    for (auto [name, coefficient] : expression.terms) {
      Value value = get(name);
      if (!value)
        return {};
      if (coefficient != 1)
        value = arith::MulIOp::create(
            builder, loc, value,
            arith::ConstantIndexOp::create(builder, loc, coefficient));
      total =
          total ? arith::AddIOp::create(builder, loc, total, value).getResult()
                : value;
    }
    if (!total || expression.offset != 0) {
      Value constant =
          arith::ConstantIndexOp::create(builder, loc, expression.offset);
      total =
          total
              ? arith::AddIOp::create(builder, loc, total, constant).getResult()
              : constant;
    }
    return total;
  }

  /// `expression` as a size: an attribute when it is constant.
  OpFoldResult materializeSize(const Expr &expression) {
    if (expression.isConstant())
      return builder.getIndexAttr(expression.offset);
    return materialize(expression);
  }

private:
  struct Product {
    StringRef product, a, b;
  };

  std::optional<std::pair<int64_t, int64_t>>
  symbolRange(StringRef name, unsigned depth = 0) const {
    if (const mlir::ggml::SymbolDeclaration *declaration =
            mlir::ggml::findSymbolDeclaration(declarations, name);
        declaration && declaration->minimum && declaration->maximum)
      return std::make_pair(*declaration->minimum, *declaration->maximum);
    // A product no bound was declared for is bounded by its factors'.
    for (const Product &p : products) {
      if (p.product != name || depth > products.size())
        continue;
      auto a = symbolRange(p.a, depth + 1), b = symbolRange(p.b, depth + 1);
      int64_t low = 0, high = 0;
      if (a && b && a->first >= 0 && b->first >= 0 &&
          !llvm::MulOverflow(a->first, b->first, low) &&
          !llvm::MulOverflow(a->second, b->second, high))
        return std::make_pair(low, high);
    }
    return std::nullopt;
  }

  Value get(StringRef name, unsigned depth = 0) {
    if (auto known = values.find(name); known != values.end())
      return known->second;
    Value value = readArgument(name);
    for (const Product &p : products) {
      if (value || depth > products.size())
        break;
      if (p.product == name) {
        Value a = get(p.a, depth + 1), b = a ? get(p.b, depth + 1) : Value();
        if (b)
          value = arith::MulIOp::create(builder, loc, a, b);
      } else if (p.a == name || p.b == name) {
        Value whole = get(p.product, depth + 1);
        Value other = whole ? get(p.a == name ? p.b : p.a, depth + 1) : Value();
        if (other)
          value = arith::DivUIOp::create(builder, loc, whole, other);
      }
    }
    if (value)
      values[name] = value;
    return value;
  }

  /// The symbol off an argument extent `coefficient * symbol + offset`, a
  /// unit multiple preferred.
  Value readArgument(StringRef name) {
    auto function = op->getParentOfType<func::FuncOp>();
    if (!function || function.isDeclaration())
      return {};
    BlockArgument found;
    int64_t foundDimension = 0;
    Expr foundExtent;
    for (BlockArgument argument : function.getArguments()) {
      auto type = dyn_cast<RankedTensorType>(argument.getType());
      if (!type)
        continue;
      for (int64_t dimension : llvm::seq<int64_t>(type.getRank())) {
        if (!type.isDynamicDim(dimension))
          continue;
        std::optional<Expr> extent = mlir::ggml::getShapeExprView(
            getGgmlDimensionExpression(argument, dimension, type.getRank()));
        std::optional<std::pair<StringRef, int64_t>> term =
            extent ? extent->getSingleTerm() : std::nullopt;
        if (!term || term->first != name || term->second <= 0)
          continue;
        if (!found || term->second < foundExtent.terms.front().second) {
          found = argument;
          foundDimension = dimension;
          foundExtent = *extent;
        }
      }
    }
    if (!found)
      return {};
    Value value = tensor::DimOp::create(builder, loc, found, foundDimension);
    if (foundExtent.offset != 0)
      value = arith::SubIOp::create(
          builder, loc, value,
          arith::ConstantIndexOp::create(builder, loc, foundExtent.offset));
    const int64_t coefficient = foundExtent.terms.front().second;
    if (coefficient != 1)
      value = arith::DivUIOp::create(
          builder, loc, value,
          arith::ConstantIndexOp::create(builder, loc, coefficient));
    return value;
  }

  Operation *op;
  OpBuilder &builder;
  Location loc;
  mlir::ggml::shape_expr::Arithmetic arithmetic;
  SmallVector<mlir::ggml::SymbolDeclaration> declarations;
  SmallVector<Product> products;
  llvm::StringMap<Value> values;
};

void populateGgmlBasicConversionPatterns(RewritePatternSet &patterns);
void populateGgmlFusionPatterns(RewritePatternSet &patterns);
void populateGgmlArgsortPrefixFusionPatterns(RewritePatternSet &patterns);
void populateGgmlMoeRoutingFusionPatterns(RewritePatternSet &patterns);
void populateGgmlRmsNormScaleFusionPatterns(RewritePatternSet &patterns);
void populateGgmlRmsNormConversionPatterns(RewritePatternSet &patterns);
void populateHipAddRmsNormQ8FusionPatterns(RewritePatternSet &patterns);
/// Up to four hip.kquant_matmul_q8_1 of one activation, format and K as one
/// hip.kquant_matmul_q8_1_parts.
void populateHipProjectionMergingPatterns(RewritePatternSet &patterns);
/// A quantization of a K-quant product's output (and its squared ReLU) done
/// by the product as it writes it (its quantized output).
void populateHipQuantizedOutputPatterns(RewritePatternSet &patterns);
/// A shared expert's down projection added to the routes' weighted sum, made
/// by the weighted sum (before the quantized outputs: it reads its
/// activation's Q8_1 rows for any number of rows).
void populateHipSharedExpertFoldPatterns(RewritePatternSet &patterns);
/// The row-wise chains between projections (RMS norms, products by vectors,
/// sums of rows, quantizations) as hip.row_program launches.
void fuseHipRowPrograms(ModuleOp module);

void scheduleGgmlWeightPrefetch(ModuleOp module);
/// One quantization of rows that several quantize, reshaped or not.
void populateHipShareQuantizedRowsPatterns(RewritePatternSet &patterns);
void populateHipKQuantSwiGluFusionPatterns(RewritePatternSet &patterns);
void populateHipKQuantMoeFusionPatterns(RewritePatternSet &patterns);
/// A row's rescaling by a power of two of its magnitude into its
/// quantization (hip.quantize_q8_1_row_scaled).
void populateHipRowScaledQuantizeFusionPatterns(RewritePatternSet &patterns);
/// Elementwise work that makes a packed projection's activation, done by its
/// quantization (hip.quantize_q8_1's prologue).
void populateHipQuantizePrologueFusionPatterns(RewritePatternSet &patterns);
void populateGgmlLayoutConversionPatterns(RewritePatternSet &patterns);
/// Attention heads made ready in one pass: a rotation and the RMS norm of
/// its heads before it as hip.head_norm_rope, rows a hip.set_rows alone
/// writes made ready by the write, a query's constant scale folded into the
/// attention's.
void populateHipHeadRowsFusionPatterns(RewritePatternSet &patterns);
/// Identity transposes (CONT's copies) of values a HIP operation made
/// dense: the values themselves.
void populateHipCopyFoldingPatterns(RewritePatternSet &patterns);
/// Column windows of wider rows (a part of a projection's rows) read where
/// they are by the quantization and the head preparation that take them.
void populateHipColumnReadPatterns(RewritePatternSet &patterns);
/// Concatenated rows written in place, each part by its producer into its
/// columns.
void populateHipColumnWritePatterns(RewritePatternSet &patterns);
void populateGgmlComputeConversionPatterns(RewritePatternSet &patterns);
void populateGgmlMatmulConversionPatterns(
    RewritePatternSet &patterns, const llvm::StringSet<> &packedEncodings);
void populateGgmlSparseAttentionConversionPatterns(RewritePatternSet &patterns);
/// A hyper-connection's post mix and the next mix's normalization in one
/// (hip.hyper_connection_post_mix_norm).
void populateHipHyperConnectionQ8Patterns(RewritePatternSet &patterns);
void populateGgmlHyperConnectionFusionPatterns(RewritePatternSet &patterns);
void populateGgmlHyperConnectionConversionPatterns(RewritePatternSet &patterns);
void populateGgmlRecurrentConversionPatterns(RewritePatternSet &patterns);
/// A recurrent state of one sequence read and written in its cache, before
/// the conversion (its copy back may come before the op that computes it).
void populateGgmlRecurrentFusionPatterns(RewritePatternSet &patterns);

/// A rank-1 i64 shape tensor of `dimensions`, static or not.
inline Value shapeTensor(PatternRewriter &rewriter, Location loc,
                         ArrayRef<OpFoldResult> dimensions) {
  SmallVector<Value> elements;
  elements.reserve(dimensions.size());
  for (OpFoldResult dimension : dimensions) {
    if (auto attribute = dyn_cast<Attribute>(dimension)) {
      const int64_t value = cast<IntegerAttr>(attribute).getInt();
      elements.push_back(
          arith::ConstantIntOp::create(rewriter, loc, value, 64));
      continue;
    }
    Value value = cast<Value>(dimension);
    if (value.getType().isIndex()) {
      value = arith::IndexCastOp::create(rewriter, loc, rewriter.getI64Type(),
                                         value);
    }
    elements.push_back(value);
  }
  auto type = RankedTensorType::get({static_cast<int64_t>(elements.size())},
                                    rewriter.getI64Type());
  return tensor::FromElementsOp::create(rewriter, loc, type, elements);
}

/// `input` reshaped to `resultType`, whose extents are `dimensions`.
inline Value reshapeTensor(PatternRewriter &rewriter, Location loc, Value input,
                           RankedTensorType resultType,
                           ArrayRef<OpFoldResult> dimensions) {
  return tensor::ReshapeOp::create(rewriter, loc, resultType, input,
                                   shapeTensor(rewriter, loc, dimensions))
      .getResult();
}

/// Materialize `input` with `targetElementType` using hip.cast, returning the
/// original value when no conversion is required.
Value castTensor(PatternRewriter &rewriter, Location loc, Value context,
                 Value input, Type targetElementType);

} // namespace hip
} // namespace mlir

#endif // HIP_CONVERSION_GGMLTOHIP_GGMLTOHIPUTILS_H
