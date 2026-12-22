/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Readers for the parameters of hip.quantize_linear / hip.dequantize_linear and
// the init builder, shared by hip-fusion-transform's native helpers and
// hip-fold-qdq-to-quant-types.
#pragma once

#include "hip/Dialect/Hip/IR/HipConstantData.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

#include <cmath>
#include <cstdint>
#include <optional>

namespace hip {
namespace fusion_transform {

//===----------------------------------------------------------------------===//
// IR readers
//===----------------------------------------------------------------------===//

/// value is const op and return value as DenseElementsAttr, if not return {}
inline mlir::DenseElementsAttr tryHipConstantPayload(mlir::Value value) {
  if (!value)
    return {};
  auto constOp =
      mlir::dyn_cast_or_null<mlir::hip::ConstantOp>(value.getDefiningOp());
  if (!constOp)
    return {};
  return mlir::dyn_cast_or_null<mlir::DenseElementsAttr>(
      constOp->getAttr("value"));
}

/// value is a splat float constant and return it as float, if not return
/// nullopt
inline std::optional<float> tryHipSplatScale(mlir::Value value) {
  mlir::DenseElementsAttr payload = tryHipConstantPayload(value);
  // A non-splat scale is per-axis and has no single scalar equivalent.
  if (!payload || !payload.isSplat())
    return std::nullopt;
  // getSplatValue<FloatAttr> asserts on a non-float payload, so the element
  // type is what guards the read rather than a dyn_cast on its result.
  if (!mlir::isa<mlir::FloatType>(payload.getElementType()))
    return std::nullopt;
  return static_cast<float>(
      payload.getSplatValue<mlir::FloatAttr>().getValueAsDouble());
}

inline mlir::Value getQdqZeroPoint(mlir::Operation *op) {
  // Read through the ODS accessor, not an operand index: the zero point is
  // optional, and an absent one shifts the DPS init operand into its slot.
  if (auto quantOp = mlir::dyn_cast_or_null<mlir::hip::QuantizeLinearOp>(op))
    return quantOp.getZeroPoint();
  if (auto dequantOp =
          mlir::dyn_cast_or_null<mlir::hip::DequantizeLinearOp>(op))
    return dequantOp.getZeroPoint();
  return {};
}

inline mlir::IntegerType getQdqQuantizedElementType(mlir::Operation *op) {
  mlir::Type type;
  if (auto quantOp = mlir::dyn_cast_or_null<mlir::hip::QuantizeLinearOp>(op))
    type = quantOp.getOutput().getType();
  else if (auto dequantOp =
               mlir::dyn_cast_or_null<mlir::hip::DequantizeLinearOp>(op))
    type = dequantOp.getInput().getType();
  auto shaped = mlir::dyn_cast_or_null<mlir::ShapedType>(type);
  if (!shaped)
    return {};
  return mlir::dyn_cast<mlir::IntegerType>(shaped.getElementType());
}

/// op is a Q/DQ whose zero point is a splat constant and return it as int64,
/// an absent operand returns absentValue, anything else nullopt
inline std::optional<int64_t> tryHipQdqZeropoint(mlir::Operation *op,
                                                 int64_t absentValue) {
  if (!op)
    return std::nullopt;
  mlir::Value zeroPoint = getQdqZeroPoint(op);
  // ONNX makes the operand optional and defines its absence as zero.
  if (!zeroPoint)
    return absentValue;
  mlir::DenseElementsAttr payload = tryHipConstantPayload(zeroPoint);
  if (!payload || !payload.isSplat())
    return std::nullopt;
  if (!mlir::isa<mlir::IntegerType>(payload.getElementType()))
    return std::nullopt;
  // The payload's own element type carries no signedness for the signless
  // integers the importer produces, so the stored type of the quantized side
  // is what decides how the raw bits are read.
  auto intType = getQdqQuantizedElementType(op);
  if (!intType)
    return std::nullopt;
  llvm::APInt raw = payload.getSplatValue<llvm::APInt>();
  return intType.isUnsigned() ? static_cast<int64_t>(raw.getZExtValue())
                              : raw.getSExtValue();
}

/// Granularities getHipQdqQuantType may return.
enum class HipQdqGranularity {
  /// One scale and zero point (`!quant.uniform<i8:f32, s:z>`); no packed 4-bit.
  PerTensor,
  /// Also per-axis (`UniformQuantizedPerAxisType`), blocked
  /// (`UniformQuantizedSubChannelType`) and packed 4-bit storage.
  Any,
};

/// What getHipQdqQuantType may return and read.
struct HipQdqTypeOptions {
  HipQdqGranularity granularity = HipQdqGranularity::PerTensor;
  /// Also read parameters from memory-address hip.constants; only for a
  /// caller that knows the addresses are live (readConstantData).
  bool resolveMemorySources = false;
};

namespace detail {

/// Logical storage of the quantized side of a Q/DQ.
struct HipQdqStorage {
  bool isSigned;
  unsigned width;
  int64_t min, max;
};

/// The payload of the hip.constant behind `value` as `type`: inline, read from
/// its file, or, with `resolveMemorySources`, from its memory address
/// (readConstantData).
inline mlir::DenseElementsAttr readHipQdqConstant(mlir::Value value,
                                                  mlir::RankedTensorType type,
                                                  bool resolveMemorySources) {
  auto constant = value.getDefiningOp<mlir::hip::ConstantOp>();
  if (!constant || !type)
    return {};
  mlir::FailureOr<mlir::DenseElementsAttr> data =
      mlir::hip::readConstantData(constant, type, resolveMemorySources);
  return mlir::succeeded(data) ? *data : mlir::DenseElementsAttr();
}

/// The raw integers of the zero point `zeroPoint`, `numElements` of them in
/// row-major order; `packed` reads ONNX 4-bit packing (two per byte, low
/// nibble first) and returns each nibble zero-extended. A packed operand of
/// one element is one byte whichever way it was imported; a larger one must
/// be backed by exactly ceil(n/2) bytes (a file or memory source), so an
/// inline (full-width) payload is not read as packed.
inline std::optional<llvm::SmallVector<llvm::APInt>>
readHipQdqZeroPointBits(mlir::Value zeroPoint, int64_t numElements, bool packed,
                        bool resolveMemorySources) {
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(zeroPoint.getType());
  if (!type || !type.hasStaticShape() ||
      !mlir::isa<mlir::IntegerType>(type.getElementType()))
    return std::nullopt;
  llvm::SmallVector<llvm::APInt> bits;
  if (!packed || numElements == 1) {
    mlir::DenseElementsAttr data =
        readHipQdqConstant(zeroPoint, type, resolveMemorySources);
    if (!data)
      return std::nullopt;
    if (data.isSplat()) {
      bits.assign(numElements, data.getSplatValue<llvm::APInt>());
    } else {
      llvm::append_range(bits, data.getValues<llvm::APInt>());
    }
    if (packed)
      for (llvm::APInt &value : bits)
        value = value.trunc(4).zext(8);
    return bits;
  }
  auto bytesType = mlir::RankedTensorType::get({(numElements + 1) / 2},
                                               type.getElementType());
  auto constant = zeroPoint.getDefiningOp<mlir::hip::ConstantOp>();
  if (!constant ||
      constant.getSourceKind() == mlir::hip::ConstantOp::SourceKind::Inline)
    return std::nullopt;
  mlir::DenseElementsAttr bytes =
      readHipQdqConstant(zeroPoint, bytesType, resolveMemorySources);
  if (!bytes)
    return std::nullopt;
  auto byteValues = llvm::to_vector(bytes.getValues<llvm::APInt>());
  for (int64_t index : llvm::seq<int64_t>(numElements)) {
    llvm::APInt byte = byteValues[index / 2];
    bits.push_back(index % 2 ? byte.lshr(4).trunc(4).zext(8)
                             : byte.trunc(4).zext(8));
  }
  return bits;
}

/// Zero points of `op`, `count` of them (one per scale): an absent operand is
/// all zeros, otherwise the operand must hold `count` values, except that a
/// per-tensor read (`count` 1) takes any splat. nullopt if unreadable or out
/// of the storage range.
inline std::optional<llvm::SmallVector<int64_t>>
readHipQdqZeroPoints(mlir::Operation *op, int64_t count, bool packed,
                     const HipQdqStorage &storage, bool resolveMemorySources) {
  llvm::SmallVector<int64_t> result;
  mlir::Value zeroPoint = getQdqZeroPoint(op);
  if (!zeroPoint) {
    result.assign(count, 0);
    return result;
  }
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(zeroPoint.getType());
  if (!type || !type.hasStaticShape())
    return std::nullopt;
  int64_t numElements = type.getNumElements();
  // ONNX gives the zero point the scale's shape; only the per-tensor read
  // looks through a splat of another shape.
  std::optional<llvm::SmallVector<llvm::APInt>> bits;
  if (numElements == count) {
    bits = readHipQdqZeroPointBits(zeroPoint, numElements, packed,
                                   resolveMemorySources);
  } else if (count == 1 && !packed) {
    mlir::DenseElementsAttr data =
        readHipQdqConstant(zeroPoint, type, resolveMemorySources);
    if (data && data.isSplat())
      bits = llvm::SmallVector<llvm::APInt>{data.getSplatValue<llvm::APInt>()};
  }
  if (!bits)
    return std::nullopt;
  // The (signless) payload carries no signedness; the storage decides how the
  // bits are read. A packed nibble arrives in a byte; anything else must
  // already have the storage width.
  for (const llvm::APInt &raw : *bits) {
    if (raw.getBitWidth() != (packed ? 8u : storage.width))
      return std::nullopt;
    llvm::APInt value = packed ? raw.trunc(storage.width) : raw;
    int64_t zeroPointValue = storage.isSigned
                                 ? value.getSExtValue()
                                 : static_cast<int64_t>(value.getZExtValue());
    if (zeroPointValue < storage.min || zeroPointValue > storage.max)
      return std::nullopt;
    result.push_back(zeroPointValue);
  }
  return result;
}

} // namespace detail

/// quant type of a Q/DQ with constant scale and zero point (inline,
/// file-backed, or memory-backed with `resolveMemorySources`), in its ONNX
/// granularity: per-tensor (one scale and zero point), per-axis (1-D scale
/// along `axis`) or blocked (`block_size` > 0, scale of the input's rank, last
/// block possibly partial). packed_int4 storage becomes 4-bit storage. Null if
/// not representable or not within `options.granularity`.
inline mlir::quant::QuantizedType
getHipQdqQuantType(mlir::Operation *op, const HipQdqTypeOptions &options) {
  using namespace mlir;
  bool resolveMemorySources = options.resolveMemorySources;
  Value scale, floatSide;
  int64_t axis = 0, blockSize = 0;
  if (auto q = dyn_cast_or_null<mlir::hip::QuantizeLinearOp>(op)) {
    scale = q.getScale();
    floatSide = q.getInput();
    axis = q.getAxis();
    blockSize = q.getBlockSize();
  } else if (auto dq = dyn_cast_or_null<mlir::hip::DequantizeLinearOp>(op)) {
    scale = dq.getScale();
    floatSide = dq.getResult(0);
    axis = dq.getAxis();
    blockSize = dq.getBlockSize();
  } else {
    return {};
  }
  bool any = options.granularity == HipQdqGranularity::Any;
  // packed_int4: two 4-bit values per byte of an 8-bit tensor. Only a DQ of a
  // packed constant folds: a packed Q result would be a packed transient,
  // which nothing downstream allocates or reads as such.
  bool packed = op->hasAttr("packed_int4");
  if (packed && (!any || isa<mlir::hip::QuantizeLinearOp>(op)))
    return {};

  auto intType = getQdqQuantizedElementType(op);
  auto floatType = dyn_cast<RankedTensorType>(floatSide.getType());
  auto expressed =
      floatType ? dyn_cast<FloatType>(floatType.getElementType()) : nullptr;
  auto scaleType = dyn_cast<RankedTensorType>(scale.getType());
  if (!intType || intType.isSigned() || intType.getWidth() > 32 || !expressed ||
      !scaleType || !scaleType.hasStaticShape() ||
      !isa<FloatType>(scaleType.getElementType()) ||
      scaleType.getNumElements() == 0 || (packed && intType.getWidth() != 8))
    return {};
  int64_t numScales = scaleType.getNumElements();
  // Per-tensor needs a single scale value; don't read a per-axis array.
  if (!any && numScales != 1) {
    DenseElementsAttr payload = tryHipConstantPayload(scale);
    if (!payload || !payload.isSplat())
      return {};
  }
  DenseElementsAttr scales =
      detail::readHipQdqConstant(scale, scaleType, resolveMemorySources);
  if (!scales)
    return {};
  // The quant types require each scale within the expressed type's range,
  // which may be narrower than the scale constant's (an f32 scale on an f16
  // tensor).
  double minScale =
      APFloat::getSmallest(expressed.getFloatSemantics()).convertToDouble();
  double maxScale =
      APFloat::getLargest(expressed.getFloatSemantics()).convertToDouble();
  SmallVector<double> scaleValues;
  for (const APFloat &value : scales.getValues<APFloat>()) {
    double scaleValue = value.convertToDouble();
    if (!std::isfinite(scaleValue) || scaleValue < minScale ||
        scaleValue > maxScale)
      return {};
    scaleValues.push_back(scaleValue);
    // A splat reads as one value per element; one is enough.
    if (scales.isSplat())
      break;
  }

  detail::HipQdqStorage storage;
  storage.isSigned = !intType.isUnsigned();
  storage.width = packed ? 4 : intType.getWidth();
  storage.min = quant::QuantizedType::getDefaultMinimumForInteger(
      storage.isSigned, storage.width);
  storage.max = quant::QuantizedType::getDefaultMaximumForInteger(
      storage.isSigned, storage.width);
  MLIRContext *ctx = op->getContext();
  unsigned flags = storage.isSigned ? quant::QuantizationFlags::Signed : 0;
  auto storageType = IntegerType::get(ctx, storage.width);

  // One scale (any shape) with one zero point is per-tensor whatever axis and
  // block_size say.
  if (scaleValues.size() == 1)
    if (auto zeroPoints = detail::readHipQdqZeroPoints(op, 1, packed, storage,
                                                       resolveMemorySources))
      return quant::UniformQuantizedType::get(
          flags, storageType, expressed, scaleValues[0], zeroPoints->front(),
          storage.min, storage.max);
  if (!any)
    return {};

  int64_t rank = floatType.getRank();
  if (axis < 0)
    axis += rank;
  if (axis < 0 || axis >= rank)
    return {};
  std::optional<SmallVector<int64_t>> zeroPoints = detail::readHipQdqZeroPoints(
      op, numScales, packed, storage, resolveMemorySources);
  if (!zeroPoints)
    return {};
  if (scales.isSplat())
    scaleValues.assign(numScales, scaleValues[0]);

  if (blockSize == 0) {
    // Per-axis: a 1-D scale with one entry per index of `axis`. A dynamic
    // axis takes the scale count (checked at run time by the kernel).
    int64_t size = floatType.getDimSize(axis);
    if (scaleType.getRank() != 1 ||
        (!ShapedType::isDynamic(size) && size != numScales))
      return {};
    return quant::UniformQuantizedPerAxisType::get(
        flags, storageType, expressed, scaleValues, *zeroPoints,
        static_cast<int32_t>(axis), storage.min, storage.max);
  }

  // Blocked: the scale has the input's rank, ceil(dim / block_size) blocks
  // along `axis` (ONNX: the last block may be partial) and one scale per
  // element on the other dims. Dynamic dims are taken from the scale shape.
  if (blockSize < 0 || scaleType.getRank() != rank)
    return {};
  SmallVector<int32_t> dims;
  SmallVector<int64_t> blockSizes;
  for (int64_t dim : llvm::seq<int64_t>(rank)) {
    int64_t size = floatType.getDimSize(dim);
    int64_t block = dim == axis ? blockSize : 1;
    if (size == 0 ||
        (!ShapedType::isDynamic(size) &&
         scaleType.getDimSize(dim) != llvm::divideCeil(size, block)))
      return {};
    dims.push_back(static_cast<int32_t>(dim));
    blockSizes.push_back(block);
  }
  // The type's scales are in the expressed type and its zero points in the
  // storage type.
  SmallVector<APFloat> scaleAttrValues;
  for (double value : scaleValues) {
    APFloat converted(value);
    bool losesInfo = false;
    converted.convert(expressed.getFloatSemantics(),
                      APFloat::rmNearestTiesToEven, &losesInfo);
    scaleAttrValues.push_back(converted);
  }
  SmallVector<APInt> zeroPointAttrValues;
  for (int64_t zeroPoint : *zeroPoints)
    zeroPointAttrValues.push_back(APInt(storage.width,
                                        static_cast<uint64_t>(zeroPoint),
                                        /*isSigned=*/storage.isSigned));
  auto scaleAttr = DenseElementsAttr::get(
      RankedTensorType::get(scaleType.getShape(), expressed), scaleAttrValues);
  auto zeroPointAttr = DenseElementsAttr::get(
      RankedTensorType::get(scaleType.getShape(), storageType),
      zeroPointAttrValues);
  return quant::UniformQuantizedSubChannelType::get(
      flags, storageType, expressed, scaleAttr, zeroPointAttr, dims, blockSizes,
      storage.min, storage.max);
}

//===----------------------------------------------------------------------===//
// Rewrite helpers
//===----------------------------------------------------------------------===//

/// a tensor.empty of initType, sizing each dynamic dim from shapeSource
inline mlir::Value buildInitValue(mlir::PatternRewriter &rewriter,
                                  mlir::RankedTensorType initType,
                                  mlir::Value shapeSource) {
  mlir::Location loc = shapeSource.getLoc();

  llvm::SmallVector<mlir::Value> dynSizes;
  for (int64_t dim : llvm::seq<int64_t>(initType.getRank()))
    if (initType.isDynamicDim(dim))
      dynSizes.push_back(
          mlir::tensor::DimOp::create(rewriter, loc, shapeSource, dim));

  return mlir::tensor::EmptyOp::create(rewriter, loc, initType.getShape(),
                                       initType.getElementType(), dynSizes)
      .getResult();
}

} // namespace fusion_transform
} // namespace hip
