/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Dialect/Hip/IR/HipQdqIo.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

#include <cmath>
#include <utility>

namespace mlir {
namespace hip {

bool isQdqIoStorageType(Type elementType) {
  auto intType = dyn_cast_or_null<IntegerType>(elementType);
  return intType && (intType.getWidth() == 8 || intType.getWidth() == 16);
}

std::optional<QdqIo> getQdqIo(Operation *op) {
  auto inputScale = op->getAttrOfType<FloatAttr>(kQdqInputScaleAttr);
  auto inputZeroPoint = op->getAttrOfType<IntegerAttr>(kQdqInputZeroPointAttr);
  auto outputScale = op->getAttrOfType<FloatAttr>(kQdqOutputScaleAttr);
  auto outputZeroPoint =
      op->getAttrOfType<IntegerAttr>(kQdqOutputZeroPointAttr);
  if (!inputScale || !inputZeroPoint || !outputScale || !outputZeroPoint)
    return std::nullopt;
  return QdqIo{static_cast<float>(inputScale.getValueAsDouble()),
               inputZeroPoint.getInt(),
               static_cast<float>(outputScale.getValueAsDouble()),
               outputZeroPoint.getInt()};
}

void setQdqIo(Operation *op, const QdqIo &io) {
  Builder builder(op->getContext());
  op->setAttr(kQdqInputScaleAttr, builder.getF32FloatAttr(io.inputScale));
  op->setAttr(kQdqInputZeroPointAttr,
              builder.getI64IntegerAttr(io.inputZeroPoint));
  op->setAttr(kQdqOutputScaleAttr, builder.getF32FloatAttr(io.outputScale));
  op->setAttr(kQdqOutputZeroPointAttr,
              builder.getI64IntegerAttr(io.outputZeroPoint));
}

std::optional<QdqSecondInput> getQdqSecondInput(Operation *op) {
  auto scale = op->getAttrOfType<FloatAttr>(kQdqInput2ScaleAttr);
  auto zeroPoint = op->getAttrOfType<IntegerAttr>(kQdqInput2ZeroPointAttr);
  if (!scale || !zeroPoint)
    return std::nullopt;
  return QdqSecondInput{static_cast<float>(scale.getValueAsDouble()),
                        zeroPoint.getInt()};
}

void setQdqSecondInput(Operation *op, const QdqSecondInput &input) {
  Builder builder(op->getContext());
  op->setAttr(kQdqInput2ScaleAttr, builder.getF32FloatAttr(input.scale));
  op->setAttr(kQdqInput2ZeroPointAttr,
              builder.getI64IntegerAttr(input.zeroPoint));
}

/// The inclusive range of the codes of `storage`.
static std::pair<int64_t, int64_t> codeRange(IntegerType storage) {
  int64_t width = storage.getWidth();
  if (storage.isUnsigned())
    return {0, (int64_t(1) << width) - 1};
  return {-(int64_t(1) << (width - 1)), (int64_t(1) << (width - 1)) - 1};
}

LogicalResult verifyQdqSecondInput(Operation *op, Value input, Value input2) {
  bool hasScale = op->hasAttr(kQdqInput2ScaleAttr);
  bool hasZeroPoint = op->hasAttr(kQdqInput2ZeroPointAttr);
  bool quantized = getQdqIo(op).has_value();
  if (hasScale != quantized || hasZeroPoint != quantized)
    return op->emitOpError("takes qdq_input2_scale and qdq_input2_zp exactly "
                           "when it takes the four qdq_* attributes");
  if (!quantized)
    return success();
  auto inputType = dyn_cast<ShapedType>(input.getType());
  auto input2Type = dyn_cast<ShapedType>(input2.getType());
  if (!inputType || !input2Type ||
      inputType.getElementType() != input2Type.getElementType())
    return op->emitOpError(
        "with qdq_* attributes reads both quantized inputs in one type");
  QdqSecondInput second = *getQdqSecondInput(op);
  if (!std::isfinite(second.scale) || second.scale <= 0.0f)
    return op->emitOpError("qdq scales must be finite and positive");
  auto storage = dyn_cast<IntegerType>(inputType.getElementType());
  if (!storage)
    return success(); // verifyQdqIo reports the type.
  auto [lo, hi] = codeRange(storage);
  if (second.zeroPoint < lo || second.zeroPoint > hi)
    return op->emitOpError("qdq zero point ")
           << second.zeroPoint << " is outside the range of " << storage;
  return success();
}

LogicalResult verifyQdqIo(Operation *op, Value input, Value output) {
  int present = 0;
  for (const char *name : {kQdqInputScaleAttr, kQdqInputZeroPointAttr,
                           kQdqOutputScaleAttr, kQdqOutputZeroPointAttr})
    present += op->hasAttr(name) ? 1 : 0;
  if (present == 0)
    return success();
  if (present != 4)
    return op->emitOpError(
        "takes the four qdq_* attributes together or none of them");

  auto inputType = dyn_cast<ShapedType>(input.getType());
  auto outputType = dyn_cast<ShapedType>(output.getType());
  if (!inputType || !outputType ||
      !isQdqIoStorageType(inputType.getElementType()) ||
      inputType.getElementType() != outputType.getElementType())
    return op->emitOpError("with qdq_* attributes reads and writes one 8- or "
                           "16-bit integer type");

  QdqIo io = *getQdqIo(op);
  for (float scale : {io.inputScale, io.outputScale})
    if (!std::isfinite(scale) || scale <= 0.0f)
      return op->emitOpError("qdq scales must be finite and positive");
  auto storage = cast<IntegerType>(inputType.getElementType());
  auto [lo, hi] = codeRange(storage);
  for (int64_t zeroPoint : {io.inputZeroPoint, io.outputZeroPoint})
    if (zeroPoint < lo || zeroPoint > hi)
      return op->emitOpError("qdq zero point ")
             << zeroPoint << " is outside the range of " << storage;
  return success();
}

} // namespace hip
} // namespace mlir
