/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Dialect/Hip/IR/HipConstantData.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"

#include <cstdint>
#include <memory>

using namespace mlir;
using namespace mlir::hip;

/// External i1 sources follow the runtime's one-byte-per-element contract,
/// while DenseElementsAttr bit-packs i1 storage, so bool bytes are normalized
/// to one-bit values. All byte-aligned element types use the raw buffer.
static FailureOr<DenseElementsAttr> denseFromBytes(RankedTensorType type,
                                                   ArrayRef<char> raw) {
  if (type.getElementType().isInteger(1)) {
    SmallVector<llvm::APInt> values;
    values.reserve(raw.size());
    for (char byte : raw)
      values.emplace_back(/*numBits=*/1, static_cast<unsigned char>(byte) != 0);
    return DenseElementsAttr::get(type, values);
  }
  if (!DenseElementsAttr::isValidRawBuffer(type, raw))
    return failure();
  DenseElementsAttr value = DenseElementsAttr::getFromRawBuffer(type, raw);
  if (!value)
    return failure();
  return value;
}

FailureOr<DenseElementsAttr>
mlir::hip::readConstantData(ConstantOp constant, RankedTensorType type,
                            bool allowMemorySource) {
  const ConstantOp::SourceKind kind = constant.getSourceKind();
  switch (kind) {
  case ConstantOp::SourceKind::Inline: {
    // The verifier ties an inline value to the carrier's result type, but a
    // failed match has to be cheaper than an assertion if it ever does not.
    auto value = dyn_cast<DenseElementsAttr>(constant.getValueAttr());
    if (!value || value.getType() != type)
      return failure();
    return value;
  }
  case ConstantOp::SourceKind::Memory:
    if (!allowMemorySource)
      return failure();
    break;
  case ConstantOp::SourceKind::File:
    break;
  }

  const int64_t size = constant.getSizeAttr().getInt();
  const int64_t elementBytes = (type.getElementTypeBitWidth() + 7) / 8;
  if (!type.hasStaticShape() || size != type.getNumElements() * elementBytes)
    return failure();

  if (kind == ConstantOp::SourceKind::Memory) {
    const int64_t address = constant.getMemoryAddressAttr().getInt();
    if (address == 0 && size > 0)
      return failure();
    ArrayRef<char> raw(
        reinterpret_cast<const char *>(static_cast<uintptr_t>(address)),
        static_cast<size_t>(size));
    return denseFromBytes(type, raw);
  }

  StringRef path = constant.getLocationAttr().getValue();
  const int64_t offset = constant.getOffsetAttr().getInt();
  // The range is validated against the file before mapping: a slice running
  // past the end can otherwise be mapped and fault on access rather than
  // failing here.
  uint64_t fileSize = 0;
  if (offset < 0 || llvm::sys::fs::file_size(path, fileSize) ||
      static_cast<uint64_t>(offset) + static_cast<uint64_t>(size) > fileSize)
    return failure();
  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> buffer =
      llvm::MemoryBuffer::getFileSlice(path, static_cast<uint64_t>(size),
                                       offset);
  if (!buffer || (*buffer)->getBufferSize() != static_cast<uint64_t>(size))
    return failure();
  ArrayRef<char> raw((*buffer)->getBufferStart(), static_cast<size_t>(size));
  return denseFromBytes(type, raw);
}
