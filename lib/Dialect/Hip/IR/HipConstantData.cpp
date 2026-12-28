/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Dialect/Hip/IR/HipConstantData.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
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

std::optional<ScalarFactor> mlir::hip::getScalarFactor(Value value) {
  if (auto reciprocal = value.getDefiningOp<ReciprocalOp>()) {
    std::optional<ScalarFactor> factor = getScalarFactor(reciprocal.getX());
    if (factor)
      factor->divide = !factor->divide;
    return factor;
  }
  auto constant = value.getDefiningOp<ConstantOp>();
  if (!constant || !constant.getValueAttr())
    return std::nullopt;
  auto values = dyn_cast<DenseElementsAttr>(constant.getValueAttr());
  if (!values || values.getNumElements() != 1 ||
      !isa<FloatType>(values.getElementType()))
    return std::nullopt;
  return ScalarFactor{*values.value_begin<APFloat>(), false};
}

std::optional<llvm::APFloat> mlir::hip::getScalarFactorValue(Value value,
                                                             bool *outOfRange) {
  if (outOfRange)
    *outOfRange = false;
  // The reciprocals from the factor down to the constant.
  unsigned reciprocals = 0;
  while (auto reciprocal = value.getDefiningOp<ReciprocalOp>()) {
    ++reciprocals;
    value = reciprocal.getX();
  }
  std::optional<ScalarFactor> constant = getScalarFactor(value);
  if (!constant)
    return std::nullopt;
  llvm::APFloat result = constant->value;
  for (unsigned i = 0; i < reciprocals; ++i) {
    if (result.isZero())
      return std::nullopt;
    llvm::APFloat one(result.getSemantics(), 1);
    llvm::APFloat::opStatus status =
        one.divide(result, llvm::APFloat::rmNearestTiesToEven);
    if (outOfRange &&
        (status & (llvm::APFloat::opOverflow | llvm::APFloat::opUnderflow)))
      *outOfRange = true;
    result = one;
  }
  return result;
}

bool mlir::hip::scalarScaleShrinks(Value scalar, bool divides) {
  std::optional<llvm::APFloat> value = getScalarFactorValue(scalar);
  if (!value || value->isNaN())
    return false;
  llvm::APFloat magnitude = *value;
  magnitude.clearSign();
  llvm::APFloat one(magnitude.getSemantics(), 1);
  llvm::APFloat::cmpResult order = magnitude.compare(one);
  if (order == llvm::APFloat::cmpEqual)
    return true;
  return divides ? order == llvm::APFloat::cmpGreaterThan
                 : order == llvm::APFloat::cmpLessThan;
}

bool mlir::hip::scaleChainStaysInRange(llvm::ArrayRef<double> factors) {
  llvm::SmallVector<double> partial;
  double product = 1.0;
  for (double factor : factors)
    partial.push_back(std::fabs(product *= factor));
  const double whole = std::fabs(product);
  if (!std::isfinite(whole) || whole == 0.0)
    return false;
  const double low = std::min(1.0, whole);
  const double high = std::max(1.0, whole);
  return llvm::all_of(partial, [&](double magnitude) {
    return magnitude >= low && magnitude <= high;
  });
}

namespace {

// `raw` holds a static rank-4 tensor of `srcType`; returns it with its axes
// permuted (result axis i = source axis perm[i]) as a `dstType` attribute.
FailureOr<DenseElementsAttr> permuteRank4(ArrayRef<char> raw,
                                          RankedTensorType srcType,
                                          RankedTensorType dstType,
                                          const int64_t (&perm)[4]) {
  const unsigned bitWidth = srcType.getElementType().getIntOrFloatBitWidth();
  if (bitWidth == 0 || bitWidth % 8 != 0)
    return failure();
  const int64_t elemBytes = bitWidth / 8;
  if (static_cast<int64_t>(raw.size()) != srcType.getNumElements() * elemBytes)
    return failure();
  ArrayRef<int64_t> src = srcType.getShape();
  int64_t srcStride[4];
  srcStride[3] = 1;
  for (int i = 2; i >= 0; --i)
    srcStride[i] = srcStride[i + 1] * src[i + 1];
  int64_t d[4];
  for (int i = 0; i < 4; ++i)
    d[i] = src[perm[i]];
  SmallVector<char> out(raw.size());
  int64_t dst = 0;
  for (int64_t a = 0; a < d[0]; ++a)
    for (int64_t b = 0; b < d[1]; ++b)
      for (int64_t c = 0; c < d[2]; ++c)
        for (int64_t e = 0; e < d[3]; ++e, ++dst) {
          const int64_t s = a * srcStride[perm[0]] + b * srcStride[perm[1]] +
                            c * srcStride[perm[2]] + e * srcStride[perm[3]];
          std::memcpy(out.data() + dst * elemBytes, raw.data() + s * elemBytes,
                      static_cast<size_t>(elemBytes));
        }
  DenseElementsAttr permuted = DenseElementsAttr::getFromRawBuffer(
      dstType, ArrayRef<char>(out.data(), out.size()));
  if (!permuted)
    return failure();
  return permuted;
}

constexpr int64_t kOihwToOhwi[4] = {0, 2, 3, 1};

} // namespace

FailureOr<DenseElementsAttr>
mlir::hip::transposeOihwToOhwi(ConstantOp constant, RankedTensorType oihw,
                               bool memorySources) {
  if (!oihw.hasStaticShape() || oihw.getRank() != 4)
    return failure();
  const unsigned bitWidth = oihw.getElementType().getIntOrFloatBitWidth();
  if (bitWidth == 0 || bitWidth % 8 != 0)
    return failure();
  const int64_t bytes = oihw.getNumElements() * (bitWidth / 8);
  RankedTensorType ohwi = oihw.clone({oihw.getDimSize(0), oihw.getDimSize(2),
                                      oihw.getDimSize(3), oihw.getDimSize(1)});
  if (constant.getSourceKind() == ConstantOp::SourceKind::Memory) {
    IntegerAttr address = constant.getMemoryAddressAttr();
    IntegerAttr size = constant.getSizeAttr();
    if (!memorySources || !address || address.getInt() == 0 || !size ||
        size.getInt() != bytes)
      return failure();
    ArrayRef<char> raw(reinterpret_cast<const char *>(
                           static_cast<uintptr_t>(address.getInt())),
                       static_cast<size_t>(bytes));
    return permuteRank4(raw, oihw, ohwi, kOihwToOhwi);
  }
  FailureOr<DenseElementsAttr> data = readConstantData(constant, oihw);
  if (failed(data))
    return failure();
  if (data->isSplat())
    return DenseElementsAttr::get(ohwi, data->getSplatValue<Attribute>());
  return permuteRank4(data->getRawData(), oihw, ohwi, kOihwToOhwi);
}
