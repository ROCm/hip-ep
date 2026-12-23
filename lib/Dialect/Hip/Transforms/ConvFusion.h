/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- ConvFusion.h - Helpers of the conv rewrites around a channel concat ===//
//
// A convolution is linear in its input channels, so
//
//   conv(concat(a, b), [Wa | Wb]) -> conv(a, Wa) + conv(b, Wb)
//
// (hip-split-conv-over-concat). A conv that a rewrite wrote, a half of a
// split or a merged sibling group (hip-merge-sibling-matmuls), carries the
// derived mark, and no rewrite takes it again. The split runs after the
// sibling merge and removes the marks.
//
//===----------------------------------------------------------------------===//

#ifndef HIP_DIALECT_HIP_TRANSFORMS_CONVFUSION_H
#define HIP_DIALECT_HIP_TRANSFORMS_CONVFUSION_H

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/Dialect/Utils/StaticValueUtils.h>
#include <mlir/Interfaces/ViewLikeInterface.h>

#include <cstring>
#include <optional>

namespace mlir::hip::convfusion {

//===----------------------------------------------------------------------===//
// The derived mark
//===----------------------------------------------------------------------===//

/// On a hip.conv that the sibling merge or the concat split wrote.
inline constexpr llvm::StringLiteral kDerivedAttr = "hip.fusion_derived";

inline bool isDerived(Operation *op) { return op->hasAttr(kDerivedAttr); }

inline void markDerived(Operation *op) {
  op->setAttr(kDerivedAttr, UnitAttr::get(op->getContext()));
}

inline void stripDerivedMarks(func::FuncOp func) {
  func.walk([](ConvOp conv) { conv->removeAttr(kDerivedAttr); });
}

//===----------------------------------------------------------------------===//
// Channel concats and filters
//===----------------------------------------------------------------------===//

inline bool isStaticRank4(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  return tensor && tensor.getRank() == 4 && tensor.hasStaticShape();
}

/// The channel offset at which \p insert writes its whole source, a block
/// [N, C, H, W] of a rank-4 tensor that differs from it in the channel
/// count only.
inline std::optional<int64_t> channelBlockOffset(tensor::InsertSliceOp insert) {
  auto source = dyn_cast<RankedTensorType>(insert.getSource().getType());
  auto dest = dyn_cast<RankedTensorType>(insert.getDest().getType());
  if (!source || !dest || !isStaticRank4(source) || !isStaticRank4(dest))
    return std::nullopt;
  std::optional<int64_t> channel;
  for (int64_t dim : llvm::seq<int64_t>(4)) {
    auto offset = getConstantIntValue(insert.getMixedOffsets()[dim]);
    auto size = getConstantIntValue(insert.getMixedSizes()[dim]);
    auto stride = getConstantIntValue(insert.getMixedStrides()[dim]);
    if (!offset || !size || !stride || *stride != 1 ||
        *size != source.getDimSize(dim) || (dim != 1 && *offset != 0) ||
        (dim != 1 && *size != dest.getDimSize(dim)))
      return std::nullopt;
    if (dim == 1)
      channel = *offset;
  }
  return channel;
}

/// Filter channels [begin, begin + count) of a row-major [K, C, window]
/// filter.
inline SmallVector<char> sliceFilterChannels(ArrayRef<char> bytes, int64_t k,
                                             int64_t c, int64_t window,
                                             int64_t begin, int64_t count,
                                             size_t elementBytes) {
  const size_t rowBytes = static_cast<size_t>(c * window) * elementBytes;
  const size_t skip = static_cast<size_t>(begin * window) * elementBytes;
  const size_t take = static_cast<size_t>(count * window) * elementBytes;
  SmallVector<char> out(static_cast<size_t>(k) * take);
  for (int64_t row : llvm::seq<int64_t>(k))
    std::memcpy(out.data() + row * take, bytes.data() + row * rowBytes + skip,
                take);
  return out;
}

} // namespace mlir::hip::convfusion

#endif // HIP_DIALECT_HIP_TRANSFORMS_CONVFUSION_H
