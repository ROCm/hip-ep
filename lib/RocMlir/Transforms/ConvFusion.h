/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- ConvFusion.h - Conv rewrites around a channel concat and an add ----===//
//
// A convolution is linear in its input channels and has one filter row per
// output channel. Three rewrites follow, and they share this file:
//
//   sibling merge   conv(x, Wa), conv(x, Wb)     -> conv(x, [Wa ; Wb]), sliced
//                   (hip-rocmlir-merge-            along the output channels
//                   sibling-anchors)
//   add merge       conv(a, Wa) + conv(b, Wb)    -> conv(concat(a, b),
//                   (hip-merge-conv-add)            [Wa | Wb])
//   concat split    conv(concat(a, b), [Wa | Wb]) -> conv(a, Wa) + conv(b, Wb)
//                   (hip-split-conv-over-concat)
//
// The add merge and the concat split are inverses. None of the three is
// priced: each applies wherever its form matches and its structural guards
// hold, which are stated with the pass. The guards they share are here:
//
//   in place     a concat the add merge builds takes an input only when the
//                input's producer can write it into the concat (writtenInPlace)
//                or when the conv reads it through a step view; no whole
//                tensor is copied for a merge
//   limits       no tensor of the rewritten form reaches 2^31 bytes, the
//                range of the 32-bit offsets the kernels address with
//                (fitsKernelOffsets)
//   derived      a conv that one of the rewrites wrote carries the derived
//                mark and none of them takes it again
//
// The passes run in a fixed order (add merge, sibling merge, concat split),
// each once. With the mark no site goes back and forth whatever the order.
// The last pass of the set removes the marks.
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

/// On a hip.conv that the add merge or the concat split wrote.
inline constexpr llvm::StringLiteral kDerivedAttr = "hip.fusion_derived";

inline bool isDerived(Operation *op) { return op->hasAttr(kDerivedAttr); }

inline void markDerived(Operation *op) {
  op->setAttr(kDerivedAttr, UnitAttr::get(op->getContext()));
}

inline void stripDerivedMarks(func::FuncOp func) {
  func.walk([](ConvOp conv) { conv->removeAttr(kDerivedAttr); });
}

//===----------------------------------------------------------------------===//
// The structural guards
//===----------------------------------------------------------------------===//

inline int64_t tensorBytes(Type type) {
  auto tensor = cast<RankedTensorType>(type);
  return tensor.getNumElements() * ((tensor.getElementTypeBitWidth() + 7) / 8);
}

/// The kernels address a tensor with 32-bit byte offsets.
inline bool fitsKernelOffsets(int64_t bytes) {
  return bytes < (int64_t{1} << 31);
}

/// Whether the producer of \p input can write it into a channel concat, so
/// that the concat copies nothing: the channel range of a batch-1 concat is
/// one contiguous span, and hip-forward-concat-slots retargets the producer
/// of a tensor at its slot. A view (a slice, a reshape) has no producer of
/// its own and a function argument or a constant is not ours to place: those
/// would be copied. So would a tensor that already goes into another concat,
/// which owns its buffer. \p reader is the concat op that reads \p input, or
/// null for a concat that does not exist yet.
inline bool writtenInPlace(Value input, Operation *reader = nullptr) {
  Operation *producer = input.getDefiningOp();
  if (!producer || isa<ConstantOp>(producer) ||
      isa<ViewLikeOpInterface>(producer) ||
      isa<tensor::ExtractSliceOp, tensor::ExpandShapeOp,
          tensor::CollapseShapeOp, tensor::CastOp, tensor::InsertSliceOp>(
          producer))
    return false;
  if (cast<RankedTensorType>(input.getType()).getDimSize(0) != 1)
    return false;
  for (OpOperand &use : input.getUses()) {
    Operation *user = use.getOwner();
    if (user == reader)
      continue;
    auto insert = dyn_cast<tensor::InsertSliceOp>(user);
    if ((insert && insert.getSource() == input) || isa<ConcatOp>(user))
      return false;
  }
  return true;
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

/// The inverse: row-major filters [K, Ca, window] and [K, Cb, window] as one
/// [K, Ca + Cb, window].
inline SmallVector<char> concatFilterChannels(ArrayRef<char> a,
                                              ArrayRef<char> b, int64_t k) {
  const size_t rowA = a.size() / k, rowB = b.size() / k;
  SmallVector<char> out(a.size() + b.size());
  for (int64_t row : llvm::seq<int64_t>(k)) {
    std::memcpy(out.data() + row * (rowA + rowB), a.data() + row * rowA, rowA);
    std::memcpy(out.data() + row * (rowA + rowB) + rowA, b.data() + row * rowB,
                rowB);
  }
  return out;
}

} // namespace mlir::hip::convfusion

#endif // HIP_DIALECT_HIP_TRANSFORMS_CONVFUSION_H
