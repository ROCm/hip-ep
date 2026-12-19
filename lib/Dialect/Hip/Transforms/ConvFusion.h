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
//                   (hip-merge-sibling-matmuls)     along the output channels
//   add merge       conv(a, Wa) + conv(b, Wb)    -> conv(concat(a, b), [Wa |
//   Wb])
//                   (hip-merge-conv-add)
//   concat split    conv(concat(a, b), [Wa | Wb]) -> conv(a, Wa) + conv(b, Wb)
//                   (hip-split-conv-over-concat)
//
// The add merge and the concat split are inverses. One cost rule decides the
// form of a site (ConvFusionParams, per arch). The work of the convs is the
// same in both forms, so the rule compares what differs:
//
//   one conv over the concat:  the copies of the concat inputs that no
//                              producer writes in place (concatInputCopyBytes),
//                              and the channels-first reads: the inputs of a
//                              concat are stored channels-first, so the other
//                              kernels that read them lose a channels-last
//                              read
//   two convs and an add:      one more kernel
//
// The sibling merge has the same terms: a member saves a kernel; a slice that
// a concat reads, or several kernels, is copied and keeps the merged result
// channels-first for the kernels that read the other slices.
//
// A rewrite needs a gain above the margin, so the two directions never both
// qualify. The passes run in a fixed order (add merge, sibling merge, concat
// split), each once, and a conv that the add merge or the concat split wrote
// carries the derived mark: neither takes a marked conv, so no site goes
// back and forth whatever the order. The last pass of the set removes the
// marks.
//
//===----------------------------------------------------------------------===//

#ifndef HIP_DIALECT_HIP_TRANSFORMS_CONVFUSION_H
#define HIP_DIALECT_HIP_TRANSFORMS_CONVFUSION_H

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/ConvLayoutParams.h"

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
// The cost rule
//===----------------------------------------------------------------------===//

inline double mebibytes(int64_t bytes) {
  return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

inline int64_t tensorBytes(Type type) {
  auto tensor = cast<RankedTensorType>(type);
  return tensor.getNumElements() * ((tensor.getElementTypeBitWidth() + 7) / 8);
}

/// One copy kernel over \p bytes; \p sampled: of a source read at a step.
inline double copyUs(const ConvFusionParams &params, int64_t bytes,
                     bool sampled = false) {
  return sampled ? params.sampledCopyUs +
                       params.sampledCopyUsPerMiB * mebibytes(bytes)
                 : params.copyUs + params.copyUsPerMiB * mebibytes(bytes);
}

/// A concat input that is copied.
struct InputCopy {
  int64_t bytes;
  bool sampled;
};

/// The cost of each form of a site beyond the work of its convs.
struct SiteCost {
  double oneConvUs = 0;
  double twoConvUs = 0;
  /// The gain of going to one conv; its negative is the gain of the split.
  double mergeGainUs() const { return twoConvUs - oneConvUs; }
};

/// \p copies: the concat inputs that are copied (one kernel each).
/// \p channelsFirstReads: the kernels other than the conv itself that read
/// an input of the concat.
inline SiteCost siteCost(const ConvFusionParams &params,
                         ArrayRef<InputCopy> copies,
                         unsigned channelsFirstReads) {
  SiteCost cost;
  for (const InputCopy &copy : copies)
    cost.oneConvUs += copyUs(params, copy.bytes, copy.sampled);
  cost.oneConvUs += params.channelsFirstReadUs * channelsFirstReads;
  cost.twoConvUs = params.kernelUs;
  return cost;
}

/// The parameter set's fusion terms; with ":force" after the key, for
/// measurements, the terms with `force` set.
inline std::optional<ConvFusionParams> fusionParams(StringRef key) {
  auto [name, mode] = key.split(':');
  std::optional<ConvFusionParams> params = findConvLayoutParams(name).fusion;
  if (params && mode == "force")
    params->force = true;
  return params;
}

/// The readers of \p value other than \p except that are not a concat
/// (insert_slice, hip.concat) or a slice: the kernels that read it.
inline unsigned kernelReaders(Value value, Operation *except = nullptr) {
  unsigned readers = 0;
  for (Operation *user : value.getUsers())
    if (user != except &&
        !isa<tensor::InsertSliceOp, tensor::ExtractSliceOp, ConcatOp>(user))
      ++readers;
  return readers;
}

/// The bytes a channel concat copies for \p input, 0 when its producer
/// writes it in place: the channel range of a batch-1 concat is one
/// contiguous span, and hip-forward-concat-slots retargets the producer of a
/// tensor at its slot. A view (a slice, a reshape) has no producer of its
/// own and a function argument or a constant is not ours to place: those are
/// copied. So is a tensor that already goes into another concat, which owns
/// its buffer. \p reader is the concat op that reads \p input, or null for a
/// concat that does not exist yet.
inline int64_t concatInputCopyBytes(Value input, Operation *reader = nullptr) {
  const int64_t bytes = tensorBytes(input.getType());
  Operation *producer = input.getDefiningOp();
  if (!producer || isa<ConstantOp>(producer) ||
      isa<ViewLikeOpInterface>(producer) ||
      isa<tensor::ExtractSliceOp, tensor::ExpandShapeOp,
          tensor::CollapseShapeOp, tensor::CastOp, tensor::InsertSliceOp>(
          producer))
    return bytes;
  if (cast<RankedTensorType>(input.getType()).getDimSize(0) != 1)
    return bytes;
  for (OpOperand &use : input.getUses()) {
    Operation *user = use.getOwner();
    if (user == reader)
      continue;
    auto insert = dyn_cast<tensor::InsertSliceOp>(user);
    if ((insert && insert.getSource() == input) || isa<ConcatOp>(user))
      return bytes;
  }
  return 0;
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
