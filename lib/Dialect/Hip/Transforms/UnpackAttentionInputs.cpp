/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- UnpackAttentionInputs.cpp - Separate packed Q, K and V -------------===//
//
// hip.multi_head_attention takes K and V packed in one key
// [B, S, N, 2, H], or Q, K and V packed in one query [B, S, N, 3, H]. The
// runtime kernel reads three separate [B, S, N * H] tensors, so an attention
// that still has a packed operand here is rewritten to that form.
//
// The pack axis moves to the front, which makes each part one contiguous run
// of the transposed tensor. hip-promote-strided-operands still reserves a
// temporary for each part, but copies into it only when hip.is_contiguous
// fails at run time; a contiguous part is read in place.
//
//   Before:
//     %y = hip.multi_head_attention(%ctx)
//         ins(%q, %kv : tensor<?x?x320xf16>, tensor<?x?x8x2x40xf16>) ...
//   After:
//     %t = hip.transpose(%ctx) ins(%kv) ... {perm = [3, 0, 1, 2, 4]}
//         : tensor<2x?x?x8x40xf16>
//     %c = tensor.collapse_shape %t [[0], [1], [2], [3, 4]]
//         : tensor<2x?x?x8x40xf16> into tensor<2x?x?x320xf16>
//     %k = tensor.extract_slice %c[0, 0, 0, 0] [1, %b, %s, 320] [1, 1, 1, 1]
//     %v = tensor.extract_slice %c[1, 0, 0, 0] [1, %b, %s, 320] [1, 1, 1, 1]
//     %y = hip.multi_head_attention(%ctx)
//         ins(%q, %k, %v : tensor<?x?x320xf16>, tensor<?x?x320xf16>,
//                          tensor<?x?x320xf16>) ...
//
// On the rocMLIR path this runs after the kernels are compiled: a rocMLIR
// attention kernel reads the packed operand itself.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

#include <utility>

namespace mlir::hip {
#define GEN_PASS_DEF_UNPACKATTENTIONINPUTSPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

/// True when `value` is a tensor [B, S, numHeads, parts, H] with a static H.
/// B and S may be dynamic.
bool isPacked(Value value, int64_t numHeads, int64_t parts) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  return type && type.getRank() == 5 && type.getDimSize(2) == numHeads &&
         type.getDimSize(3) == parts && !type.isDynamicDim(4);
}

/// The parts of `packed` [B, S, N, P, H], each as [B, S, N * H].
SmallVector<Value> unpack(PatternRewriter &rewriter, Location loc, Value ctx,
                          Value packed) {
  constexpr int64_t kPackFirst[] = {3, 0, 1, 2, 4};
  auto packedType = cast<RankedTensorType>(packed.getType());
  Type elementType = packedType.getElementType();
  const int64_t batch = packedType.getDimSize(0);
  const int64_t seq = packedType.getDimSize(1);
  const int64_t parts = packedType.getDimSize(3);
  const int64_t hidden = packedType.getDimSize(2) * packedType.getDimSize(4);

  SmallVector<OpFoldResult> packedSizes =
      tensor::getMixedSizes(rewriter, loc, packed);
  SmallVector<OpFoldResult> transposedSizes;
  for (int64_t axis : kPackFirst)
    transposedSizes.push_back(packedSizes[axis]);
  Value init =
      tensor::EmptyOp::create(rewriter, loc, transposedSizes, elementType);
  Value transposed = TransposeOp::create(rewriter, loc, ctx, packed, init,
                                         rewriter.getI64ArrayAttr(kPackFirst))
                         ->getResult(0);

  // Join the heads before slicing, while the tensor is still contiguous.
  Value joined = tensor::CollapseShapeOp::create(
      rewriter, loc,
      RankedTensorType::get({parts, batch, seq, hidden}, elementType),
      transposed, SmallVector<ReassociationIndices>{{0}, {1}, {2}, {3, 4}});

  auto partType = RankedTensorType::get({batch, seq, hidden}, elementType);
  const OpFoldResult zero = rewriter.getIndexAttr(0);
  const OpFoldResult one = rewriter.getIndexAttr(1);
  SmallVector<OpFoldResult> sizes{one, packedSizes[0], packedSizes[1],
                                  rewriter.getIndexAttr(hidden)};
  SmallVector<OpFoldResult> strides(4, one);
  SmallVector<Value> result;
  for (int64_t part = 0; part < parts; ++part) {
    SmallVector<OpFoldResult> offsets{rewriter.getIndexAttr(part), zero, zero,
                                      zero};
    result.push_back(tensor::ExtractSliceOp::create(
        rewriter, loc, partType, joined, offsets, sizes, strides));
  }
  return result;
}

struct UnpackAttentionInputs : public OpRewritePattern<MultiHeadAttentionOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(MultiHeadAttentionOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getValue())
      return rewriter.notifyMatchFailure(op, "value is a separate operand");

    const int64_t numHeads = op.getNumHeads();
    Value query = op.getQuery();
    Value key = op.getKey();
    Value value;
    if (key) {
      if (!isPacked(key, numHeads, /*parts=*/2))
        return rewriter.notifyMatchFailure(op, "key is not [B, S, N, 2, H]");
      // The operation defines no projection bias for a packed key.
      if (op.getBias())
        return rewriter.notifyMatchFailure(op, "packed key with a bias");
      SmallVector<Value> parts =
          unpack(rewriter, op.getLoc(), op.getCtx(), key);
      key = parts[0];
      value = parts[1];
    } else {
      if (!isPacked(query, numHeads, /*parts=*/3))
        return rewriter.notifyMatchFailure(op, "query is not [B, S, N, 3, H]");
      SmallVector<Value> parts =
          unpack(rewriter, op.getLoc(), op.getCtx(), query);
      query = parts[0];
      key = parts[1];
      value = parts[2];
    }

    auto separate = MultiHeadAttentionOp::create(
        rewriter, op.getLoc(), op->getResultTypes(), op.getCtx(), query, key,
        value, op.getBias(), op.getKeyPaddingMask(), op.getAttentionBias(),
        op.getPastKey(), op.getPastValue(), op.getPastSequenceLength(),
        op.getCacheIndirection(), op.getRowIds(), op.getColIds(),
        op.getOutput(), op.getPresentKey(), op.getPresentValue(), op.getQk(),
        op.getNumHeadsAttr(), op.getMaskFilterValueAttr(), op.getScaleAttr(),
        op.getUnidirectionalAttr());
    separate->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    rewriter.replaceOp(op, separate->getResults());
    return success();
  }
};

struct UnpackAttentionInputsPass
    : public impl::UnpackAttentionInputsPassBase<UnpackAttentionInputsPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<UnpackAttentionInputs>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::hip
