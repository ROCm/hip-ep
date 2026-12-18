/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- PackBroadcastTo4D.cpp - Pre-lower binary broadcasts to 4-D ---------===//
//
// Pre-lowering pattern set inside convert-onnx-to-hip, alongside
// GatherShapeFold / ReshapeShapeFold / PadShapeFold / SliceShapeFold. It
// rewrites static high-rank
// onnx.Add/Sub/Mul/Div/Less/Greater/Max/Min/And/Mod/Xor operations into
// collapse_shape -> rank-<=4 ONNX op -> expand_shape before compute conversion
// creates the corresponding HIP op. Only the two-operand form is matched;
// variadic onnx.Max/onnx.Min (three or more inputs) are left unchanged.
//
// onnx.Clip and onnx.Relu are packed the same way. They are not broadcasts,
// but both expand into hip.max/hip.min during conversion and so hit the same
// rank-4 ceiling in the elementwise ABI; their broadcast lives entirely on the
// first operand, and Clip's optional min/max bounds are scalars that are
// forwarded unchanged. A Clip supplying neither bound is an identity and is
// left alone.
//
// Before:
//   %r = "onnx.Add"(%a, %b) : (...) -> tensor<6x2500x8x1x2x4x2xf32>
//
// After, using reassociation [[0], [1], [2,3,4], [5,6]]:
//   %pa = tensor.collapse_shape %a    ... into tensor<6x2500x1x8xf32>
//   %pb = tensor.collapse_shape %b    ... into tensor<6x2500x16x8xf32>
//   %pr = "onnx.Add"(%pa, %pb) : (...) -> tensor<6x2500x16x8xf32>
//   %r  = tensor.expand_shape %pr ... into tensor<6x2500x8x1x2x4x2xf32>
//
// A contiguous group is safe only when each operand is either fully broadcast
// in the group (product 1) or fully present (product equals the output group
// product). Unsafe and dynamic cases are deliberately left unchanged for the
// HIP-to-LLVM backend to diagnose or support.
//
//===----------------------------------------------------------------------===//

#include "OnnxToHipUtils.h"

#include "hip/Dialect/Hip/IR/HipShapeUtils.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"

#define DEBUG_TYPE "onnx-pack-broadcast-to-4d"

STATISTIC(NumBroadcastsPacked,
          "Number of high-rank ONNX binary broadcasts packed to rank <= 4");

namespace mlir {
namespace hip {
namespace {

// The rank the HIP elementwise kernels take.
constexpr int64_t kMaxPackedRank = 4;

struct PackedBroadcast {
  SmallVector<Value> operands;
  RankedTensorType packedResultType;
  RankedTensorType originalResultType;
  SmallVector<ReassociationIndices> reassociation;
};

static FailureOr<PackedBroadcast> packBroadcast(OpBuilder &builder,
                                                Location loc,
                                                ArrayRef<Value> dataOperands,
                                                RankedTensorType resultType) {
  int64_t rank = resultType.getRank();
  if (!resultType.hasStaticShape() || dataOperands.empty())
    return failure();

  SmallVector<ArrayRef<int64_t>> operandShapes;
  for (Value operand : dataOperands) {
    auto type = dyn_cast<RankedTensorType>(operand.getType());
    if (!type || !type.hasStaticShape())
      return failure();
    operandShapes.push_back(type.getShape());
  }
  FailureOr<SmallVector<ReassociationIndices>> groups =
      packBroadcastAxes(resultType.getShape(), operandShapes, kMaxPackedRank);
  if (failed(groups))
    return failure();

  SmallVector<Value> packedOperands;
  for (Value operand : dataOperands)
    packedOperands.push_back(
        packBroadcastOperand(builder, loc, operand, rank, *groups));

  // inferCollapsedType drops the encoding.
  RankedTensorType collapsed =
      tensor::CollapseShapeOp::inferCollapsedType(resultType, *groups);
  auto packedResultType =
      RankedTensorType::get(collapsed.getShape(), collapsed.getElementType(),
                            resultType.getEncoding());
  return PackedBroadcast{std::move(packedOperands), packedResultType,
                         resultType, std::move(*groups)};
}

struct PackBroadcastPattern : public RewritePattern {
  // The first `numDataOperands` operands carry the broadcast and get packed.
  // `maxOperands` bounds the total operand count; it exceeds
  // `numDataOperands` only for onnx.Clip, whose optional min/max bounds ride
  // along unchanged and so must be rank-0 tensors or `none`. Every other op
  // is matched at an exact count, which keeps variadic onnx.Max/onnx.Min out
  // of the pattern.
  PackBroadcastPattern(StringRef opName, MLIRContext *ctx,
                       unsigned numDataOperands, unsigned maxOperands)
      : RewritePattern(opName, /*benefit=*/1, ctx),
        numDataOperands(numDataOperands), maxOperands(maxOperands) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    unsigned numOperands = op->getNumOperands();
    if (numOperands < numDataOperands || numOperands > maxOperands ||
        op->getNumResults() != 1)
      return failure();
    auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!resultType || resultType.getRank() <= kMaxPackedRank)
      return failure();

    // A pass-through operand that carried shape would silently disagree with
    // the packed result, so only scalars and `none` may ride along. This is a
    // whitelist on purpose: an unranked operand carries no rank to check, so
    // rejecting merely the ranked-and-non-scalar case would let it through.
    OperandRange trailing = op->getOperands().drop_front(numDataOperands);
    bool anyTrailingPresent = false;
    for (Value extra : trailing) {
      if (isa<NoneType>(extra.getType()))
        continue;
      auto extraType = dyn_cast<RankedTensorType>(extra.getType());
      if (!extraType || extraType.getRank() != 0)
        return failure();
      anyTrailingPresent = true;
    }

    // Clip-6 carries its bounds as `min` / `max` attributes, which
    // addAttributes below copies onto the packed op.
    if (op->hasAttr("min") || op->hasAttr("max"))
      anyTrailingPresent = true;

    // An op whose optional operands are all absent is an identity: onnx.Clip
    // with neither bound does nothing, so packing it would churn reshapes and
    // inflate the statistic for no gain.
    if (maxOperands > numDataOperands && !anyTrailingPresent)
      return failure();

    SmallVector<Value> dataOperands(
        op->getOperands().take_front(numDataOperands));
    FailureOr<PackedBroadcast> packing =
        packBroadcast(rewriter, op->getLoc(), dataOperands, resultType);
    if (failed(packing))
      return failure();

    OperationState state(op->getLoc(), op->getName().getStringRef());
    state.addOperands(packing->operands);
    state.addOperands(trailing);
    state.addTypes(packing->packedResultType);
    state.addAttributes(op->getAttrs());
    Operation *packedOp = rewriter.create(state);

    SmallVector<OpFoldResult> outputShape;
    for (int64_t dim : packing->originalResultType.getShape())
      outputShape.push_back(rewriter.getIndexAttr(dim));
    Value restored =
        tensor::ExpandShapeOp::create(
            rewriter, op->getLoc(), packing->originalResultType,
            packedOp->getResult(0), packing->reassociation, outputShape)
            .getResult();
    rewriter.replaceOp(op, restored);
    ++NumBroadcastsPacked;
    return success();
  }

private:
  unsigned numDataOperands;
  unsigned maxOperands;
};

} // namespace

void populatePackBroadcastTo4DPatterns(RewritePatternSet &patterns,
                                       MLIRContext *ctx) {
  for (StringRef opName : {"onnx.Add", "onnx.Sub", "onnx.Mul", "onnx.Div",
                           "onnx.Less", "onnx.Greater", "onnx.Max", "onnx.Min",
                           "onnx.And", "onnx.Mod", "onnx.Xor"})
    patterns.add<PackBroadcastPattern>(opName, ctx, /*numDataOperands=*/2,
                                       /*maxOperands=*/2);
  // hip.max and hip.min are also produced by onnx.Clip and onnx.Relu, which
  // carry the whole broadcast on their first operand; Clip's min/max bounds
  // are scalars that pack through untouched.
  patterns.add<PackBroadcastPattern>("onnx.Relu", ctx, /*numDataOperands=*/1,
                                     /*maxOperands=*/1);
  patterns.add<PackBroadcastPattern>("onnx.Clip", ctx, /*numDataOperands=*/1,
                                     /*maxOperands=*/3);
}

} // namespace hip
} // namespace mlir
