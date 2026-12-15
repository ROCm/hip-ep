/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===----------------------------------------------------------------------===//
// Forward the input of a Tile that repeats nothing and of an Expand that
// broadcasts nothing.
//
// A Tile whose repeats are all 1 and an Expand to the input's own shape copy
// their input element for element. Each op verifies, and it launches a kernel
// that reads and writes the whole tensor:
//
//   %e = tensor.empty() : tensor<1x64x56x56xf16>
//   %y = hip.expand(%ctx) ins(%x, %shape : tensor<1x64x56x56xf16>,
//                             tensor<4xi64>)
//                         outs(%e : tensor<1x64x56x56xf16>)
//
// %y is %x. Exporters emit these ops when a repeat count is a model parameter
// that happens to be 1, and lowering emits them too: a static ONNX Tile
// becomes a hip.expand, which keeps every extent when all repeats are 1.
//
// The patterns run in the tensor domain, on the canonicalizer Pipelines.cpp
// schedules before bufferization and CompilerDriver.cpp schedules before the
// rocMLIR fusion. In memref form an op has no result, so they fail closed.
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/IR/HipShapeUtils.h"

#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::hip;

namespace {

/// Whether `value` is a constant vector of ones: an `arith.constant`, or a
/// `hip.constant` that still holds its payload inline. The carrier has no
/// folder, so m_Constant does not match it.
bool isConstantOnes(Value value, SmallVectorImpl<int64_t> &ones) {
  bool matched = matchConstantIntTensor(value, ones);
  if (!matched)
    if (auto carrier = value.getDefiningOp<ConstantOp>())
      matched = parseDenseIntElements(
          dyn_cast_if_present<DenseElementsAttr>(carrier.getValueAttr()), ones);
  return matched &&
         llvm::all_of(ones, [](int64_t value) { return value == 1; });
}

/// The type of `input` when `op` is in tensor form and returns that type, else
/// null.
RankedTensorType getUnchangedType(Operation *op, Value input) {
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  if (!inputType || op->getNumResults() != 1 ||
      op->getResult(0).getType() != inputType)
    return {};
  return inputType;
}

// An output extent is the input extent times its repeat. With a static shape,
// an unchanged extent means a repeat of 1 or an empty tensor. With a dynamic
// extent, only repeats known to be 1 show it.
struct ForwardUnrepeatedInput : public OpRewritePattern<TileOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TileOp tile,
                                PatternRewriter &rewriter) const override {
    RankedTensorType type = getUnchangedType(tile, tile.getInput());
    SmallVector<int64_t> repeats;
    if (!type ||
        (!type.hasStaticShape() && !isConstantOnes(tile.getRepeats(), repeats)))
      return rewriter.notifyMatchFailure(tile, "may repeat its input");
    rewriter.replaceOp(tile, tile.getInput());
    return success();
  }
};

// A broadcast that keeps every extent copies. With a dynamic extent that is
// known only when `shape` is all ones and adds no leading dimension.
struct ForwardUnbroadcastInput : public OpRewritePattern<ExpandOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ExpandOp expand,
                                PatternRewriter &rewriter) const override {
    RankedTensorType type = getUnchangedType(expand, expand.getInput());
    SmallVector<int64_t> shape;
    if (!type || (!type.hasStaticShape() &&
                  !(isConstantOnes(expand.getShape(), shape) &&
                    static_cast<int64_t>(shape.size()) <= type.getRank())))
      return rewriter.notifyMatchFailure(expand, "may broadcast its input");
    rewriter.replaceOp(expand, expand.getInput());
    return success();
  }
};

} // namespace

void TileOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                         MLIRContext *context) {
  patterns.add<ForwardUnrepeatedInput>(context);
}

void ExpandOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                           MLIRContext *context) {
  patterns.add<ForwardUnbroadcastInput>(context);
}
