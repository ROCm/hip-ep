/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "OnnxToHipUtils.h"
#include "hip/bitwise_abi.h"

#include <type_traits>

namespace mlir::hip {
namespace {

// ONNX opset 18: C = A & B, A | B, or A ^ B with multidirectional
// broadcasting; Y = ~X with the input shape. The result preserves the type.
template <typename HipOp> struct BitwiseToHip : RewritePattern {
  BitwiseToHip(StringRef name, MLIRContext *ctx)
      : RewritePattern(name, /*benefit=*/1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    constexpr bool unary = std::is_same_v<HipOp, BitwiseNotOp>;
    if (op->getNumOperands() != (unary ? 1u : 2u) || op->getNumResults() != 1)
      return rewriter.notifyMatchFailure(op,
                                         "unexpected input or result count");

    auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!resultType)
      return rewriter.notifyMatchFailure(op, "expected ranked tensor result");
    auto elementType = dyn_cast<IntegerType>(resultType.getElementType());
    if (!elementType ||
        (elementType.getWidth() != 8 && elementType.getWidth() != 16 &&
         elementType.getWidth() != 32 && elementType.getWidth() != 64))
      return rewriter.notifyMatchFailure(op,
                                         "expected 8/16/32/64-bit integers");

    if (!unary && resultType.getRank() > HIP_BITWISE_MAX_BROADCAST_RANK)
      return rewriter.notifyMatchFailure(op,
                                         "bitwise broadcast rank exceeds 8");
    for (Value input : op->getOperands()) {
      auto inputType = dyn_cast<RankedTensorType>(input.getType());
      if (!inputType || inputType.getElementType() != elementType ||
          inputType.getRank() > resultType.getRank())
        return rewriter.notifyMatchFailure(op,
                                           "incompatible bitwise input type");
    }

    auto ctx = getContextArg(op, rewriter);
    if (failed(ctx))
      return failure();
    Location loc = op->getLoc();
    // The shared rule on one operand is the identity shape for BitwiseNot.
    auto init = createBroadcastEmptyTensor(rewriter, loc, resultType,
                                           op->getOperands());
    if (failed(init))
      return rewriter.notifyMatchFailure(op,
                                         "incompatible bitwise result shape");

    if constexpr (unary)
      rewriter.replaceOpWithNewOp<HipOp>(op, *ctx, op->getOperand(0), *init);
    else
      rewriter.replaceOpWithNewOp<HipOp>(op, *ctx, op->getOperand(0),
                                         op->getOperand(1), *init);
    return success();
  }
};

} // namespace

void populateBitwiseConversionPatterns(RewritePatternSet &patterns,
                                       MLIRContext *ctx) {
  patterns.add<BitwiseToHip<BitwiseAndOp>>("onnx.BitwiseAnd", ctx);
  patterns.add<BitwiseToHip<BitwiseOrOp>>("onnx.BitwiseOr", ctx);
  patterns.add<BitwiseToHip<BitwiseXorOp>>("onnx.BitwiseXor", ctx);
  patterns.add<BitwiseToHip<BitwiseNotOp>>("onnx.BitwiseNot", ctx);
}
} // namespace mlir::hip
