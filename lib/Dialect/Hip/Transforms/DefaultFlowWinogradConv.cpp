/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- DefaultFlowWinogradConv.cpp - Default-flow Winograd convs ---------===//
//
// Rewrites an eligible fp16 3x3 conv, and the activation that follows it, into
// one configured hip.winograd_conv before constant externalization.
//
// Before:
//   %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x64x72x84xf16>,
//                         tensor<64x64x3x3xf16>, tensor<64xf16>)
//                     outs(%e0 : tensor<1x64x72x84xf16>) {kernel_shape = [3,
//                     3], strides = [1, 1], pads = [1, 1, 1, 1], dilations =
//                     [1, 1], group = 1}
//   %y = hip.leaky_relu(%ctx) ins(%c : ...) outs(%e1 : ...) {alpha = 0.1}
// After:
//   %y = hip.winograd_conv(%ctx) ins(%x, %w, %b : ...) outs(%e1 : ...)
//                              {activation = "leaky_relu", alpha = 0.1}
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/DefaultFlowWinogradParams.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "hip/Dialect/Hip/Transforms/WinogradOpConfig.h"
#include "hip/Dialect/Hip/Transforms/WinogradRewrite.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/PatternMatch.h>

namespace mlir::hip {
#define GEN_PASS_DEF_DEFAULTFLOWWINOGRADCONVPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

bool isEligible(ConvOp conv, bool skipGate) {
  if (!winograd::isCandidate(conv))
    return false;
  // Resize already produces a stored input. For other views the gate
  // does not model the cost of materializing a packed, guarded input.
  if (!conv.getInput().getDefiningOp<ResizeOp>() &&
      winograd::isViewProducer(conv.getInput()))
    return false;
  auto x = cast<RankedTensorType>(conv.getInput().getType()).getShape();
  auto w = cast<RankedTensorType>(conv.getWeights().getType()).getShape();
  return skipGate || defaultWinogradGate({x[1], w[0], x[2], x[3], x[0]});
}

struct DefaultFlowWinogradConvPass
    : public impl::DefaultFlowWinogradConvPassBase<
          DefaultFlowWinogradConvPass> {
  using impl::DefaultFlowWinogradConvPassBase<
      DefaultFlowWinogradConvPass>::DefaultFlowWinogradConvPassBase;

  void runOnOperation() override {
    const std::string gateName = gate.getValue();
    if (!isValidDefaultWinogradGate(gateName)) {
      getOperation().emitError() << "hip-default-winograd-conv: unknown gate '"
                                 << gateName << "' (expected default or none)";
      return signalPassFailure();
    }
    SmallVector<ConvOp> convs;
    getOperation().walk([&](ConvOp op) {
      if (isEligible(op, gateName == "none"))
        convs.push_back(op);
    });
    llvm::StringSet<> logged;
    IRRewriter rewriter(&getContext());
    for (ConvOp conv : convs) {
      auto e = winograd::matchEpilogue(conv, fuseResidual);
      Operation *replaced = e.ops.empty() ? conv.getOperation() : e.ops.back();
      auto dps = cast<DestinationStyleOpInterface>(replaced);
      Value output = dps.getDpsInitOperand(0)->get();
      rewriter.setInsertionPoint(replaced);
      auto wg = WinogradConvOp::create(
          rewriter, conv.getLoc(), replaced->getResultTypes(), conv.getCtx(),
          conv.getInput(), conv.getWeights(), conv.getBias(), e.residual,
          output, e.activation, e.alpha, e.scale, e.postActivation,
          e.postAlpha);
      configureWinogradOp(wg, kDefaultEightWaveWork, /*oddClass=*/false,
                          logConfigs ? &llvm::errs() : nullptr, logged);
      rewriter.replaceOp(replaced, wg->getResults());
      // The other matched ops, last to first (each one's only reader is
      // gone), then the conv.
      if (!e.ops.empty()) {
        for (Operation *op : llvm::reverse(ArrayRef(e.ops).drop_back()))
          rewriter.eraseOp(op);
        rewriter.eraseOp(conv);
      }
    }
  }
};

} // namespace
} // namespace mlir::hip
