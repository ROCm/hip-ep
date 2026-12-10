/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

namespace mlir {
namespace hip {
namespace {

// hip.winograd_conv(%ctx) ins(%x, %w[, %b]) outs(%y)
//   -> wrap_winograd_conv_aot(state, slot, x, w, b|null, y, N, C, H, W, K,
//                             waves, out_blocks, channel_split, fold_at_end,
//                             full_transform, act, alpha, variants)
// The kernels are compiled ahead of time; the configuration attributes pick
// the instance at run time. variants: 1 = `specialized` (the instance built
// for this shape), 2 = `shape_class` (the instance built for its class). The
// runtime builds the filter store from %w once per op state.
//
// With a residual %r:
//   -> wrap_winograd_conv_fused(state, slot, x, w, b, r, y, N, C, H, W, K,
//                               waves, out_blocks, channel_split, fold_at_end,
//                               full_transform, act, alpha, post_scale,
//                               post_act, post_alpha, variants | 4)
struct WinogradConvOpLowering : public ConvertOpToLLVMPattern<WinogradConvOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(WinogradConvOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.getWaves() == 0)
      return rewriter.notifyMatchFailure(
          op, "hip.winograd_conv has no configuration assigned");
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();
    Type f64Type = rewriter.getF64Type();
    auto i64Const = [&](int64_t v) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(v));
    };

    ArrayRef<int64_t> x = cast<MemRefType>(op.getInput().getType()).getShape();
    const int64_t K = cast<MemRefType>(op.getWeights().getType()).getDimSize(0);

    Value input = extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc);
    Value weights =
        extractContiguousMemRefPtr(adaptor.getWeights(), rewriter, loc);
    Value bias =
        adaptor.getBias()
            ? extractContiguousMemRefPtr(adaptor.getBias(), rewriter, loc)
            : LLVM::ZeroOp::create(rewriter, loc, ptrType).getResult();
    // The output may be a packed concat slot: the kernel stores densely from
    // the first element, so pass alignedPtr + offset.
    Value output = extractMemRefDataPtr(
        adaptor.getOutput(), cast<MemRefType>(op.getOutput().getType()),
        getTypeConverter(), rewriter, loc);
    if (!output)
      return rewriter.notifyMatchFailure(op, "winograd_conv output pointer");

    // ReLU is max(s, s * 0); the runtime applies max(s, s * alpha) when act.
    StringRef activation = op.getActivation();
    const bool act = activation != "none";
    const double alpha =
        activation == "leaky_relu" ? op.getAlpha().convertToDouble() : 0.0;
    Value alphaValue = LLVM::ConstantOp::create(
        rewriter, loc, f64Type, rewriter.getF64FloatAttr(alpha));
    const int64_t variants =
        (op.getSpecialized() ? 1 : 0) | (op.getShapeClass() ? 2 : 0);

    if (op.getResidual()) {
      // The residual may be a packed concat slot too: alignedPtr + offset.
      Value residual = extractMemRefDataPtr(
          adaptor.getResidual(), cast<MemRefType>(op.getResidual().getType()),
          getTypeConverter(), rewriter, loc);
      if (!residual)
        return rewriter.notifyMatchFailure(op,
                                           "winograd_conv residual pointer");
      StringRef postActivation = op.getPostActivation();
      const double postAlpha = postActivation == "leaky_relu"
                                   ? op.getPostAlpha().convertToDouble()
                                   : 0.0;
      auto f64Const = [&](double v) -> Value {
        return LLVM::ConstantOp::create(rewriter, loc, f64Type,
                                        rewriter.getF64FloatAttr(v));
      };
      SmallVector<Type, 23> fusedTypes = {
          ptrType, i32Type, ptrType, ptrType, ptrType, ptrType,
          ptrType, i64Type, i64Type, i64Type, i64Type, i64Type,
          i64Type, i64Type, i64Type, i64Type, i64Type, i64Type,
          f64Type, f64Type, i64Type, f64Type, i64Type};
      FailureOr<LLVM::LLVMFuncOp> fusedFn = LLVM::lookupOrCreateFn(
          rewriter, module, kWrapWinogradConvFused, fusedTypes, i32Type);
      if (failed(fusedFn))
        return failure();
      SmallVector<Value, 23> fusedArgs = {
          adaptor.getCtx(),
          getOpStateSlotValue(op, rewriter, loc),
          input,
          weights,
          bias,
          residual,
          output,
          i64Const(x[0]),
          i64Const(x[1]),
          i64Const(x[2]),
          i64Const(x[3]),
          i64Const(K),
          i64Const(op.getWaves()),
          i64Const(op.getOutBlocks()),
          i64Const(op.getChannelSplit()),
          i64Const(op.getFoldAtEnd() ? 1 : 0),
          i64Const(op.getFullTransform() ? 1 : 0),
          i64Const(act ? 1 : 0),
          alphaValue,
          f64Const(op.getPostScale().convertToDouble()),
          i64Const(postActivation != "none" ? 1 : 0),
          f64Const(postAlpha),
          i64Const(variants | 4)};
      LLVM::CallOp::create(rewriter, loc, *fusedFn, fusedArgs);
      rewriter.eraseOp(op);
      return success();
    }

    SmallVector<Type, 19> paramTypes = {
        ptrType, i32Type, ptrType, ptrType, ptrType, ptrType, i64Type,
        i64Type, i64Type, i64Type, i64Type, i64Type, i64Type, i64Type,
        i64Type, i64Type, i64Type, f64Type, i64Type};
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapWinogradConv, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();
    SmallVector<Value, 19> args = {adaptor.getCtx(),
                                   getOpStateSlotValue(op, rewriter, loc),
                                   input,
                                   weights,
                                   bias,
                                   output,
                                   i64Const(x[0]),
                                   i64Const(x[1]),
                                   i64Const(x[2]),
                                   i64Const(x[3]),
                                   i64Const(K),
                                   i64Const(op.getWaves()),
                                   i64Const(op.getOutBlocks()),
                                   i64Const(op.getChannelSplit()),
                                   i64Const(op.getFoldAtEnd() ? 1 : 0),
                                   i64Const(op.getFullTransform() ? 1 : 0),
                                   i64Const(act ? 1 : 0),
                                   alphaValue,
                                   i64Const(variants)};
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

// The kernel reads input_guard_bytes before and after its input. Only the
// runtime pools are allocated with that slack (kPoolGuard in
// lib/Runtime/hipdnn_ep_runtime_state.cpp), and hip-winograd-guard-inputs
// copies every other input into one. Anything else here is a pipeline bug
// that could read unmapped memory, so fail the compile.
LogicalResult verifyWinogradConvInputGuard(WinogradConvOp op) {
  if (op.getInputGuardBytes() <= 0)
    return success();
  Value root = op.getInput();
  while (auto view = root.getDefiningOp<ViewLikeOpInterface>())
    root = view.getViewSource();
  if (root.getDefiningOp<GetPoolOp>())
    return success();
  return op.emitError("hip.winograd_conv reads ")
         << op.getInputGuardBytes()
         << " guard bytes around its input, which must be a view of "
            "hip.get_pool (run hip-winograd-guard-inputs before "
            "hip-pool-allocs)";
}

void populateWinogradConvLoweringPatterns(const LLVMTypeConverter &converter,
                                          RewritePatternSet &patterns) {
  patterns.add<WinogradConvOpLowering>(converter);
}

} // namespace hip
} // namespace mlir
