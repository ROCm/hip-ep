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

// hip.winograd_conv(%ctx) ins(%x, %w[, %b]) [residual(%r)] outs(%y)
//   -> wrap_winograd_conv(state, slot, x, w, b|null, r|null, y, N, C, H, W,
//                         K, waves, fold_at_end, full_transform, act, alpha,
//                         post_scale, post_act, post_alpha, shape_class)
// An fp32 conv has no configuration:
//   -> wrap_winograd_conv_f32(state, slot, x, w, b|null, r|null, y, N, C, H, W,
//                             K, act, alpha, post_scale, post_act, post_alpha)
// The kernels are compiled ahead of time; the configuration attributes pick
// the instance at run time. The runtime builds the filter store from %w once
// per op state.
struct WinogradConvOpLowering : public ConvertOpToLLVMPattern<WinogradConvOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(WinogradConvOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const bool isF32 = op.isF32();
    if (!isF32 && op.getWaves() == 0)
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
    auto f64Const = [&](double v) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, f64Type,
                                      rewriter.getF64FloatAttr(v));
    };
    // One null pointer for an absent bias and residual.
    Value null;
    auto nullPtr = [&]() -> Value {
      if (!null)
        null = LLVM::ZeroOp::create(rewriter, loc, ptrType);
      return null;
    };

    // [N, C, H, W] of the input, however it is stored.
    SmallVector<int64_t, 4> x = op.getConvInputShape();
    StringRef view = op.getInputView();
    const int64_t K = cast<MemRefType>(op.getWeights().getType()).getDimSize(0);

    Value input = extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc);
    Value weights =
        extractContiguousMemRefPtr(adaptor.getWeights(), rewriter, loc);
    Value bias =
        adaptor.getBias()
            ? extractContiguousMemRefPtr(adaptor.getBias(), rewriter, loc)
            : nullPtr();
    // The output and the residual may be packed concat slots: the kernel
    // reads and stores densely from the first element, so pass
    // alignedPtr + offset.
    Value output = extractMemRefDataPtr(
        adaptor.getOutput(), cast<MemRefType>(op.getOutput().getType()),
        getTypeConverter(), rewriter, loc);
    if (!output)
      return rewriter.notifyMatchFailure(op, "winograd_conv output pointer");
    Value residual;
    if (!op.getResidual()) {
      residual = nullPtr();
    } else {
      residual = extractMemRefDataPtr(
          adaptor.getResidual(), cast<MemRefType>(op.getResidual().getType()),
          getTypeConverter(), rewriter, loc);
      if (!residual)
        return rewriter.notifyMatchFailure(op,
                                           "winograd_conv residual pointer");
    }

    // ReLU is max(s, s * 0); the runtime applies max(s, s * alpha) when act.
    auto slope = [](StringRef activation, APFloat alpha) {
      return activation == "leaky_relu" ? alpha.convertToDouble() : 0.0;
    };
    StringRef activation = op.getActivation();
    StringRef postActivation = op.getPostActivation();

    SmallVector<Value, 21> args = {adaptor.getCtx(),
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
                                   i64Const(K)};
    if (!isF32)
      args.append({i64Const(op.getWaves()), i64Const(op.getFoldAtEnd() ? 1 : 0),
                   i64Const(op.getFullTransform() ? 1 : 0)});
    args.append({i64Const(activation != "none" ? 1 : 0),
                 f64Const(slope(activation, op.getAlpha())),
                 f64Const(op.getPostScale().convertToDouble()),
                 i64Const(postActivation != "none" ? 1 : 0),
                 f64Const(slope(postActivation, op.getPostAlpha()))});
    if (!isF32)
      // Flags: bit 0 allows the shape-class instance, bit 1 stores the
      // output [N, H, W, K], bit 2 reads the input [N, H, W, C], bits 3
      // and 4 read it in place from the source of a 2x view (DepthToSpace,
      // nearest upsample), bit 5 allows the odd-class instance for a
      // channels-first conv with an odd H or W.
      args.push_back(
          i64Const((op.getShapeClass() ? 1 : 0) | (op.getOutputNhwc() ? 2 : 0) |
                   (op.getInputNhwc() ? 4 : 0) | (view == "d2s" ? 8 : 0) |
                   (view == "up2" ? 16 : 0) | (op.getOddClass() ? 32 : 0)));
    FailureOr<LLVM::LLVMFuncOp> fn = LLVM::lookupOrCreateFn(
        rewriter, module, isF32 ? kWrapWinogradConvF32 : kWrapWinogradConv,
        llvm::to_vector(ValueRange(args).getTypes()), i32Type);
    if (failed(fn))
      return failure();
    LLVM::CallOp::create(rewriter, loc, *fn, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

static bool isViewOfGetPool(Value value) {
  while (auto view = value.getDefiningOp<ViewLikeOpInterface>())
    value = view.getViewSource();
  if (auto select = value.getDefiningOp<arith::SelectOp>())
    return isViewOfGetPool(select.getTrueValue()) &&
           isViewOfGetPool(select.getFalseValue());
  return static_cast<bool>(value.getDefiningOp<GetPoolOp>());
}

// The kernel reads input_guard_bytes before and after its input. Only the
// runtime pools are allocated with that slack (kPoolGuard in
// lib/Runtime/hipdnn_ep_runtime_state.cpp), and hip-winograd-guard-inputs
// copies every other input into one. Anything else here is a pipeline bug
// that could read unmapped memory, so fail the compile.
LogicalResult verifyWinogradConvInputGuard(WinogradConvOp op) {
  if (op.getInputGuardBytes() <= 0)
    return success();
  if (isViewOfGetPool(op.getInput()))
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
