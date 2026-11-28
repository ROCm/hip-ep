/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- WinogradGuardInputs.cpp - Pooled inputs for hip.winograd_conv ------===//
//
// The Winograd kernel (third_party/migraphx, built with
// MIGRAPHX_WINOGRAD_X_GUARD_BYTES) widens its input buffer descriptor by
// `input_guard_bytes` on each side, so its edge loads read a few bytes before
// and after the input tensor. That memory must be readable. The runtime
// allocates every memory pool with slack at both ends, so any buffer inside a
// pool qualifies; buffers the compiler does not own do not: graph inputs and
// loop-body arguments (func arguments), graph outputs (hip.alloc_output),
// globals and host scratch.
//
// For each hip.winograd_conv with input_guard_bytes > 0 whose input is not
// backed by an entry-block memref.alloc (which hip-pool-allocs turns into a
// pool view), this pass copies the input into a fresh memref.alloc right
// before the op and rewires the op to read the copy:
//
//   %tmp = memref.alloc() : memref<NxCxHxWxf16>
//   memref.copy %x, %tmp
//   hip.winograd_conv(%ctx) ins(%tmp, ...) ...
//   memref.dealloc %tmp
//
// Run after hip-promote-strided-operands (whose copies are already pooled
// allocs) and before hip-pool-allocs, so the copy becomes a pool view.
// HipToLLVM rejects a guarded input that is not a pool view, so a missed case
// fails the compile instead of reading unmapped memory.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/IR/HipDialect.h"
#include "hip/Dialect/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

#include "llvm/ADT/Statistic.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "hip-winograd-guard-inputs"

STATISTIC(NumInputsCopied,
          "Number of hip.winograd_conv inputs copied into a pooled buffer");

namespace mlir {
namespace hip {

#define GEN_PASS_DEF_WINOGRADGUARDINPUTSPASS
#include "hip/Dialect/Transforms/Passes.h.inc"

namespace {

/// The buffer \p value views: follows view-like ops (memref.view, subview,
/// cast, reshapes, hip.packed_view) to the value that owns the memory.
Value viewRoot(Value value) {
  while (auto view = value.getDefiningOp<ViewLikeOpInterface>())
    value = view.getViewSource();
  return value;
}

/// True when \p value already lives in a runtime pool, or will after
/// hip-pool-allocs: its root is a memref.alloc in the function's entry block,
/// or a hip.get_pool (when the pass runs after pooling).
bool isPoolBacked(Value value, Block &entry) {
  Value root = viewRoot(value);
  if (root.getDefiningOp<GetPoolOp>())
    return true;
  auto alloc = root.getDefiningOp<memref::AllocOp>();
  return alloc && alloc->getBlock() == &entry;
}

struct WinogradGuardInputsPass
    : public impl::WinogradGuardInputsPassBase<WinogradGuardInputsPass> {
  void runOnOperation() override;
};

void WinogradGuardInputsPass::runOnOperation() {
  func::FuncOp func = getOperation();
  if (func.empty())
    return;
  Block &entry = func.getBody().front();

  SmallVector<WinogradConvOp> convs;
  func.walk([&](WinogradConvOp op) {
    if (op.getInputGuardBytes() > 0 && isa<MemRefType>(op.getInput().getType()))
      convs.push_back(op);
  });

  // Check every op before rewriting any, so a failure leaves the IR as it
  // was. hip-winograd-conv only takes entry-block convs; a guarded conv
  // anywhere else could not get a pooled copy (hip-pool-allocs only pools the
  // entry block), so stop instead of emitting a kernel that may fault.
  bool misplaced = false;
  for (WinogradConvOp op : convs) {
    if (op->getBlock() != &entry) {
      op.emitError("hip.winograd_conv with input_guard_bytes must be in the "
                   "function entry block so its input can be pooled");
      misplaced = true;
    }
  }
  if (misplaced)
    return signalPassFailure();

  for (WinogradConvOp op : convs) {
    OpOperand &input = op.getInputMutable();
    if (isPoolBacked(input.get(), entry))
      continue;
    Value source = input.get();
    auto sourceType = cast<MemRefType>(source.getType());
    // The lowering passes the aligned pointer only, so the copy has identity
    // layout regardless of the source's.
    auto copyType = MemRefType::get(
        sourceType.getShape(), sourceType.getElementType(),
        MemRefLayoutAttrInterface{}, sourceType.getMemorySpace());
    OpBuilder builder(op);
    Location loc = op.getLoc();
    SmallVector<Value> dynSizes;
    for (int64_t i : llvm::seq<int64_t>(sourceType.getRank()))
      if (sourceType.isDynamicDim(i))
        dynSizes.push_back(memref::DimOp::create(builder, loc, source, i));
    auto alloc = memref::AllocOp::create(builder, loc, copyType, dynSizes);
    memref::CopyOp::create(builder, loc, source, alloc.getResult());
    input.set(alloc.getResult());
    builder.setInsertionPointAfter(op);
    memref::DeallocOp::create(builder, loc, alloc.getResult());
    ++NumInputsCopied;
    LLVM_DEBUG(llvm::dbgs() << "  copied " << sourceType << " input of "
                            << op.getKernelName() << " into a pooled buffer\n");
  }
}

} // namespace
} // namespace hip
} // namespace mlir
