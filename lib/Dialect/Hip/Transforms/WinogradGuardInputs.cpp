/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- WinogradGuardInputs.cpp - Pooled inputs for hip.winograd_conv ------===//
//
// The Winograd kernel (lib/Runtime/Kernels/hip/winograd, built with
// HIP_WINOGRAD_X_GUARD_BYTES) widens its input buffer descriptor by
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
// Convs that read the same input value share one copy, made before the first
// of them and freed after the last, as long as nothing between them may write
// that buffer; otherwise a later conv gets a fresh copy so it never reads
// stale data.
//
// Run after hip-promote-strided-operands (whose copies are already pooled
// allocs) and before hip-pool-allocs, so the copy becomes a pool view.
// HipToLLVM rejects a guarded input that is not a pool view, so a missed case
// fails the compile instead of reading unmapped memory.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

#include "llvm/ADT/DenseMap.h"

#include "llvm/ADT/Statistic.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "hip-winograd-guard-inputs"

STATISTIC(NumInputsCopied,
          "Number of hip.winograd_conv inputs copied into a pooled buffer");

namespace mlir {
namespace hip {

#define GEN_PASS_DEF_WINOGRADGUARDINPUTSPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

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
/// a hip.get_pool (when the pass runs after pooling), or an arith.select whose
/// arms are both pool-backed.
bool isPoolBacked(Value value, Block &entry) {
  Value root = viewRoot(value);
  if (auto select = root.getDefiningOp<arith::SelectOp>())
    return isPoolBacked(select.getTrueValue(), entry) &&
           isPoolBacked(select.getFalseValue(), entry);
  if (root.getDefiningOp<GetPoolOp>())
    return true;
  auto alloc = root.getDefiningOp<memref::AllocOp>();
  return alloc && alloc->getBlock() == &entry;
}

bool mayAlias(Value a, Value b) {
  a = viewRoot(a);
  b = viewRoot(b);
  if (a == b)
    return true;
  if (auto select = a.getDefiningOp<arith::SelectOp>())
    return mayAlias(select.getTrueValue(), b) ||
           mayAlias(select.getFalseValue(), b);
  if (auto select = b.getDefiningOp<arith::SelectOp>())
    return mayAlias(a, select.getTrueValue()) ||
           mayAlias(a, select.getFalseValue());
  return false;
}

/// True when an op strictly between \p from and \p to (both in one block,
/// \p from first) may write the buffer rooted at \p root. An op with unknown
/// effects, or a write that names no value, counts as a write, so sharing a
/// copy is only ever skipped, never wrong.
bool mayWriteBetween(Operation *from, Operation *to, Value root) {
  for (Operation *op = from->getNextNode(); op != to; op = op->getNextNode()) {
    if (isMemoryEffectFree(op))
      continue;
    auto effects = dyn_cast<MemoryEffectOpInterface>(op);
    if (!effects)
      return true;
    SmallVector<MemoryEffects::EffectInstance> instances;
    effects.getEffects(instances);
    for (const MemoryEffects::EffectInstance &instance : instances) {
      if (!isa<MemoryEffects::Write>(instance.getEffect()))
        continue;
      Value written = instance.getValue();
      if (!written || mayAlias(written, root))
        return true;
    }
  }
  return false;
}

/// Guarded convs that read one input value and share one pooled copy of it.
struct CopyGroup {
  Value source;
  SmallVector<WinogradConvOp> convs;
};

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

  // Group the convs to copy before rewriting anything. A conv joins the open
  // group of its input value when nothing since that group's last conv may
  // have written the buffer; otherwise it opens a new group. Keying on the
  // conv's input value (not its view root) keeps the copy's shape and
  // contents exactly what each conv reads.
  SmallVector<CopyGroup> groups;
  llvm::DenseMap<Value, size_t> openGroup;
  for (WinogradConvOp op : convs) {
    Value source = op.getInput();
    if (isPoolBacked(source, entry))
      continue;
    auto it = openGroup.find(source);
    if (it != openGroup.end() &&
        !mayWriteBetween(groups[it->second].convs.back(), op,
                         viewRoot(source))) {
      groups[it->second].convs.push_back(op);
      continue;
    }
    openGroup[source] = groups.size();
    groups.push_back({source, {op}});
  }

  for (CopyGroup &group : groups) {
    WinogradConvOp first = group.convs.front();
    Value source = group.source;
    auto sourceType = cast<MemRefType>(source.getType());
    // The lowering passes the aligned pointer only, so the copy has identity
    // layout regardless of the source's.
    auto copyType = MemRefType::get(
        sourceType.getShape(), sourceType.getElementType(),
        MemRefLayoutAttrInterface{}, sourceType.getMemorySpace());
    // All convs are in the entry block, so a copy before the first dominates
    // every later one.
    OpBuilder builder(first);
    Location loc = first.getLoc();
    SmallVector<Value> dynSizes;
    for (int64_t i : llvm::seq<int64_t>(sourceType.getRank()))
      if (sourceType.isDynamicDim(i))
        dynSizes.push_back(memref::DimOp::create(builder, loc, source, i));
    auto alloc = memref::AllocOp::create(builder, loc, copyType, dynSizes);
    memref::CopyOp::create(builder, loc, source, alloc.getResult());
    for (WinogradConvOp op : group.convs)
      op.getInputMutable().set(alloc.getResult());
    builder.setInsertionPointAfter(group.convs.back());
    memref::DeallocOp::create(builder, loc, alloc.getResult());
    ++NumInputsCopied;
    LLVM_DEBUG(llvm::dbgs()
               << "  copied " << sourceType << " input of "
               << group.convs.size()
               << " hip.winograd_conv op(s) into a pooled buffer\n");
  }
}

} // namespace
} // namespace hip
} // namespace mlir
