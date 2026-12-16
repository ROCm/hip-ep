/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- PromoteStridedHipOperands.cpp - Normalize DPS input layouts --------===//
//
// Materializes an identity-layout temporary for each DPS-input memref operand
// with a non-identity layout (a non-zero offset or non-contiguous strides).
//
// Why this pass exists
// --------------------
// HIP and plugin runtime wrappers commonly receive one bare pointer per memref
// operand (see extractContiguousMemRefPtr in HipToLLVMUtils.h), with no channel
// for the descriptor offset or strides. Passing a non-identity-layout memref
// directly to such a wrapper would address the parent buffer rather than the
// intended logical view.
//
// Rather than grow every wrapper signature and every backing library call
// site to accept (offset, strides[]), we promote upstream: insert a fresh
// identity-layout allocation, copy the source into it, and rewrite the
// consumer's operand. This mirrors upstream linalg::promoteSubViews and
// establishes that DPS-input memrefs have identity layout after this pass.
//
// Ops that read strided inputs
// ----------------------------
// hip.reverse lowers to a strided copy that reads its input through the memref
// descriptor, so its input keeps its layout. Promoting it would add the very
// copy the op exists to avoid.
//
// hip.concat reads each input from one offset-aware pointer, so a contiguous
// view (one flat run with a descriptor offset) is read in place. Each strided
// input still needs a copy before the kernel. The concat kernel launches once
// per 16 non-empty inputs. When those copies plus the kernel launches are at
// least as many as one copy per input, the concat becomes one copy per input
// into its output slot, which is what insert_slice bufferizes to:
//
//   Before:
//     hip.concat(%ctx) ins(%a, %b : memref<64x64x1xf32, strided<[128, 2, 1]>>,
//                          memref<64x64x1xf32, strided<[128, 2, 1],
//                                                      offset: 1>>)
//                      outs(%out : memref<64x64x2xf32>) {axis = 2 : i64}
//   After:
//     %sa = memref.subview %out[0, 0, 0] [64, 64, 1] [1, 1, 1]
//     memref.copy %a, %sa
//     %sb = memref.subview %out[0, 0, 1] [64, 64, 1] [1, 1, 1]
//     memref.copy %b, %sb
//
// DPS-init (output) operands
// --------------------------
// Inits are intentionally left untouched: promoting a write target requires
// copy-back and must preserve any read-before-write semantics. The production
// pipeline normally supplies identity-layout inits through fresh allocations,
// hip.alloc_output, or IdentityLayoutMap at function boundaries. Lowerings
// that extract a bare pointer rely on that independent output-side invariant.
//
// Pipeline placement
// ------------------
// Run between hip-optimize-memrefs and hip-pool-allocs (see Pipelines.cpp).
// PoolAllocs replaces every memref.alloc with a memref.view into the pool
// and erases deallocs whose target is a view, so the new transient buffers
// fold cleanly into the existing pool — no extra hipMalloc per inference.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/BufferUtils.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Process.h"
#include <optional>

#define DEBUG_TYPE "hip-promote-strided-operands"

STATISTIC(NumOperandsPromoted,
          "Number of non-identity-layout DPS inputs promoted");
STATISTIC(NumConcatsSplit,
          "Number of hip.concat ops split into per-input slot copies");

namespace mlir {
namespace hip {

#define GEN_PASS_DEF_PROMOTESTRIDEDHIPOPERANDSPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

/// Returns true iff \p type's layout is non-identity, i.e., the memref has
/// either a non-zero offset or non-contiguous strides. Identity-layout
/// memrefs (no layout attribute, or a strided<> attribute that happens to be
/// canonical) are reported as false.
static bool isNonIdentityMemRef(MemRefType type) {
  return !type.getLayout().isIdentity();
}

/// Builds a memref type with the same shape, element type, and memory space
/// as \p sourceType but with identity layout.
static MemRefType makeIdentityLayoutType(MemRefType sourceType) {
  return MemRefType::get(sourceType.getShape(), sourceType.getElementType(),
                         /*layout=*/MemRefLayoutAttrInterface{},
                         sourceType.getMemorySpace());
}

/// Collects SSA values for each dynamic dimension of \p source (in dim order).
/// Emits memref.dim ops at the current insertion point of \p builder.
static SmallVector<Value> collectDynamicSizes(OpBuilder &builder, Location loc,
                                              Value source, MemRefType type) {
  SmallVector<Value> sizes;
  for (int64_t i : llvm::seq<int64_t>(type.getRank())) {
    if (type.isDynamicDim(i))
      sizes.push_back(memref::DimOp::create(builder, loc, source, i));
  }
  return sizes;
}

/// Materializes an identity-layout copy of \p input immediately before
/// \p consumer and rewrites the operand to use it. Returns the temporary so the
/// caller can place a paired deallocation.
///
/// Resulting IR (alloc + copy only):
///   %tmp = memref.alloc(%dyn0, %dyn1, ...) : memref<...identity...>
///   memref.copy %source, %tmp
///   <consumer rewritten to read %tmp>
static Value materializeIdentityLayoutCopy(OpOperand &input,
                                           Operation *consumer) {
  Value source = input.get();
  auto sourceType = cast<MemRefType>(source.getType());
  MemRefType identityType = makeIdentityLayoutType(sourceType);

  OpBuilder builder(consumer);
  Location loc = consumer->getLoc();

  SmallVector<Value> dynSizes =
      collectDynamicSizes(builder, loc, source, sourceType);

  auto allocOp = memref::AllocOp::create(builder, loc, identityType, dynSizes);
  memref::CopyOp::create(builder, loc, source, allocOp.getResult());

  input.set(allocOp.getResult());

  ++NumOperandsPromoted;
  LLVM_DEBUG(llvm::dbgs() << "  promoted " << sourceType << " -> "
                          << identityType << " before " << consumer->getName()
                          << "\n");

  return allocOp.getResult();
}

/// One flat run of elements: identity layout, or static strides that differ
/// from identity only by the descriptor offset.
static bool isContiguousView(MemRefType type) {
  if (type.getLayout().isIdentity())
    return true;
  SmallVector<int64_t> strides;
  int64_t offset;
  return type.hasStaticShape() &&
         succeeded(type.getStridesAndOffset(strides, offset)) &&
         isContiguousRowMajor(type.getShape(), strides);
}

/// Rewrites \p concat to one memref.copy per input into its output slot when
/// promoting its strided inputs would launch at least as many copies.
static bool splitStridedConcat(ConcatOp concat) {
  auto outputType = dyn_cast<MemRefType>(concat.getOutput().getType());
  if (!outputType || !outputType.hasStaticShape() || concat->getNumResults())
    return false;
  const int64_t axis = concat.getAxis();
  int64_t strided = llvm::count_if(concat.getInputs(), [](Value input) {
    return !isContiguousView(cast<MemRefType>(input.getType()));
  });
  int64_t inputs = concat.getInputs().size();
  // hip_concat launches once per 16 inputs with a non-zero width (its
  // CC_MAX_INPUTS window), so a promoted concat pays one launch per window.
  constexpr int64_t kInputsPerLaunch = 16;
  int64_t nonEmpty = llvm::count_if(concat.getInputs(), [axis](Value input) {
    return cast<MemRefType>(input.getType()).getDimSize(axis) != 0;
  });
  int64_t launches = std::max<int64_t>(1, (nonEmpty + kInputsPerLaunch - 1) /
                                              kInputsPerLaunch);
  if (strided == 0 || strided + launches < inputs)
    return false;
  if (!llvm::all_of(concat.getInputs(), [](Value input) {
        return cast<MemRefType>(input.getType()).hasStaticShape();
      }))
    return false;

  OpBuilder builder(concat);
  Location loc = concat.getLoc();
  int64_t rank = outputType.getRank();
  int64_t start = 0;
  for (Value input : concat.getInputs()) {
    auto inputType = cast<MemRefType>(input.getType());
    SmallVector<OpFoldResult> offsets(rank, builder.getIndexAttr(0));
    SmallVector<OpFoldResult> sizes, strides(rank, builder.getIndexAttr(1));
    for (int64_t extent : inputType.getShape())
      sizes.push_back(builder.getIndexAttr(extent));
    offsets[axis] = builder.getIndexAttr(start);
    Value slot = memref::SubViewOp::create(builder, loc, concat.getOutput(),
                                           offsets, sizes, strides);
    memref::CopyOp::create(builder, loc, input, slot);
    start += inputType.getDimSize(axis);
  }
  concat.erase();
  ++NumConcatsSplit;
  return true;
}

#ifdef HIP_EP_BATCH_FUSIONS
// Run before pooling, while allocations and their users still have SSA
// identity.
static bool isDestinationWrite(OpOperand &use) {
  auto dps = dyn_cast<DestinationStyleOpInterface>(use.getOwner());
  return dps && llvm::any_of(dps.getDpsInitsMutable(),
                             [&](OpOperand &init) { return &init == &use; });
}

static Operation *writerBefore(Value value, Operation *anchor) {
  Operation *writer = nullptr;
  for (OpOperand &use : value.getUses()) {
    Operation *owner = use.getOwner();
    if (owner->getBlock() != anchor->getBlock() || owner == anchor ||
        !owner->isBeforeInBlock(anchor) || !isDestinationWrite(use))
      continue;
    if (!writer || writer->isBeforeInBlock(owner))
      writer = owner;
  }
  return writer;
}

// The fused path omits two FP32 stores. Reject aliases established before
// the chain, and require a full overwrite before another use of either slot.
static bool hasOnlyReader(Value value, Operation *writer, Operation *reader) {
  Operation *next = nullptr;
  unsigned reads = 0;
  for (OpOperand &use : value.getUses()) {
    Operation *owner = use.getOwner();
    if (owner->getBlock() != writer->getBlock())
      return false;
    if (owner == writer)
      continue;
    if (owner->isBeforeInBlock(writer)) {
      if (!isa<CastOp, RmsNormOp, memref::DimOp>(owner))
        return false;
      continue;
    }
    if (owner == reader) {
      ++reads;
      continue;
    }
    if (!reader->isBeforeInBlock(owner))
      return false;
    if (!next || owner->isBeforeInBlock(next))
      next = owner;
  }
  if (reads != 1)
    return false;
  if (!next || isa<memref::DeallocOp>(next))
    return true;
  if (!isa<CastOp, RmsNormOp>(next))
    return false;
  for (OpOperand &operand : next->getOpOperands())
    if (operand.get() == value && !isDestinationWrite(operand))
      return false;
  return true;
}

// Restrict the optional path to the validated prefill window. Shorter
// sequences and larger grids keep the original operations.
static Value batchPrefillShape(OpBuilder &b, Location loc, Value batch,
                               Value length) {
  auto bound = [&](arith::CmpIPredicate pred, Value v, int64_t n) {
    Value c =
        arith::ConstantOp::create(b, loc, b.getIntegerAttr(v.getType(), n));
    return arith::CmpIOp::create(b, loc, pred, v, c).getResult();
  };
  auto both = [&](Value x, Value y) {
    return arith::AndIOp::create(b, loc, x, y).getResult();
  };
  using P = arith::CmpIPredicate;
  Value valid = both(bound(P::sgt, batch, 0), bound(P::sle, batch, 16));
  valid = both(valid,
               both(bound(P::sge, length, 4096), bound(P::sle, length, 8192)));
  Value rows = arith::MulIOp::create(b, loc, batch, length);
  return both(valid, bound(P::sle, rows, 65536));
}

static bool denseShape(Value value, ArrayRef<int64_t> shape, bool half) {
  auto type = dyn_cast<MemRefType>(value.getType());
  return type && type.getShape() == shape && type.getLayout().isIdentity() &&
         (half ? type.getElementType().isF16() : type.getElementType().isF32());
}

// Match all lifetimes before moving any writers into fallback regions. A
// single pair of float slots can serve both residual boundaries of a layer.
struct ResidualRmsChain {
  AddOp add;
  CastOp widen;
  RmsNormOp rms;
  CastOp narrow;
};

static std::optional<ResidualRmsChain> matchResidualRms(CastOp narrow) {
  constexpr int64_t d = ShapedType::kDynamic;
  if (narrow.getTo() != 10 ||
      !denseShape(narrow.getInput(), {d, d, 1024}, false))
    return std::nullopt;
  auto decline = [](StringRef reason) -> std::optional<ResidualRmsChain> {
    if (llvm::sys::Process::GetEnv("HIPDNN_EP_RESIDUAL_RMS_AUDIT")
            .value_or("") == "1")
      llvm::errs() << "[residual-rms] decline=" << reason << "\n";
    return std::nullopt;
  };
  auto rms =
      dyn_cast_or_null<RmsNormOp>(writerBefore(narrow.getInput(), narrow));
  if (!rms || rms.getAxis() != -1 || rms.getStashType() != 1 ||
      rms.getEpsilonAttr().getValueAsDouble() != double(1.e-6f))
    return decline("norm-producer");
  auto widen = dyn_cast_or_null<CastOp>(writerBefore(rms.getInput(), rms));
  auto add =
      widen ? dyn_cast_or_null<AddOp>(writerBefore(widen.getInput(), widen))
            : AddOp{};
  if (!add || widen.getTo() != 1 || add.getCtx() != narrow.getCtx() ||
      widen.getCtx() != narrow.getCtx() || rms.getCtx() != narrow.getCtx() ||
      !denseShape(rms.getScale(), {1024}, false) ||
      !denseShape(rms.getInput(), {d, d, 1024}, false) ||
      !denseShape(narrow.getInput(), {d, d, 1024}, false))
    return decline("operand-shape");
  // Pure allocations between these operations are allowed. The lowered
  // writes are moved as a unit, so no other consumer can cross a write.
  for (Operation *op = add->getNextNode(); op && op != narrow;
       op = op->getNextNode())
    if (op != widen.getOperation() && op != rms.getOperation() &&
        !isa<memref::AllocOp>(op))
      return decline("intervening-operation");
  for (Value val :
       {add.getLhs(), add.getRhs(), widen.getInput(), narrow.getOutput()})
    if (!denseShape(val, {d, d, 1024}, true))
      return decline("half-shape");
  for (Value v : {rms.getInput(), narrow.getInput()})
    if (!v.getDefiningOp<memref::AllocOp>())
      return decline("float-root");
  if (widen.getInput() == narrow.getOutput() ||
      !widen.getInput().getDefiningOp<memref::AllocOp>() ||
      !narrow.getOutput().getDefiningOp<memref::AllocOp>() ||
      rms.getInput() == narrow.getInput() ||
      !hasOnlyReader(rms.getInput(), widen, rms) ||
      !hasOnlyReader(narrow.getInput(), rms, narrow))
    return decline("reader-lifetime");
  return ResidualRmsChain{add, widen, rms, narrow};
}

static void lowerResidualRms(ResidualRmsChain chain) {
  auto [add, widen, rms, narrow] = chain;
  OpBuilder b(narrow);
  Location loc = narrow.getLoc();
  auto i32 = b.getI32Type(), i64 = b.getI64Type();
  auto ptr = LLVM::LLVMPointerType::get(b.getContext());
  auto integer = [&](int64_t n, unsigned bits) {
    return arith::ConstantIntOp::create(b, loc, n, bits).getResult();
  };
  auto dim = [&](Value v, int64_t axis) {
    return arith::IndexCastOp::create(b, loc, i64,
                                      memref::DimOp::create(b, loc, v, axis))
        .getResult();
  };
  auto eq = [&](Value a, Value c) {
    return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, a, c)
        .getResult();
  };
  auto both = [&](Value a, Value c) {
    return arith::AndIOp::create(b, loc, a, c).getResult();
  };
  auto symbol = [&](StringRef name, Type result, ArrayRef<Type> args) {
    auto module = narrow->getParentOfType<ModuleOp>();
    if (auto old = module.lookupSymbol<LLVM::LLVMFuncOp>(name))
      return old;
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(module.getBody());
    return LLVM::LLVMFuncOp::create(b, loc, name,
                                    LLVM::LLVMFunctionType::get(result, args));
  };
  auto address = [&](Value value) {
    Value index = memref::ExtractAlignedPointerAsIndexOp::create(b, loc, value);
    Value number = arith::IndexCastOp::create(b, loc, i64, index).getResult();
    return LLVM::IntToPtrOp::create(b, loc, ptr, number).getResult();
  };
  Value residual = widen.getInput(), result = narrow.getOutput();
  Value batch = dim(residual, 0), length = dim(residual, 1);
  Value hit = batchPrefillShape(b, loc, batch, length);
  for (Value value :
       {add.getLhs(), add.getRhs(), rms.getInput(), narrow.getInput(), result})
    hit = both(hit, both(eq(dim(value, 0), batch), eq(dim(value, 1), length)));
  auto launch = scf::IfOp::create(b, loc, TypeRange{i32}, hit, true);
  b.setInsertionPointToStart(&launch.getThenRegion().front());
  Value ctx = UnrealizedConversionCastOp::create(b, loc, TypeRange{ptr},
                                                 ValueRange{narrow.getCtx()})
                  .getResult(0);
  Value stream = LLVM::CallOp::create(
                     b, loc, symbol("hipdnn_ep_state_get_stream", ptr, {ptr}),
                     ValueRange{ctx})
                     .getResult();
  auto fn = symbol("hipdnn_ep_residual_rms_dual_f16", i32,
                   {ptr, ptr, ptr, ptr, ptr, ptr, i64});
  Value status =
      LLVM::CallOp::create(
          b, loc, fn,
          ValueRange{stream, address(add.getLhs()), address(add.getRhs()),
                     address(rms.getScale()), address(residual),
                     address(result),
                     arith::MulIOp::create(b, loc, batch, length).getResult()})
          .getResult();
  Value failure = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt,
                                        status, integer(0, 32));
  auto error = scf::IfOp::create(b, loc, failure, false);
  b.setInsertionPoint(error.getThenRegion().front().getTerminator());
  auto signal = symbol("hipdnn_ep_state_set_error_flag", i32, {ptr, i32});
  LLVM::CallOp::create(b, loc, signal, ValueRange{ctx, status});
  b.setInsertionPointAfter(error);
  scf::YieldOp::create(b, loc, status);
  b.setInsertionPointToStart(&launch.getElseRegion().front());
  scf::YieldOp::create(b, loc, integer(1, 32));
  b.setInsertionPointAfter(launch);
  auto old =
      scf::IfOp::create(b, loc, eq(launch.getResult(0), integer(1, 32)), false);
  Operation *end = old.getThenRegion().front().getTerminator();
  // Keep all allocations in the enclosing block. In decode they still
  // participate in the established pool rather than allocating per layer.
  for (Operation *op : {add.getOperation(), widen.getOperation(),
                        rms.getOperation(), narrow.getOperation()})
    op->moveBefore(end);
}

static void fuseResidualRms(func::FuncOp func) {
  SmallVector<ResidualRmsChain> matched;
  func.walk([&](CastOp op) {
    if (auto chain = matchResidualRms(op))
      matched.push_back(*chain);
  });
  for (const auto &chain : matched)
    lowerResidualRms(chain);
  if (llvm::sys::Process::GetEnv("HIPDNN_EP_RESIDUAL_RMS_AUDIT").value_or("") ==
      "1")
    llvm::errs() << "[residual-rms] matched=" << matched.size() << "\n";
}
#endif

struct PromoteStridedHipOperandsPass
    : public impl::PromoteStridedHipOperandsPassBase<
          PromoteStridedHipOperandsPass> {

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<memref::MemRefDialect, scf::SCFDialect, LLVM::LLVMDialect,
                    arith::ArithDialect>();
  }

  void runOnOperation() override;
};

void PromoteStridedHipOperandsPass::runOnOperation() {
  func::FuncOp funcOp = getOperation();
  if (funcOp.empty())
    return;

  // Collect candidate consumers first so that rewriting (which inserts new
  // ops) does not invalidate the walk.
  SmallVector<DestinationStyleOpInterface> consumers;
  funcOp.walk(
      [&](DestinationStyleOpInterface dpsOp) { consumers.push_back(dpsOp); });

  for (DestinationStyleOpInterface dpsOp : consumers) {
    Operation *consumer = dpsOp.getOperation();
    if (isa<ReverseOp>(consumer))
      continue;
    auto concat = dyn_cast<ConcatOp>(consumer);
    if (concat && splitStridedConcat(concat))
      continue;
    SmallVector<Value> temporaries;
    for (OpOperand *input : dpsOp.getDpsInputOperands()) {
      auto type = dyn_cast<MemRefType>(input->get().getType());
      if (!type || !isNonIdentityMemRef(type))
        continue;
      if (concat && isContiguousView(type))
        continue;
      // The Winograd conv reads its residual through pointer + offset, so a
      // contiguous view (a packed concat slot) needs no copy. Matched by
      // operand position: in conv(x) + x the input is the same value, and the
      // input is read from the aligned pointer alone.
      if (auto wg = dyn_cast<WinogradConvOp>(consumer);
          wg && wg.getResidual() && input == &wg.getResidualMutable()[0] &&
          isContiguousView(type))
        continue;
      temporaries.push_back(materializeIdentityLayoutCopy(*input, consumer));
    }

    // Emit deallocs in the same order as the allocations (TA, TB, ...).
    // Without anchoring, repeated `setInsertionPointAfter(consumer)` would
    // push each new dealloc directly after the consumer, reversing the
    // sequence.  Advancing the anchor preserves source order and makes the
    // IR easier to read in tests / dumps.
    Operation *anchor = consumer;
    OpBuilder builder(consumer);
    for (Value temporary : temporaries) {
      builder.setInsertionPointAfter(anchor);
      anchor =
          memref::DeallocOp::create(builder, consumer->getLoc(), temporary);
    }
  }
#ifdef HIP_EP_BATCH_FUSIONS
  if (llvm::sys::Process::GetEnv("HIPDNN_EP_RESIDUAL_RMS_DUAL").value_or("") ==
      "1")
    fuseResidualRms(funcOp);
#endif
}

} // namespace
} // namespace hip
} // namespace mlir
