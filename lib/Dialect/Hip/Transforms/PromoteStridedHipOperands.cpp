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

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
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

// Match the read-only slices of an internal convolution allocation. Restrict
// aliases to the exact view chain and operand roles that this pass understands.
static bool isReadOnlyConvView(Value value, Operation *writer, Block *block) {
  for (OpOperand &use : value.getUses()) {
    Operation *op = use.getOwner();
    if (op->getBlock() != block)
      return false;
    if (op == writer || isa<memref::DimOp, memref::DeallocOp>(op))
      continue;
    if (isa<memref::SubViewOp, memref::ExpandShapeOp>(op)) {
      if (use.getOperandNumber() != 0 ||
          !isReadOnlyConvView(op->getResult(0), writer, block))
        return false;
      continue;
    }
    if (auto copy = dyn_cast<memref::CopyOp>(op)) {
      if (use.getOperandNumber() == 0 && copy.getSource() == value)
        continue;
    }
    if (isa<MulOp, CastOp>(op)) {
      auto dps = cast<DestinationStyleOpInterface>(op);
      if (llvm::is_contained(dps.getDpsInputOperands(), &use))
        continue;
    }
    return false;
  }
  return true;
}

static bool canReuseGdnSlice(Value value, Operation *consumer) {
  if (!isa<MulOp>(consumer))
    return false;
  auto type = dyn_cast<MemRefType>(value.getType());
  if (!type || !type.getElementType().isF16() || type.getRank() != 4 ||
      type.getDimSize(2) != 16 || type.getDimSize(3) != 128)
    return false;
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(type.getStridesAndOffset(strides, offset)) ||
      (offset != 0 && offset != 2048) || strides[1] != 6144 ||
      strides[2] != 128 || strides[3] != 1)
    return false;

  auto expanded = value.getDefiningOp<memref::ExpandShapeOp>();
  auto slice = expanded ? expanded.getSrc().getDefiningOp<memref::SubViewOp>()
                        : memref::SubViewOp{};
  if (!slice)
    return false;
  Value root = slice.getSource();
  auto storage = root.getDefiningOp<memref::AllocOp>();
  if (!storage || storage->getBlock() != consumer->getBlock())
    return false;
  Operation *writer = nullptr;
  for (OpOperand &use : root.getUses()) {
    auto conv = dyn_cast<CausalConvWithStateOp>(use.getOwner());
    if (!conv)
      continue;
    auto dps = cast<DestinationStyleOpInterface>(conv.getOperation());
    if (writer || !llvm::any_of(dps.getDpsInitsMutable(),
                                [&](OpOperand &init) { return &init == &use; }))
      return false;
    writer = use.getOwner();
  }
  return writer && writer->getBlock() == consumer->getBlock() &&
         writer->isBeforeInBlock(consumer) &&
         isReadOnlyConvView(root, writer, consumer->getBlock());
}

#ifdef HIP_EP_BATCH_FUSIONS
// This pattern runs before pool allocation, while distinct buffers
// can still be checked by SSA identity.
static void fuseGdnQk(func::FuncOp function) {
  if (llvm::sys::Process::GetEnv("HIPDNN_EP_GDN_QK_NORM").value_or("1") != "1")
    return;
  SmallVector<CausalConvWithStateOp> convs;
  function.walk([&](CausalConvWithStateOp conv) { convs.push_back(conv); });
  unsigned sequences = 0, slices = 0, scalars = 0, matchesCount = 0;
  for (auto conv : convs) {
    static constexpr llvm::StringLiteral names[] = {
        "memref.copy", "hip.mul",        "hip.reduce_sum", "hip.add",
        "hip.sqrt",    "hip.reciprocal", "hip.mul",        "hip.cast"};
    SmallVector<Operation *, 16> ops;
    SmallVector<Operation *> frees;
    Operation *cursor = conv->getNextNode();
    for (; cursor && ops.size() < 16; cursor = cursor->getNextNode()) {
      if (cursor->getName().getStringRef() == names[ops.size() % 8])
        ops.push_back(cursor);
      else if (isa<memref::DeallocOp>(cursor))
        frees.push_back(cursor);
      else if (!isa<memref::AllocOp, memref::DimOp, memref::SubViewOp,
                    memref::ExpandShapeOp, memref::CollapseShapeOp,
                    arith::ConstantOp>(cursor))
        break;
    }
    if (ops.size() != 16 || !llvm::all_of(ops, [](Operation *op) {
          return op->getNumResults() == 0;
        }))
      continue;
    ++sequences;

    auto qCopy = cast<memref::CopyOp>(ops[0]);
    auto kCopy = cast<memref::CopyOp>(ops[8]);
    auto qView = qCopy.getSource().getDefiningOp<memref::ExpandShapeOp>();
    auto kView = kCopy.getSource().getDefiningOp<memref::ExpandShapeOp>();
    if (!qView || !kView)
      continue;
    auto qSlice = qView.getSrc().getDefiningOp<memref::SubViewOp>();
    auto kSlice = kView.getSrc().getDefiningOp<memref::SubViewOp>();
    if (!qSlice || !kSlice || qSlice.getSource() != kSlice.getSource() ||
        qSlice.getStaticOffsets() != ArrayRef<int64_t>({0, 0, 0}) ||
        kSlice.getStaticOffsets() != ArrayRef<int64_t>({0, 0, 2048}) ||
        !canReuseGdnSlice(qCopy.getSource(), ops[1]) ||
        !canReuseGdnSlice(kCopy.getSource(), ops[9]))
      continue;
    Value source = qSlice.getSource();
    auto sourceType = cast<MemRefType>(source.getType());
    if (!sourceType.getLayout().isIdentity() || sourceType.getRank() != 3 ||
        sourceType.getDimSize(2) != 6144 ||
        !sourceType.getElementType().isF16())
      continue;
    ++slices;

    auto operand = [&](unsigned op, unsigned idx) {
      return ops[op]->getOperand(idx);
    };
    auto destination = [&](unsigned op) {
      return ops[op]->getOperands().back();
    };
    Value epsilon = operand(3, 2);
    auto epsType = dyn_cast<MemRefType>(epsilon.getType());
    if (!epsType || epsType.getRank() != 0 ||
        !epsType.getElementType().isF16() ||
        !epsilon.getDefiningOp<memref::GetGlobalOp>())
      continue;
    ++scalars;
    bool matches = true;
    llvm::SmallPtrSet<Operation *, 16> removed(ops.begin(), ops.end());
    auto localBuffer = [&](Value value, Operation *allowed = nullptr,
                           bool keepViews = false) {
      return value.getDefiningOp<memref::AllocOp>() &&
             llvm::all_of(value.getUsers(), [&](Operation *user) {
               if (keepViews)
                 if (auto view = dyn_cast<memref::CollapseShapeOp>(user))
                   return llvm::all_of(
                       view.getResult().getUsers(),
                       [&](Operation *op) { return removed.contains(op); });
               return removed.contains(user) || user == allowed ||
                      isa<memref::DeallocOp, memref::DimOp>(user);
             });
    };
    for (unsigned off : {0u, 8u}) {
      Value packed = cast<memref::CopyOp>(ops[off]).getTarget();
      Value square = destination(off + 1), sum = destination(off + 2);
      Value shifted = destination(off + 3), root = destination(off + 4);
      Value inverse = destination(off + 5), normalized = destination(off + 6);
      auto flattened =
          operand(off + 7, 1).getDefiningOp<memref::CollapseShapeOp>();
      auto axes =
          ops[off + 2]->getAttrOfType<DenseI64ArrayAttr>("reduced_axes");
      auto dtype = ops[off + 7]->getAttrOfType<IntegerAttr>("to");
      matches &=
          operand(off + 1, 1) == packed && operand(off + 1, 2) == packed &&
          operand(off + 2, 1) == square && operand(off + 3, 1) == sum &&
          operand(off + 3, 2) == epsilon && operand(off + 4, 1) == shifted &&
          operand(off + 5, 1) == root && operand(off + 6, 1) == packed &&
          operand(off + 6, 2) == inverse && flattened &&
          flattened.getSrc() == normalized && axes &&
          axes.asArrayRef() == ArrayRef<int64_t>({3}) && dtype &&
          dtype.getInt() == 1 && localBuffer(packed) &&
          localBuffer(square, nullptr, square == normalized) &&
          localBuffer(sum) && localBuffer(shifted) && localBuffer(root) &&
          localBuffer(inverse) && localBuffer(normalized, nullptr, true);
      if (flattened)
        matches &=
            llvm::all_of(flattened.getResult().getUsers(),
                         [&](Operation *op) { return removed.contains(op); });
    }
    Value q = destination(7), k = destination(15);
    auto shape = [](Value value) {
      auto type = dyn_cast<MemRefType>(value.getType());
      return type && type.getRank() == 3 && type.getDimSize(2) == 2048 &&
             type.getLayout().isIdentity() && type.getElementType().isF32();
    };
    LinearAttentionOp consumer;
    for (auto *user : q.getUsers())
      if (auto attention = dyn_cast<LinearAttentionOp>(user))
        consumer = attention;
    if (!matches || !shape(q) || !shape(k) || q == k || !consumer ||
        consumer.getQuery() != q || consumer.getKey() != k ||
        !localBuffer(q, consumer) || !localBuffer(k, consumer))
      continue;
    ++matchesCount;

    // Allocate both live outputs before dispatch. Keep descriptors and
    // deallocations out of the fallback region; all GPU work moves as a unit.
    OpBuilder b(ops.back());
    b.setInsertionPointAfter(ops.back());
    Location loc = conv.getLoc();
    ModuleOp module = function->getParentOfType<ModuleOp>();
    Type ptr = LLVM::LLVMPointerType::get(b.getContext());
    Type i32 = b.getI32Type(), i64 = b.getI64Type();
    auto lowerPointer = [&](Value value) -> Value {
      auto index =
          memref::ExtractAlignedPointerAsIndexOp::create(b, loc, value);
      auto offset = arith::IndexCastOp::create(b, loc, i64, index);
      return LLVM::IntToPtrOp::create(b, loc, ptr, offset.getResult())
          .getResult();
    };
    auto dimension = [&](Value value, int64_t i) -> Value {
      auto dim = memref::DimOp::create(b, loc, value, i);
      return arith::IndexCastOp::create(b, loc, i64, dim.getResult())
          .getResult();
    };
    auto fn = [&](StringRef name, Type result, ArrayRef<Type> args) {
      auto type = LLVM::LLVMFunctionType::get(result, args);
      if (auto old = module.lookupSymbol<LLVM::LLVMFuncOp>(name))
        return old;
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(module.getBody());
      return LLVM::LLVMFuncOp::create(b, loc, name, type);
    };
    Value ctx = UnrealizedConversionCastOp::create(b, loc, TypeRange{ptr},
                                                   ValueRange{conv.getCtx()})
                    .getResult(0);
    auto streamFn = fn("hipdnn_ep_state_get_stream", ptr, {ptr});
    Value stream =
        LLVM::CallOp::create(b, loc, streamFn, ValueRange{ctx}).getResult();
    auto launch =
        fn("hipdnn_ep_try_gdn_qk", i32, {ptr, ptr, ptr, ptr, ptr, i64, i64});
    Value convPtr = lowerPointer(source), epsPtr = lowerPointer(epsilon);
    Value qPtr = lowerPointer(q), kPtr = lowerPointer(k);
    Value batch = dimension(source, 0), length = dimension(source, 1);
    Value empty = arith::ConstantIntOp::create(b, loc, 0, 64).getResult();
    for (Value output : {q, k}) {
      Value sameBatch = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq,
                                              batch, dimension(output, 0))
                            .getResult();
      Value sameLength = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq,
                                               length, dimension(output, 1))
                             .getResult();
      Value exact =
          arith::AndIOp::create(b, loc, sameBatch, sameLength).getResult();
      batch = arith::SelectOp::create(b, loc, exact, batch, empty).getResult();
    }
    Value status = LLVM::CallOp::create(b, loc, launch,
                                        ValueRange{stream, convPtr, epsPtr,
                                                   qPtr, kPtr, batch, length})
                       .getResult();
    Value zero = arith::ConstantIntOp::create(b, loc, 0, 32).getResult();
    Value fallback =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sle, status, zero)
            .getResult();
    auto branch = scf::IfOp::create(b, loc, fallback, false);
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(&branch.getThenRegion().front());
      Value failed =
          arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, status, zero)
              .getResult();
      auto markError = scf::IfOp::create(b, loc, failed, false);
      b.setInsertionPointToStart(&markError.getThenRegion().front());
      auto signal = fn("hipdnn_ep_state_set_error_flag", i32, {ptr, i32});
      LLVM::CallOp::create(b, loc, signal, ValueRange{ctx, status});
      auto *end = branch.getThenRegion().front().getTerminator();
      for (Operation *op : ops)
        op->moveBefore(end);
    }
    Operation *last = branch;
    for (Operation *op : frees) {
      op->moveAfter(last);
      last = op;
    }
  }
  if (!convs.empty() &&
      llvm::sys::Process::GetEnv("HIPDNN_EP_QK_MATCH_AUDIT").value_or("") ==
          "1")
    llvm::errs() << "[qk-norm] conv=" << convs.size()
                 << " sequence=" << sequences << " slice=" << slices
                 << " epsilon=" << scalars << " matched=" << matchesCount
                 << "\n";
}
#endif

struct PromoteStridedHipOperandsPass
    : public impl::PromoteStridedHipOperandsPassBase<
          PromoteStridedHipOperandsPass> {

  void getDependentDialects(DialectRegistry &registry) const override {
    registry
        .insert<memref::MemRefDialect, scf::SCFDialect, LLVM::LLVMDialect>();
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

  struct SharedPack {
    Value temporary;
    Operation *lastRead;
  };
  llvm::DenseMap<Value, SharedPack> packs;
  const bool reuseGdnPacks =
#ifdef HIP_EP_BATCH_FUSIONS
      llvm::sys::Process::GetEnv("HIPDNN_EP_GDN_REUSE_PACK").value_or("1") ==
      "1";
#else
      false;
#endif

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
      Value source = input->get();
      if (reuseGdnPacks && canReuseGdnSlice(source, consumer)) {
        auto prior = packs.find(source);
        if (prior == packs.end()) {
          packs.try_emplace(source, SharedPack{materializeIdentityLayoutCopy(
                                                   *input, consumer),
                                               consumer});
        } else {
          input->set(prior->second.temporary);
          prior->second.lastRead = consumer;
        }
        continue;
      }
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
  for (auto &entry : packs) {
    auto &pack = entry.second;
    OpBuilder builder(pack.lastRead);
    builder.setInsertionPointAfter(pack.lastRead);
    memref::DeallocOp::create(builder, pack.lastRead->getLoc(), pack.temporary);
  }
#ifdef HIP_EP_BATCH_FUSIONS
  if (reuseGdnPacks)
    fuseGdnQk(funcOp);
#endif
}

} // namespace
} // namespace hip
} // namespace mlir
