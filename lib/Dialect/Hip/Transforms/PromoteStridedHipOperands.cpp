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
// The upper bounds keep all element offsets and grid dimensions representable.
// Apply the same domain to producers, layout changes and consumers.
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

static void fuseBatchSwiGLU(func::FuncOp func) {
  bool vectorize =
      llvm::sys::Process::GetEnv("HIPDNN_EP_BATCH_SWIGLU").value_or("") == "1";
  if (!vectorize)
    return;
  SmallVector<Operation *> list;
  auto named = [](Operation *op, StringRef s) {
    return op && op->getName().getStringRef() == s;
  };
  auto next = [](Operation *op, bool forward) {
    do {
      op = forward ? op->getNextNode() : op->getPrevNode();
    } while (op && isa<memref::AllocOp>(op));
    return op;
  };
  func.walk([&](Operation *o) {
    if (!named(o, "hip.swish") || o->getNumOperands() != 3)
      return;
    auto t = dyn_cast<MemRefType>(o->getOperand(1).getType());
    if (t && t.getRank() == 3 && t.getDimSize(2) > 0 &&
        t.getElementType().isF16())
      list.push_back(o);
  });
  for (Operation *sw : list) {
    Operation *gate = next(sw, false), *up = next(sw, true);
    if (!named(gate, "hip.matmul") || !named(up, "hip.matmul"))
      continue;
    Operation *mul = next(up, true);
    if (!named(mul, "hip.mul"))
      continue;
    Operation *down = next(mul, true);
    if (!named(down, "hip.matmul"))
      continue;
    if (gate->getNumOperands() != 4 || up->getNumOperands() != 4 ||
        mul->getNumOperands() != 4 || down->getNumOperands() != 4)
      continue;
    Value x = gate->getOperand(1), g = gate->getOperand(3),
          u = sw->getOperand(2), y = mul->getOperand(3);
    constexpr int64_t d = ShapedType::kDynamic;
    auto inputType = dyn_cast<MemRefType>(x.getType());
    auto gateType = dyn_cast<MemRefType>(g.getType());
    if (!inputType || !gateType || inputType.getRank() != 3 ||
        gateType.getRank() != 3)
      continue;
    int64_t hidden = inputType.getDimSize(2), width = gateType.getDimSize(2);
    if (hidden <= 0 || width <= 0 || width > 32760 || width % 8)
      continue;
    if (!denseShape(x, {d, d, hidden}, true) ||
        !denseShape(g, {d, d, width}, true) ||
        !denseShape(u, {d, d, width}, true) ||
        !denseShape(y, {d, d, width}, true) ||
        !denseShape(gate->getOperand(2), {hidden, width}, true) ||
        !denseShape(up->getOperand(2), {hidden, width}, true) ||
        !denseShape(down->getOperand(2), {width, hidden}, true) ||
        sw->getOperand(1) != g || up->getOperand(1) != x ||
        up->getOperand(3) != g || mul->getOperand(1) != u ||
        mul->getOperand(2) != g || down->getOperand(1) != y ||
        down->getOperand(3) != x || g == u || g == y || u == y)
      continue;
    if (x == g || x == u || x == y)
      continue;
    // The vector kernel implements the default sigmoid scale only.
    bool safe = true;
    for (auto key : {"alpha", "input_scale"}) {
      auto attr = sw->getAttrOfType<FloatAttr>(key);
      if (sw->hasAttr(key) && (!attr || attr.getValueAsDouble() != 1.0))
        safe = false;
    }
    for (Operation *op : {sw, up, mul, down})
      if (op->getOperand(0) != gate->getOperand(0))
        safe = false;
    for (Value v : {g, u, y}) {
      auto a = v.getDefiningOp<memref::AllocOp>();
      if (!a || a->getBlock() != gate->getBlock()) {
        safe = false;
        break;
      }
      for (Value size : a.getDynamicSizes()) {
        auto *def = size.getDefiningOp();
        if (def && def->getBlock() == gate->getBlock() &&
            !def->isBeforeInBlock(gate))
          safe = false;
      }
      for (Operation *r : v.getUsers()) {
        if (r == gate || r == sw || r == up || r == mul || r == down ||
            isa<memref::DeallocOp, memref::DimOp>(r))
          continue;
        Operation *ancestor = r;
        while (ancestor && ancestor->getBlock() != gate->getBlock())
          ancestor = ancestor->getParentOp();
        if (ancestor && ancestor->isBeforeInBlock(gate)) {
          // Do not let a view or an unknown call carry a live alias beyond
          // the rewrite. Earlier direct arithmetic uses are non-escaping.
          if (!named(r, "hip.matmul") && !named(r, "hip.swish") &&
              !named(r, "hip.mul"))
            safe = false;
          continue;
        }
        if (r->getBlock() != down->getBlock() ||
            (!r->isBeforeInBlock(gate) && !down->isBeforeInBlock(r)) ||
            (!named(r, "hip.matmul") && !named(r, "hip.swish") &&
             !named(r, "hip.mul")))
          safe = false;
      }
    }
    // The fused branch exchanges two temporary destinations. Their old
    // contents must be dead until an unconditional full overwrite. In
    // particular, a later matmul may read a buffer instead of defining it.
    auto deadAfterProduct = [&](Value buffer) {
      Operation *first = nullptr;
      for (Operation *use : buffer.getUsers()) {
        if (isa<memref::DimOp, memref::DeallocOp>(use))
          continue;
        if (use->getBlock() != down->getBlock()) {
          auto *ancestor = down->getBlock()->findAncestorOpInBlock(*use);
          if (!ancestor || !ancestor->isBeforeInBlock(gate))
            return false;
          continue;
        }
        if (down->isBeforeInBlock(use) &&
            (!first || use->isBeforeInBlock(first)))
          first = use;
      }
      if (!first)
        return true;
      if (!named(first, "hip.matmul") && !named(first, "hip.swish") &&
          !named(first, "hip.mul"))
        return false;
      if (first->getNumOperands() < 3 ||
          first->getOperand(0) != gate->getOperand(0) ||
          first->getOperand(first->getNumOperands() - 1) != buffer)
        return false;
      for (Value operand : first->getOperands().drop_back())
        if (operand == buffer)
          return false;
      return true;
    };
    if (!safe || !deadAfterProduct(g) || !deadAfterProduct(u))
      continue;
    for (Value v : {u, y})
      if (gate->isBeforeInBlock(v.getDefiningOp()))
        v.getDefiningOp()->moveBefore(gate);
    OpBuilder b(gate);
    Location loc = gate->getLoc();
    auto i32 = b.getI32Type(), i64 = b.getI64Type();
    auto ptr = LLVM::LLVMPointerType::get(b.getContext());
    auto c = [&](int64_t v, int bits = 64) {
      return arith::ConstantIntOp::create(b, loc, v, bits).getResult();
    };
    auto dim = [&](Value v, int n) {
      return arith::IndexCastOp::create(b, loc, i64,
                                        memref::DimOp::create(b, loc, v, n))
          .getResult();
    };
    auto eq = [&](Value a, Value z) {
      return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, a, z)
          .getResult();
    };
    auto address = [&](Value v) {
      Value i = memref::ExtractAlignedPointerAsIndexOp::create(b, loc, v);
      return LLVM::IntToPtrOp::create(
                 b, loc, ptr,
                 arith::IndexCastOp::create(b, loc, i64, i).getResult())
          .getResult();
    };
    auto fn = [&](StringRef name, Type result, ArrayRef<Type> args) {
      auto module = gate->getParentOfType<ModuleOp>();
      if (auto old = module.lookupSymbol<LLVM::LLVMFuncOp>(name))
        return old;
      OpBuilder::InsertionGuard save(b);
      b.setInsertionPointToStart(module.getBody());
      return LLVM::LLVMFuncOp::create(
          b, loc, name, LLVM::LLVMFunctionType::get(result, args));
    };
    Value len = dim(x, 1);
    Value ok = batchPrefillShape(b, loc, dim(x, 0), len);
    for (Value v : {g, u, y}) {
      ok = arith::AndIOp::create(b, loc, ok, eq(dim(v, 0), dim(x, 0)));
      ok = arith::AndIOp::create(b, loc, ok, eq(dim(v, 1), len));
    }
    auto emit = [&]() {
      Value ctx = UnrealizedConversionCastOp::create(
                      b, loc, TypeRange{ptr}, ValueRange{gate->getOperand(0)})
                      .getResult(0);
      Value stream = LLVM::CallOp::create(
                         b, loc, fn("hipdnn_ep_state_get_stream", ptr, {ptr}),
                         ValueRange{ctx})
                         .getResult();
      auto kernel =
          fn("hipdnn_ep_batch_swiglu", i32, {ptr, ptr, ptr, ptr, i64});
      Value status =
          LLVM::CallOp::create(
              b, loc, kernel,
              ValueRange{
                  stream, address(g), address(u), address(y),
                  arith::MulIOp::create(
                      b, loc,
                      arith::MulIOp::create(b, loc, dim(x, 0), len).getResult(),
                      c(width))
                      .getResult()})
              .getResult();
      Value failed = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt,
                                           status, c(0, 32));
      auto error = scf::IfOp::create(b, loc, failed, false);
      b.setInsertionPoint(error.getThenRegion().front().getTerminator());
      LLVM::CallOp::create(
          b, loc, fn("hipdnn_ep_state_set_error_flag", i32, {ptr, i32}),
          ValueRange{ctx, status});
      b.setInsertionPointAfter(error);
    };
    b.setInsertionPoint(sw);
    auto select = scf::IfOp::create(b, loc, ok, true);
    b.setInsertionPoint(select.getThenRegion().front().getTerminator());
    auto *other = b.clone(*up);
    other->setOperand(3, u);
    emit();
    for (Operation *o : {sw, up, mul})
      o->moveBefore(select.getElseRegion().front().getTerminator());
  }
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
  fuseBatchSwiGLU(funcOp);
#endif
}

} // namespace
} // namespace hip
} // namespace mlir
