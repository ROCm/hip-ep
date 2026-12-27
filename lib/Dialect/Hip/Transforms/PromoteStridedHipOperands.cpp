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
// hip.gated_delta_net reads f16 decay and beta from offset pointers and one
// shared token stride. When both are f16 views that slice only the last axis
// of contiguous buffers of the same width (e.g. the halves of one
// [B, L, 2*Hv] projection), they are read in place.
//
// hip.ssm_scan reads x, B and C through their sequence and token strides, so
// those columns of one packed row are read in place.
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

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "llvm/ADT/Statistic.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "hip-promote-strided-operands"

STATISTIC(NumOperandsPromoted,
          "Number of non-identity-layout DPS inputs promoted");
STATISTIC(NumConcatsSplit,
          "Number of hip.concat ops split into per-input slot copies");
STATISTIC(NumOperandsInPlace,
          "Number of promoted DPS inputs read in place when dense at runtime");

namespace mlir {
namespace hip {

#define GEN_PASS_DEF_PROMOTESTRIDEDHIPOPERANDSPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

/// Runtime wrappers may issue 16-byte vector loads on inputs that otherwise
/// always come from pool slots aligned at least this far.
constexpr int64_t kInPlaceAlignmentBytes = 16;

/// Returns true iff \p type's layout is non-identity, i.e., the memref has
/// either a non-zero offset or non-contiguous strides. Identity-layout
/// memrefs (no layout attribute, or a strided<> attribute that happens to be
/// canonical) are reported as false.
static bool isNonIdentityMemRef(MemRefType type) {
  return !type.getLayout().isIdentity();
}

/// hip.ssm_scan reads x, B and C through their sequence and token strides
/// (Mamba-2's xBC columns of one packed row), its heads and their values dense
/// within a token: such an operand needs no copy.
static bool isTokenStridedScanOperand(SsmScanOp scan, OpOperand &input,
                                      MemRefType type) {
  if (input.get() != scan.getX() && input.get() != scan.getB() &&
      input.get() != scan.getC())
    return false;
  SmallVector<int64_t> strides;
  int64_t offset = 0;
  if (type.getRank() != 4 || type.isDynamicDim(3) ||
      failed(type.getStridesAndOffset(strides, offset)))
    return false;
  return strides[3] == 1 && strides[2] == type.getDimSize(3);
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

/// False when the static layout already proves that some dimension of extent
/// other than 1 is not packed. A dynamic extent may be 1 at runtime, so it
/// neither constrains its own stride nor lets the expected outer stride be
/// known.
static bool mayBeDenseAtRuntime(MemRefType type) {
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(type.getStridesAndOffset(strides, offset)))
    return false;
  std::optional<int64_t> expected = 1;
  for (int64_t i = type.getRank() - 1; i >= 0; --i) {
    int64_t size = type.getDimSize(i);
    if (size == 1)
      continue;
    if (ShapedType::isDynamic(size)) {
      expected.reset();
      continue;
    }
    if (expected && !ShapedType::isDynamic(strides[i]) &&
        strides[i] != *expected)
      return false;
    if (expected)
      *expected *= size;
  }
  return true;
}

/// Follows view-like ops (subview, reinterpret_cast, contiguous_alias, etc.)
/// to the underlying buffer value.
static Value viewRoot(Value value) {
  while (auto view = value.getDefiningOp<ViewLikeOpInterface>())
    value = view.getViewSource();
  return value;
}

/// True when \p root is a buffer whose origin is known: a local allocation, a
/// graph output, a global, or an argument of the enclosing function. Anything
/// else (a region result, an iteration argument) may forward another buffer.
static bool hasKnownOrigin(Value root) {
  if (auto arg = dyn_cast<BlockArgument>(root))
    return isa<func::FuncOp>(arg.getOwner()->getParentOp());
  return isa<memref::AllocOp, memref::GetGlobalOp, AllocOutputOp>(
      root.getDefiningOp());
}

/// True only when \p a and \p b are proven to be different buffers: one is a
/// local memref.alloc and the other is a different buffer of known origin.
/// Two function arguments, or an argument and a hip.alloc_output, are not
/// proven different: the caller may bind both to one buffer, as it does for a
/// shared past/present KV cache.
static bool areDistinctBuffers(Value a, Value b) {
  a = viewRoot(a);
  b = viewRoot(b);
  if (auto select = a.getDefiningOp<arith::SelectOp>())
    return areDistinctBuffers(select.getTrueValue(), b) &&
           areDistinctBuffers(select.getFalseValue(), b);
  if (auto select = b.getDefiningOp<arith::SelectOp>())
    return areDistinctBuffers(a, select.getTrueValue()) &&
           areDistinctBuffers(a, select.getFalseValue());
  if (a == b || !hasKnownOrigin(a) || !hasKnownOrigin(b))
    return false;
  return a.getDefiningOp<memref::AllocOp>() ||
         b.getDefiningOp<memref::AllocOp>();
}

/// Reading the source in place is only sound when the consumer cannot write or
/// free it. An op without declared effects, or with a non-read effect that
/// names no value or a buffer not proven distinct from \p value, is assumed to.
static bool consumerOnlyReads(Operation *consumer, Value value) {
  auto effects = dyn_cast<MemoryEffectOpInterface>(consumer);
  if (!effects)
    return false;
  SmallVector<MemoryEffects::EffectInstance> instances;
  effects.getEffects(instances);
  return llvm::all_of(instances, [&](const MemoryEffects::EffectInstance &e) {
    return isa<MemoryEffects::Read>(e.getEffect()) ||
           (e.getValue() && areDistinctBuffers(e.getValue(), value));
  });
}

/// True for the input of a guarded hip.winograd_conv that no local allocation
/// backs. hip-winograd-guard-inputs would copy the in-place view into a pooled
/// buffer, so the promoted copy, which is pooled, is the cheaper choice.
static bool needsPooledCopy(Operation *consumer, OpOperand &input) {
  auto conv = dyn_cast<WinogradConvOp>(consumer);
  return conv && conv.getInputGuardBytes() > 0 &&
         &input == &conv.getInputMutable() &&
         !viewRoot(input.get()).getDefiningOp<memref::AllocOp>();
}

/// Materializes an identity-layout copy of \p input immediately before
/// \p consumer and rewrites the operand to use it. Returns the temporary so the
/// caller can place a paired deallocation.
///
/// Resulting IR when the layout is statically never dense:
///   %tmp = memref.alloc(%dyn0, %dyn1, ...) : memref<...identity...>
///   memref.copy %source, %tmp
///   <consumer rewritten to read %tmp>
///
/// A floating-point view that may be dense at runtime (a slice whose strided
/// outer extents are 1) is copied only when it is not, so the consumer reads
/// the source in place on the dense path. This also requires that the consumer
/// cannot write the source (consumerOnlyReads):
///   %tmp = memref.alloc(...)
///   %dense = hip.is_contiguous %source
///   scf.if (!%dense) { memref.copy %source, %tmp }
///   %alias = hip.contiguous_alias %source
///   %in = arith.select %dense, %alias, %tmp
///   <consumer rewritten to read %in>
/// Both arms stay live through the consumer for pool planning: the alias is
/// view-like and arith.select carries a view-flow model.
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
  Value promoted = allocOp.getResult();
  if (isa<FloatType>(sourceType.getElementType()) &&
      mayBeDenseAtRuntime(sourceType) && consumerOnlyReads(consumer, source) &&
      !needsPooledCopy(consumer, input)) {
    Value dense =
        IsContiguousOp::create(builder, loc, source, kInPlaceAlignmentBytes);
    Value strided = arith::XOrIOp::create(
        builder, loc, dense, arith::ConstantIntOp::create(builder, loc, 1, 1));
    auto ifOp = scf::IfOp::create(builder, loc, strided);
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(ifOp.thenBlock());
    memref::CopyOp::create(builder, loc, source, promoted);
    builder.setInsertionPoint(consumer);
    Value alias = ContiguousAliasOp::create(builder, loc, identityType, source);
    promoted = arith::SelectOp::create(builder, loc, dense, alias, promoted);
    ++NumOperandsInPlace;
  } else {
    memref::CopyOp::create(builder, loc, source, promoted);
  }

  input.set(promoted);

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

/// True if \p size is the full extent of dimension \p dim of \p source.
static bool isFullExtent(OpFoldResult size, Value source, int64_t dim) {
  auto sourceType = cast<MemRefType>(source.getType());
  if (std::optional<int64_t> extent = getConstantIntValue(size))
    return !sourceType.isDynamicDim(dim) &&
           *extent == sourceType.getDimSize(dim);
  auto value = llvm::dyn_cast_if_present<Value>(size);
  if (!value)
    return false;
  if (auto dimOp = value.getDefiningOp<memref::DimOp>())
    return dimOp.getSource() == source && dimOp.getConstantIndex() == dim;
  // The size the buffer was allocated with. Only dynamic dimensions have an
  // alloc operand.
  if (auto alloc = source.getDefiningOp<memref::AllocOp>())
    return sourceType.isDynamicDim(dim) &&
           alloc.getDynamicSizes()[sourceType.getDynamicDimIndex(dim)] == value;
  return false;
}

/// The width of the identity-layout buffer whose last axis \p gate slices
/// with unit strides, or 0. Element (token, head) of such an f16 view sits at
/// offset + token * width + head for the packed token index.
static int64_t gateViewWidth(Value gate) {
  auto subview = gate.getDefiningOp<memref::SubViewOp>();
  if (!subview || !subview.getType().getElementType().isF16() ||
      !subview.getSourceType().getLayout().isIdentity() ||
      subview.getSourceType().getRank() != subview.getType().getRank() ||
      !subview.hasUnitStride())
    return 0;
  const int64_t last = subview.getType().getRank() - 1;
  SmallVector<OpFoldResult> offsets = subview.getMixedOffsets();
  SmallVector<OpFoldResult> sizes = subview.getMixedSizes();
  for (int64_t dim = 0; dim < last; ++dim) {
    if (!isConstantIntValue(offsets[dim], 0) ||
        !isFullExtent(sizes[dim], subview.getSource(), dim))
      return 0;
  }
  const int64_t width = subview.getSourceType().getDimSize(last);
  return ShapedType::isDynamic(width) ? 0 : width;
}

/// True for decay or beta of a hip.gated_delta_net whose two gates are both
/// last-axis f16 views of buffers with the same width.
static bool isGatedDeltaNetGateView(Operation *consumer, OpOperand &input) {
  auto gdn = dyn_cast<GatedDeltaNetOp>(consumer);
  if (!gdn ||
      (&input != &gdn.getDecayMutable() && &input != &gdn.getBetaMutable()))
    return false;
  const int64_t width = gateViewWidth(gdn.getDecay());
  return width != 0 && width == gateViewWidth(gdn.getBeta());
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

struct PromoteStridedHipOperandsPass
    : public impl::PromoteStridedHipOperandsPassBase<
          PromoteStridedHipOperandsPass> {

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, HipDialect, memref::MemRefDialect,
                    scf::SCFDialect>();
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
    auto scan = dyn_cast<SsmScanOp>(consumer);
    if (concat && splitStridedConcat(concat))
      continue;
    SmallVector<Value> temporaries;
    for (OpOperand *input : dpsOp.getDpsInputOperands()) {
      auto type = dyn_cast<MemRefType>(input->get().getType());
      if (!type || !isNonIdentityMemRef(type))
        continue;
      if (concat && isContiguousView(type))
        continue;
      if (scan && isTokenStridedScanOperand(scan, *input, type))
        continue;
      if (isGatedDeltaNetGateView(consumer, *input))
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
}

} // namespace
} // namespace hip
} // namespace mlir
