/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/IR/HipQdqIo.h"
#include "hip/Dialect/Hip/IR/QMoEUtils.h"
#include "hip/qmoe_abi.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Traits.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"

#include "HipShapeUtilsInternal.h"
#include "hip/Dialect/Hip/IR/HipShapeUtils.h"

#include <cmath>
#include <cstdint>
#include <limits>

using namespace mlir;
using namespace mlir::hip;

#include "hip/Dialect/Hip/IR/HipDialect.cpp.inc"
#include "hip/Dialect/Hip/IR/HipEnums.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "hip/Dialect/Hip/IR/HipAttrs.cpp.inc"

void HipDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "hip/Dialect/Hip/IR/HipTypes.cpp.inc"
      >();
  addAttributes<
#define GET_ATTRDEF_LIST
#include "hip/Dialect/Hip/IR/HipAttrs.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "hip/Dialect/Hip/IR/HipOps.cpp.inc"
      >();
}

#define GET_TYPEDEF_CLASSES
#include "hip/Dialect/Hip/IR/HipTypes.cpp.inc"

//===----------------------------------------------------------------------===//
// Non-DPS ops: memory effect declarations
//===----------------------------------------------------------------------===//

void AllocOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Allocate::get(),
                       getOperation()->getResult(0),
                       SideEffects::DefaultResource::get());
}

void GetPoolOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Allocate::get(),
                       getOperation()->getResult(0),
                       SideEffects::DefaultResource::get());
}

void GetHostScratchOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Allocate::get(),
                       getOperation()->getResult(0),
                       SideEffects::DefaultResource::get());
}

void FreeOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  // memref is operand #1 (operand #0 is ctx)
  effects.emplace_back(MemoryEffects::Free::get(),
                       &getOperation()->getOpOperand(1),
                       SideEffects::DefaultResource::get());
}

void GetConstantOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Read::get(), getOperation()->getResult(0),
                       SideEffects::DefaultResource::get());
}

void AllocOutputOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  // Two requirements, both load-bearing:
  //   (1) NOT MemoryEffects::Allocate. The returned buffer is EP/runtime-owned
  //       (a graph output): hip-pool-allocs must never pool it, and a custom
  //       pipeline that enables ownership-based buffer deallocation must never
  //       free it. Ownership is keyed on the Allocate effect, so we
  //       deliberately omit it (unlike AllocOp/GetPoolOp above).
  //   (2) A generic Write effect (no associated value) marks the side effect of
  //       calling into the EP output allocator, which mutates external runtime
  //       state. This is what keeps the op alive: an op carrying a Write is
  //       never trivially dead (DCE / canonicalize) even when its result is
  //       unused, and CSE never merges side-effecting ops. (Contrast: an
  //       Allocate-on-result op IS removed when its result is unused -- a
  //       second reason to avoid Allocate here.)
  effects.emplace_back(MemoryEffects::Write::get(),
                       SideEffects::DefaultResource::get());
}

Value PackedViewOp::getViewSource() { return getSource(); }

LogicalResult PackedViewOp::verify() {
  auto sourceType = dyn_cast<MemRefType>(getSource().getType());
  auto resultType = dyn_cast<MemRefType>(getResult().getType());
  if (!sourceType || !resultType)
    return emitOpError("requires ranked memref source and result");
  if (!sourceType.getLayout().isIdentity() ||
      !resultType.getLayout().isIdentity())
    return emitOpError("requires identity layout on the source and the result");
  if (sourceType.getElementType() != resultType.getElementType() ||
      sourceType.getMemorySpace() != resultType.getMemorySpace())
    return emitOpError(
        "source and result element type and memory space must match");
  // No operands carry result extents, so the lowering can only build a
  // static descriptor.
  if (!resultType.hasStaticShape())
    return emitOpError("requires a statically shaped result");
  if (sourceType.hasStaticShape()) {
    if (auto offset = getConstantIntValue(getElementOffset())) {
      int64_t end = *offset + resultType.getNumElements();
      if (*offset < 0 || end > sourceType.getNumElements())
        return emitOpError("span [")
               << *offset << ", " << end << ") is outside the source's "
               << sourceType.getNumElements() << " elements";
    }
  }
  return success();
}

LogicalResult IsContiguousOp::verify() {
  if (!isa<MemRefType>(getSource().getType()))
    return emitOpError("requires a ranked memref source");
  int64_t alignment = getAlignment();
  if (alignment <= 0 || !llvm::isPowerOf2_64(alignment))
    return emitOpError("alignment must be a positive power of two");
  return success();
}

Value ContiguousAliasOp::getViewSource() { return getSource(); }

LogicalResult ContiguousAliasOp::verify() {
  auto sourceType = dyn_cast<MemRefType>(getSource().getType());
  auto resultType = dyn_cast<MemRefType>(getResult().getType());
  if (!sourceType || !resultType)
    return emitOpError("requires ranked memref source and result");
  if (!resultType.getLayout().isIdentity())
    return emitOpError("requires an identity-layout result");
  if (sourceType.getShape() != resultType.getShape() ||
      sourceType.getElementType() != resultType.getElementType() ||
      sourceType.getMemorySpace() != resultType.getMemorySpace())
    return emitOpError(
        "source and result shape, element type and memory space must match");
  return success();
}

LogicalResult AllocOutputOp::verify() {
  // Operand convention matches hip.alloc: exactly one Index per dynamic dim of
  // the result memref (static dims come from the type, dynamic dims from
  // operands). Guards against malformed alloc_output before lowering.
  auto memrefTy = cast<MemRefType>(getMemref().getType());
  if (static_cast<int64_t>(getDynamicSizes().size()) !=
      memrefTy.getNumDynamicDims())
    return emitOpError("expected ")
           << memrefTy.getNumDynamicDims() << " dynamic size operand(s), got "
           << getDynamicSizes().size();
  return success();
}

//===----------------------------------------------------------------------===//
// RocMlirElementwiseOp
//===----------------------------------------------------------------------===//

// rock.blockwise_load and rock.blockwise_store take integers of at most 32
// bits, so a wider integer tensor cannot cross a kernel boundary, and of the
// float types only f16, bf16 and f32 can. This is the rule of
// isKernelIOType in lib/Dialect/Hip/Transforms/FusionAnchor.cpp; keep the two
// in step.
static bool isRocMlirKernelIOType(RankedTensorType type) {
  if (!type.hasStaticShape())
    return false;
  Type element = type.getElementType();
  if (auto intType = dyn_cast<IntegerType>(element))
    return intType.getWidth() <= 32;
  return element.isF16() || element.isBF16() || element.isF32();
}

LogicalResult RocMlirElementwiseOp::verify() {
  Block &body = getBody().front();
  if (body.getNumArguments() != getInputs().size() + 1 ||
      !isa<ContextType>(body.getArgument(0).getType()))
    return emitOpError("expects a !hip.context block argument followed by "
                       "one block argument per input");
  for (auto [input, arg] :
       llvm::zip(getInputs(), body.getArguments().drop_front())) {
    if (input.getType() != arg.getType())
      return emitOpError("block argument type ")
             << arg.getType() << " does not match input type "
             << input.getType();
    if (!isRocMlirKernelIOType(cast<RankedTensorType>(input.getType())))
      return emitOpError("input type ")
             << input.getType()
             << " is not a kernel type (static, and f16, bf16, f32 or an "
                "integer of at most 32 bits)";
  }
  for (Type type : getResultTypes()) {
    auto tensorType = cast<RankedTensorType>(type);
    if (!isRocMlirKernelIOType(tensorType) || tensorType.getRank() == 0)
      return emitOpError("result type ")
             << type
             << " is rank 0 or not a kernel type (static, and f16, bf16, f32 "
                "or an integer of at most 32 bits)";
  }
  auto yield = cast<YieldOp>(body.getTerminator());
  if (yield.getValues().getTypes() != getResultTypes())
    return emitOpError("yields types that do not match the results");
  // A static unit-stride slice is the input view that the anchor pass folds
  // into the kernel's loads (absorbInputViews).
  auto isStaticSlice = [](Operation &op) {
    auto slice = dyn_cast<tensor::ExtractSliceOp>(op);
    return slice && slice.getType().hasStaticShape() &&
           slice.getSourceType().hasStaticShape() &&
           slice.getSourceType().getRank() == slice.getType().getRank() &&
           llvm::none_of(slice.getStaticOffsets(), ShapedType::isDynamic) &&
           llvm::all_of(slice.getStaticStrides(),
                        [](int64_t stride) { return stride == 1; });
  };
  for (Operation &op : body.without_terminator()) {
    StringRef dialect = op.getDialect() ? op.getDialect()->getNamespace() : "";
    bool allowed = op.getNumRegions() == 0 &&
                   (dialect == HipDialect::getDialectNamespace() ||
                    isa<tensor::EmptyOp, tensor::ExpandShapeOp,
                        tensor::CollapseShapeOp, arith::ConstantOp>(op) ||
                    isStaticSlice(op));
    if (!allowed)
      return op.emitOpError("is not allowed in a hip.rocmlir_elementwise body");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// RocMlirAttentionOp
//===----------------------------------------------------------------------===//

// The verifier checks the frame only. Whether the body is one attention is
// the answer of describeAttention (AttentionDesc.h), which the passes ask.
LogicalResult RocMlirAttentionOp::verify() {
  Block &body = getBody().front();
  if (body.getNumArguments() != getInputs().size() + 1 ||
      !isa<ContextType>(body.getArgument(0).getType()))
    return emitOpError("expects a !hip.context block argument followed by "
                       "one block argument per input");
  for (auto [input, arg] :
       llvm::zip(getInputs(), body.getArguments().drop_front()))
    if (input.getType() != arg.getType())
      return emitOpError("block argument type ")
             << arg.getType() << " does not match input type "
             << input.getType();
  auto yield = cast<YieldOp>(body.getTerminator());
  if (yield.getValues().size() != 1 ||
      yield.getValues()[0].getType() != getResult().getType())
    return emitOpError("yields a value that does not match the result");
  for (Operation &op : body.without_terminator()) {
    StringRef dialect = op.getDialect() ? op.getDialect()->getNamespace() : "";
    bool allowed =
        op.getNumRegions() == 0 &&
        (dialect == HipDialect::getDialectNamespace() ||
         isa<tensor::EmptyOp, tensor::ExpandShapeOp, tensor::CollapseShapeOp>(
             op));
    if (!allowed)
      return op.emitOpError("is not allowed in a hip.rocmlir_attention body");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// ConstantOp: policy-neutral externalizable constant carrier
//===----------------------------------------------------------------------===//

ConstantOp::SourceKind ConstantOp::getSourceKind() {
  if (getValueAttr())
    return SourceKind::Inline;
  return getMemoryAddressAttr() ? SourceKind::Memory : SourceKind::File;
}

LogicalResult ConstantOp::verify() {
  RankedTensorType resultType = getResult().getType();
  if (!resultType.hasStaticShape())
    return emitOpError("requires a statically shaped ranked tensor result");

  Type elementType = resultType.getElementType();
  unsigned elementBits = 0;
  if (auto floatType = dyn_cast<FloatType>(elementType)) {
    if (!elementType.isF16() && !elementType.isBF16() && !elementType.isF32() &&
        !elementType.isF64() && !isa<Float8E4M3FNType>(elementType))
      return emitOpError("has unsupported floating-point element type ")
             << elementType;
    elementBits = floatType.getWidth();
  } else if (auto integerType = dyn_cast<IntegerType>(elementType)) {
    elementBits = integerType.getWidth();
    if (elementBits != 1 && elementBits != 8 && elementBits != 16 &&
        elementBits != 32 && elementBits != 64)
      return emitOpError("has unsupported integer element type ")
             << elementType;
  } else {
    return emitOpError("has unsupported element type ") << elementType;
  }

  int64_t numElements = 1;
  for (int64_t dim : resultType.getShape()) {
    if (llvm::MulOverflow(numElements, dim, numElements))
      return emitOpError("result element count overflows int64");
  }
  int64_t elementBytes = static_cast<int64_t>((elementBits + 7) / 8);
  int64_t expectedBytes = 0;
  if (llvm::MulOverflow(numElements, elementBytes, expectedBytes))
    return emitOpError("result byte size overflows int64");

  if (IntegerAttr order = getSerializationOrderAttr())
    if (order.getInt() < 0)
      return emitOpError("serialization order must be non-negative");

  bool hasValue = getValueAttr() != nullptr;
  bool hasLocation = getLocationAttr() != nullptr;
  bool hasOffset = getOffsetAttr() != nullptr;
  bool hasMemoryAddress = getMemoryAddressAttr() != nullptr;
  bool hasSize = getSizeAttr() != nullptr;
  if (hasValue) {
    if (hasLocation || hasOffset || hasMemoryAddress || hasSize)
      return emitOpError("inline source must contain only `value`");
    auto denseValue = dyn_cast<DenseElementsAttr>(getValueAttr());
    if (!denseValue)
      return emitOpError("inline `value` must be a DenseElementsAttr");
    if (denseValue.getType() != resultType)
      return emitOpError("inline `value` type ")
             << denseValue.getType() << " does not match result type "
             << resultType;
    return success();
  }

  bool hasAnyFileField = hasLocation || hasOffset;
  if (hasAnyFileField && hasMemoryAddress)
    return emitOpError("file and memory sources are mutually exclusive");
  if (!hasAnyFileField && !hasMemoryAddress && !hasSize)
    return emitOpError(
        "requires exactly one source: `value`, complete file source, or "
        "complete memory source");
  if (hasAnyFileField && (!hasLocation || !hasOffset || !hasSize))
    return emitOpError(
        "external source requires `location`, `offset`, and `size` together");
  if (hasMemoryAddress && !hasSize)
    return emitOpError(
        "memory source requires `memory_address` and `size` together");
  if (!hasAnyFileField && !hasMemoryAddress)
    return emitOpError(
        "external source requires a file location or memory address");

  int64_t size = getSizeAttr().getInt();
  if (size <= 0)
    return emitOpError("external source `size` must be positive");
  // A 4-bit initializer with no MLIR element type is carried as an 8-bit result
  // of the logical element count while its buffer holds only ceil(n/2) packed
  // bytes (two values per byte); accept that half-size external source.
  int64_t packedBytes = (numElements + 1) / 2;
  bool isPacked4Bit = elementBits == 8 && size == packedBytes;
  if (size != expectedBytes && !isPacked4Bit)
    return emitOpError("external source byte size ")
           << size << " does not match result byte size " << expectedBytes;

  if (hasMemoryAddress) {
    if (getMemoryAddressAttr().getInt() == 0)
      return emitOpError("memory-address source has null address");
  } else {
    StringRef location = getLocationAttr().getValue();
    int64_t offset = getOffsetAttr().getInt();
    if (location.empty())
      return emitOpError("external source `location` must not be empty");
    if (offset < 0)
      return emitOpError("file source `offset` must be non-negative");
    if (offset > std::numeric_limits<int64_t>::max() - size)
      return emitOpError("file source range overflows int64");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// LoopOp: outlined-body counted/conditional loop (DPS)
//===----------------------------------------------------------------------===//

MutableOperandRange LoopOp::getDpsInitsMutable() { return getVInitMutable(); }

void LoopOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  // Match the DPS convention used by other Hip ops (see emitDpsMemoryEffects):
  //   - v_init are DPS inits  -> Write (the body accumulates into them across
  //     iterations; without Write, post-bufferization DCE drops the entire
  //     loop because it appears side-effect-free with no live results).
  //   - captures are data inputs -> Read.
  //   - ctx / index / i1 operands are skipped (not memref).
  // Pre-bufferization v_init are tensors (not memref) -- the isa<MemRefType>
  // filter naturally suppresses effects then, which is correct: the op's
  // tensor result use prevents DCE in tensor mode.
  for (OpOperand &operand : getVInitMutable())
    if (isa<MemRefType>(operand.get().getType()))
      effects.emplace_back(MemoryEffects::Write::get(), &operand,
                           SideEffects::DefaultResource::get());
  for (OpOperand &operand : getCapturesMutable())
    if (isa<MemRefType>(operand.get().getType()))
      effects.emplace_back(MemoryEffects::Read::get(), &operand,
                           SideEffects::DefaultResource::get());
}

LogicalResult LoopOp::verify() {
  uint32_t numLoopCarried = getNumLoopCarried();

  // num_loop_carried must equal the v_init count (both modes).
  if (numLoopCarried != getVInit().size())
    return emitOpError("num_loop_carried (")
           << numLoopCarried << ") must equal the v_init operand count ("
           << getVInit().size() << ")";

  // Determine mode from v_init type when present; otherwise default to
  // tensor mode (a num_loop_carried=0 op makes no sense, but allow it).
  bool tensorMode = true;
  if (!getVInit().empty())
    tensorMode = isa<RankedTensorType>(getVInit()[0].getType());

  if (tensorMode) {
    // Tensor mode: results count == num_loop_carried, types match v_init.
    if (numLoopCarried != getNumResults())
      return emitOpError("tensor mode: num_loop_carried (")
             << numLoopCarried << ") must equal the result count ("
             << getNumResults() << ")";
    for (uint32_t i = 0; i < numLoopCarried; ++i)
      if (getVInit()[i].getType() != getResult(i).getType())
        return emitOpError("result type #")
               << i << " (" << getResult(i).getType()
               << ") must match v_init type #" << i << " ("
               << getVInit()[i].getType() << ")";
  } else {
    // Memref mode (post-bufferization): no results, v_init carries writes.
    if (getNumResults() != 0)
      return emitOpError("memref mode must have zero results, got ")
             << getNumResults();
  }

  // body_func symbol resolution is checked in verifySymbolUses() so the
  // verifier driver can share a SymbolTableCollection across all
  // symbol-user ops in the module.
  return success();
}

LogicalResult LoopOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  auto bodyFunc = symbolTable.lookupNearestSymbolFrom<func::FuncOp>(
      *this, getBodyFuncAttr());
  if (!bodyFunc)
    return emitOpError("body_func '")
           << getBodyFunc() << "' does not reference a func.func";
  return success();
}

// Result types are mechanically the `v_init` operand types — matches the
// `LoopOp::verify` contract, so any caller that uses an InferType-aware
// builder (operand types only, no explicit result types) is verifier-clean
// by construction.
//
// Memref-mode v_init produces 0 result types (DPS post-bufferization
// convention; the verifier rejects mixed mode anyway).
LogicalResult
LoopOp::inferReturnTypes(MLIRContext *context, std::optional<Location> location,
                         ValueRange operands, DictionaryAttr attributes,
                         PropertyRef properties, RegionRange regions,
                         SmallVectorImpl<Type> &inferredReturnTypes) {
  LoopOpAdaptor adaptor(operands, attributes, properties, regions);
  auto vInit = adaptor.getVInit();
  inferredReturnTypes.reserve(vInit.size());
  for (Value v : vInit) {
    if (isa<RankedTensorType>(v.getType()))
      inferredReturnTypes.push_back(v.getType());
  }
  return success();
}

//===----------------------------------------------------------------------===//
// ScanOp: outlined-body scan (DPS)
//===----------------------------------------------------------------------===//

MutableOperandRange ScanOp::getDpsInitsMutable() { return getInitsMutable(); }

void ScanOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  for (OpOperand &operand : getScanInputsMutable())
    if (isa<MemRefType>(operand.get().getType()))
      effects.emplace_back(MemoryEffects::Read::get(), &operand,
                           SideEffects::DefaultResource::get());
  for (OpOperand &operand : getCapturesMutable())
    if (isa<MemRefType>(operand.get().getType()))
      effects.emplace_back(MemoryEffects::Read::get(), &operand,
                           SideEffects::DefaultResource::get());
  for (OpOperand &operand : getStateScratchMutable())
    if (isa<MemRefType>(operand.get().getType()))
      effects.emplace_back(MemoryEffects::Write::get(), &operand,
                           SideEffects::DefaultResource::get());
  for (auto [i, operand] : llvm::enumerate(getInitsMutable())) {
    if (!isa<MemRefType>(operand.get().getType()))
      continue;
    if (i < getNumStateVariables())
      effects.emplace_back(MemoryEffects::Read::get(), &operand,
                           SideEffects::DefaultResource::get());
    effects.emplace_back(MemoryEffects::Write::get(), &operand,
                         SideEffects::DefaultResource::get());
  }
}

LogicalResult ScanOp::verify() {
  uint32_t numState = getNumStateVariables();
  uint32_t numScanInputs = getNumScanInputs();
  uint32_t numScanOutputs = getNumScanOutputs();
  if (numScanInputs == 0)
    return emitOpError("requires at least one scan input");
  if (numScanInputs != getScanInputs().size())
    return emitOpError("num_scan_inputs (")
           << numScanInputs << ") must equal the scan_inputs count ("
           << getScanInputs().size() << ")";
  if (numState + numScanOutputs != getInits().size())
    return emitOpError("expected ")
           << (numState + numScanOutputs) << " init operands, got "
           << getInits().size();

  bool tensorMode =
      getInits().empty() || isa<RankedTensorType>(getInits().front().getType());
  if (tensorMode) {
    if (!getStateScratch().empty())
      return emitOpError("tensor mode must not have state scratch operands");
    if (getNumResults() != getInits().size())
      return emitOpError("tensor mode result count must equal init count");
    for (auto [result, init] : llvm::zip(getOutputs(), getInits()))
      if (result.getType() != init.getType())
        return emitOpError("result and init types must match");
  } else {
    if (getNumResults() != 0)
      return emitOpError("memref mode must have no results");
    if (!getStateScratch().empty() && getStateScratch().size() != numState)
      return emitOpError("memref mode state scratch count must be zero or ")
             << numState;
    for (auto [scratch, init] :
         llvm::zip(getStateScratch(), getInits().take_front(numState)))
      if (scratch.getType() != init.getType())
        return emitOpError("state scratch and state init types must match");
  }
  return success();
}

LogicalResult ScanOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  if (!symbolTable.lookupNearestSymbolFrom<func::FuncOp>(*this,
                                                         getBodyFuncAttr()))
    return emitOpError("body_func '")
           << getBodyFunc() << "' does not reference a func.func";
  return success();
}

LogicalResult
ScanOp::inferReturnTypes(MLIRContext *context, std::optional<Location> location,
                         ValueRange operands, DictionaryAttr attributes,
                         PropertyRef properties, RegionRange regions,
                         SmallVectorImpl<Type> &inferredReturnTypes) {
  ScanOpAdaptor adaptor(operands, attributes, properties, regions);
  for (Value init : adaptor.getInits())
    if (isa<RankedTensorType>(init.getType()))
      inferredReturnTypes.push_back(init.getType());
  return success();
}

//===----------------------------------------------------------------------===//
// IfOp: outlined then/else conditional (DPS)
//===----------------------------------------------------------------------===//

MutableOperandRange IfOp::getDpsInitsMutable() { return getOInitMutable(); }

void IfOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  for (OpOperand &operand : getOInitMutable())
    if (isa<MemRefType>(operand.get().getType()))
      effects.emplace_back(MemoryEffects::Write::get(), &operand,
                           SideEffects::DefaultResource::get());
  for (OpOperand &operand : getCapturesMutable())
    if (isa<MemRefType>(operand.get().getType()))
      effects.emplace_back(MemoryEffects::Read::get(), &operand,
                           SideEffects::DefaultResource::get());
}

LogicalResult IfOp::verify() {
  uint32_t numOutputs = getNumOutputs();

  if (numOutputs != getOInit().size())
    return emitOpError("num_outputs (")
           << numOutputs << ") must equal the o_init operand count ("
           << getOInit().size() << ")";

  bool tensorMode = true;
  if (!getOInit().empty())
    tensorMode = isa<RankedTensorType>(getOInit()[0].getType());

  if (tensorMode) {
    if (numOutputs != getNumResults())
      return emitOpError("tensor mode: num_outputs (")
             << numOutputs << ") must equal the result count ("
             << getNumResults() << ")";
    for (uint32_t i = 0; i < numOutputs; ++i)
      if (getOInit()[i].getType() != getResult(i).getType())
        return emitOpError("result type #")
               << i << " (" << getResult(i).getType()
               << ") must match o_init type #" << i << " ("
               << getOInit()[i].getType() << ")";
  } else {
    if (getNumResults() != 0)
      return emitOpError("memref mode must have zero results, got ")
             << getNumResults();
  }
  return success();
}

LogicalResult IfOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  auto thenFn = symbolTable.lookupNearestSymbolFrom<func::FuncOp>(
      *this, getThenFuncAttr());
  if (!thenFn)
    return emitOpError("then_func '")
           << getThenFunc() << "' does not reference a func.func";
  auto elseFn = symbolTable.lookupNearestSymbolFrom<func::FuncOp>(
      *this, getElseFuncAttr());
  if (!elseFn)
    return emitOpError("else_func '")
           << getElseFunc() << "' does not reference a func.func";
  return success();
}

LogicalResult IfResultDimOp::verify() {
  if (getResultIndexAttr().getInt() < 0)
    return emitOpError("result_index must be non-negative, got ")
           << getResultIndexAttr().getInt();
  if (getDimAttr().getInt() < 0)
    return emitOpError("dim must be non-negative, got ")
           << getDimAttr().getInt();
  return success();
}

LogicalResult
IfResultDimOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  for (auto [role, sym] : {std::make_pair("then_func", getThenFuncAttr()),
                           std::make_pair("else_func", getElseFuncAttr())}) {
    auto fn = symbolTable.lookupNearestSymbolFrom<func::FuncOp>(*this, sym);
    if (!fn)
      return emitOpError() << role << " '" << sym.getValue()
                           << "' does not reference a func.func";
    ArrayRef<Type> results = fn.getFunctionType().getResults();
    int64_t idx = getResultIndexAttr().getInt();
    if (idx < 0 || idx >= static_cast<int64_t>(results.size()))
      return emitOpError("result_index ")
             << idx << " is out of range: " << sym.getValue() << " returns "
             << results.size() << " values";
    int64_t dim = getDimAttr().getInt();
    if (auto ty = dyn_cast<RankedTensorType>(results[idx]))
      if (dim < 0 || dim >= ty.getRank())
        return emitOpError("dim ")
               << dim << " is out of range for result " << idx << " of "
               << sym.getValue() << " (" << ty << ")";
  }
  return success();
}

LogicalResult
IfOp::inferReturnTypes(MLIRContext *context, std::optional<Location> location,
                       ValueRange operands, DictionaryAttr attributes,
                       PropertyRef properties, RegionRange regions,
                       SmallVectorImpl<Type> &inferredReturnTypes) {
  IfOpAdaptor adaptor(operands, attributes, properties, regions);
  auto oInit = adaptor.getOInit();
  inferredReturnTypes.reserve(oInit.size());
  for (Value v : oInit) {
    if (isa<RankedTensorType>(v.getType()))
      inferredReturnTypes.push_back(v.getType());
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Helpers for DPS compute ops (custom parse/print, verify, interfaces)
//===----------------------------------------------------------------------===//

/// Emit memory effects for a DPS compute op: memref inputs read, memref inits
/// write. Non-memref operands (e.g. !hip.context, index scalars) are skipped.
static void emitDpsMemoryEffects(
    ArrayRef<OpOperand *> inputOperands, MutableOperandRange initOperands,
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  for (OpOperand *operand : inputOperands) {
    if (!isa<MemRefType>(operand->get().getType()))
      continue;
    effects.emplace_back(MemoryEffects::Read::get(), operand,
                         SideEffects::DefaultResource::get());
  }
  for (OpOperand &operand : initOperands) {
    if (!isa<MemRefType>(operand.get().getType()))
      continue;
    effects.emplace_back(MemoryEffects::Write::get(), &operand,
                         SideEffects::DefaultResource::get());
  }
}

//===----------------------------------------------------------------------===//
// Generic DPS assembly format: parse / print
//
// Single-output ops:
//   Tensor:  %r = hip.op(%ctx) ins(%a, %b : T1, T2)
//                               outs(%c : T3) -> T3
//   Memref:  hip.op(%ctx) ins(%a, %b : M1, M2) outs(%c : M3)
//
// Multi-output ops use Variadic results:
//   Tensor:  %r:2 = hip.op(%ctx) ins(...) outs(%c, %d : T1, T2) -> T1, T2
//   Memref:  hip.op(%ctx) ins(...) outs(%c, %d : M1, M2)
//===----------------------------------------------------------------------===//

/// Parse a parenthesized comma-separated list of operands with types:
///   `(` ssa-use `,` ... `:` type `,` ... `)`
static ParseResult
parseOperandListWithTypes(OpAsmParser &parser,
                          SmallVectorImpl<OpAsmParser::UnresolvedOperand> &ops,
                          SmallVectorImpl<Type> &types) {
  if (parser.parseLParen())
    return failure();
  if (succeeded(parser.parseOptionalRParen()))
    return success();
  do {
    ops.emplace_back();
    if (parser.parseOperand(ops.back()))
      return failure();
  } while (succeeded(parser.parseOptionalComma()));
  if (parser.parseColon())
    return failure();
  do {
    types.emplace_back();
    if (parser.parseType(types.back()))
      return failure();
  } while (succeeded(parser.parseOptionalComma()));
  if (parser.parseRParen())
    return failure();
  if (ops.size() != types.size())
    return parser.emitError(parser.getCurrentLocation(),
                            "operand/type count mismatch");
  return success();
}

/// Print a parenthesized comma-separated list of operands with types.
static void printOperandListWithTypes(OpAsmPrinter &p, ValueRange operands) {
  p << "(";
  llvm::interleaveComma(operands, p, [&](Value v) { p.printOperand(v); });
  p << " : ";
  llvm::interleaveComma(operands.getTypes(), p);
  p << ")";
}

//===----------------------------------------------------------------------===//
// Parse/print for single-init ops (ctx + ins + outs(1) [-> result])
//
// Format:  `(` ctx `)` `ins` `(` ... `)` `outs` `(` ... `)` [attr-dict]
//          [`->` type]
//===----------------------------------------------------------------------===//

/// Parse a single-init DPS compute op.
/// \p numIns       number of data operands in the ins(...) clause.
/// \p extraScalars operands between ctx and ins (e.g. dim0, dim1 for
///                 transpose). They are parsed as `(` ctx `,` scalar... `)`.
static ParseResult parseSingleInitDpsOp(OpAsmParser &parser,
                                        OperationState &result, unsigned numIns,
                                        unsigned extraScalars = 0) {
  OpAsmParser::UnresolvedOperand ctxOperand;
  Type ctxType;
  SmallVector<OpAsmParser::UnresolvedOperand> scalarOps;
  SmallVector<Type> scalarTypes;

  // `(` ctx [`,` scalar `,` scalar ...] `)`
  if (parser.parseLParen() || parser.parseOperand(ctxOperand))
    return failure();
  for (unsigned i = 0; i < extraScalars; ++i) {
    scalarOps.emplace_back();
    if (parser.parseComma() || parser.parseOperand(scalarOps.back()))
      return failure();
  }
  if (parser.parseRParen())
    return failure();

  // Resolve ctx as !hip.context
  ctxType = ContextType::get(parser.getContext());
  if (parser.resolveOperand(ctxOperand, ctxType, result.operands))
    return failure();
  // Resolve scalars as index
  for (auto &s : scalarOps)
    if (parser.resolveOperand(s, IndexType::get(parser.getContext()),
                              result.operands))
      return failure();

  // `ins` `(` operands `:` types `)`
  SmallVector<OpAsmParser::UnresolvedOperand> insOps;
  SmallVector<Type> insTypes;
  if (parser.parseKeyword("ins") ||
      parseOperandListWithTypes(parser, insOps, insTypes))
    return failure();
  if (insOps.size() != numIns)
    return parser.emitError(parser.getCurrentLocation(), "expected ")
           << numIns << " ins operand(s)";
  for (unsigned i = 0; i < insOps.size(); ++i)
    if (parser.resolveOperand(insOps[i], insTypes[i], result.operands))
      return failure();

  // `outs` `(` operand `:` type `)`
  SmallVector<OpAsmParser::UnresolvedOperand> outsOps;
  SmallVector<Type> outsTypes;
  if (parser.parseKeyword("outs") ||
      parseOperandListWithTypes(parser, outsOps, outsTypes))
    return failure();
  for (unsigned i = 0; i < outsOps.size(); ++i)
    if (parser.resolveOperand(outsOps[i], outsTypes[i], result.operands))
      return failure();

  // attr-dict
  if (parser.parseOptionalAttrDict(result.attributes))
    return failure();

  // Optional `->` result type(s) for tensor mode
  if (succeeded(parser.parseOptionalArrow())) {
    SmallVector<Type> resultTypes;
    do {
      resultTypes.emplace_back();
      if (parser.parseType(resultTypes.back()))
        return failure();
    } while (succeeded(parser.parseOptionalComma()));
    result.addTypes(resultTypes);
  }
  return success();
}

/// Print a single-init DPS compute op. `elidedAttrs` are left out of the
/// attribute dictionary, for attributes at their default value.
static void printSingleInitDpsOp(OpAsmPrinter &p, Operation *op, Value ctx,
                                 ValueRange scalarArgs, ValueRange ins,
                                 ValueRange outs,
                                 ArrayRef<StringRef> elidedAttrs = {}) {
  p << "(";
  p.printOperand(ctx);
  for (Value s : scalarArgs) {
    p << ", ";
    p.printOperand(s);
  }
  p << ") ins";
  printOperandListWithTypes(p, ins);
  p << " outs";
  printOperandListWithTypes(p, outs);
  p.printOptionalAttrDict(op->getAttrs(), elidedAttrs);
  if (op->getNumResults() > 0) {
    p << " -> ";
    llvm::interleaveComma(op->getResultTypes(), p);
  }
}

//===------------
// RocMlirOp: ins(variadic) outs(variadic)
//===------------

MutableOperandRange RocMlirOp::getDpsInitsMutable() {
  return getOutputsMutable();
}

// The buffer that a memref reads, through the views that keep its bytes
// (subview, cast, reinterpret_cast, expand_shape, collapse_shape). A
// memref.view stops the walk: it is a pool slice, and PoolAllocs gives
// buffers that are live at the same time disjoint byte ranges.
static Value getViewedBuffer(Value value) {
  while (Operation *def = value.getDefiningOp()) {
    auto view = dyn_cast<ViewLikeOpInterface>(def);
    if (!view || isa<memref::ViewOp>(def))
      break;
    value = view.getViewSource();
  }
  return value;
}

// A row-major buffer that starts at its base pointer: the form whose
// alignedPtr and element count cover exactly the buffer.
static bool isContiguousAtBase(MemRefType type) {
  if (type.getLayout().isIdentity())
    return true;
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(type.getStridesAndOffset(strides, offset)) || offset != 0)
    return false;
  int64_t expected = 1;
  for (int64_t dim = type.getRank() - 1; dim >= 0; --dim) {
    if (type.getDimSize(dim) != 1 && strides[dim] != expected)
      return false;
    expected *= type.getDimSize(dim);
  }
  return true;
}

SmallVector<int64_t, 4> WinogradConvOp::getConvInputShape() {
  SmallVector<int64_t, 4> x(cast<ShapedType>(getInput().getType()).getShape());
  if (x.size() != 4)
    return x;
  if (getInputNhwc())
    x = {x[0], x[3], x[1], x[2]};
  StringRef view = getInputView();
  if (view == "d2s")
    x = {x[0], x[1] / 4, 2 * x[2], 2 * x[3]};
  else if (view == "up2")
    x = {x[0], x[1], 2 * x[2], 2 * x[3]};
  return x;
}

LogicalResult WinogradConvOp::verify() {
  auto shaped = [](Value v) { return cast<ShapedType>(v.getType()); };
  ShapedType input = shaped(getInput()), weights = shaped(getWeights()),
             output = shaped(getOutput());
  if (!input.hasStaticShape() || !weights.hasStaticShape() ||
      !output.hasStaticShape())
    return emitOpError("requires static shapes");
  if (input.getRank() != 4 || weights.getRank() != 4 || output.getRank() != 4)
    return emitOpError("requires rank-4 input, weights and output");
  if (!input.getElementType().isF16() || !weights.getElementType().isF16() ||
      !output.getElementType().isF16())
    return emitOpError("requires f16 input, weights and output");
  ArrayRef<int64_t> w = weights.getShape(), y = output.getShape();
  // The input's [N, C, H, W], however it is stored.
  SmallVector<int64_t, 4> x = getConvInputShape();
  StringRef view = getInputView();
  if (view != "none") {
    if (view != "d2s" && view != "up2")
      return emitOpError("input_view must be none, d2s or up2");
    // Only the DepthToSpace source has a channels-last form.
    if ((getInputNhwc() && view != "d2s") || getOutputNhwc() || !getBias() ||
        getResidual() || !isResidualClass(true, x[2], x[3], w[0]) ||
        (view == "d2s" && input.getDimSize(getInputNhwc() ? 3 : 1) % 4 != 0))
      return emitOpError("input_view requires a channels-first output, a "
                         "bias, no residual, K % 8 == 0, for d2s a source "
                         "with 4 C channels, and for up2 a channels-first "
                         "input");
  }
  // A residual or a view read needs the even H and W of isResidualClass
  // (checked there); another conv may have an odd H or W.
  if (getInputNhwc()) {
    if (!isLayoutClass(static_cast<bool>(getBias()), w[0]) || x[1] % 8 != 0)
      return emitOpError("input_nhwc requires a bias, K % 8 == 0 and "
                         "C % 8 == 0");
  }
  if (w[2] != 3 || w[3] != 3)
    return emitOpError("requires a 3x3 filter");
  if (getOutputNhwc()) {
    if (w[1] != x[1] || y[0] != x[0] || y[3] != w[0] || y[1] != x[2] ||
        y[2] != x[3])
      return emitOpError("requires output [N, H, W, K] for input "
                         "[N, C, H, W] and weights [K, C, 3, 3] with "
                         "output_nhwc");
    if (!isLayoutClass(static_cast<bool>(getBias()), w[0]))
      return emitOpError("output_nhwc requires a bias and K % 8 == 0");
  } else if (w[1] != x[1] || y[0] != x[0] || y[1] != w[0] || y[2] != x[2] ||
             y[3] != x[3]) {
    return emitOpError("requires output [N, K, H, W] for input [N, C, H, W] "
                       "and weights [K, C, 3, 3]");
  }
  if (Value bias = getBias()) {
    ShapedType b = shaped(bias);
    if (!b.hasStaticShape() || b.getRank() != 1 || b.getDimSize(0) != w[0] ||
        !b.getElementType().isF16())
      return emitOpError("requires an f16 bias of shape [K]");
  }
  StringRef act = getActivation();
  if (act != "none" && act != "relu" && act != "leaky_relu")
    return emitOpError("activation must be none, relu or leaky_relu");
  StringRef postAct = getPostActivation();
  if (postAct != "none" && postAct != "relu" && postAct != "leaky_relu")
    return emitOpError("post_activation must be none, relu or leaky_relu");
  // The kernel computes both activations as max(s, s * alpha), a LeakyRelu
  // only for alpha <= 1.
  if ((act == "leaky_relu" && !(getAlpha().convertToDouble() <= 1.0)) ||
      (postAct == "leaky_relu" && !(getPostAlpha().convertToDouble() <= 1.0)))
    return emitOpError("requires a LeakyRelu slope of at most 1");
  Value residual = getResidual();
  if (!residual) {
    if (postAct != "none" || getPostScale().convertToDouble() != 1.0)
      return emitOpError("post_scale and post_activation need a residual");
    return success();
  }
  // The residual instances are shape-class kernels.
  ShapedType r = shaped(residual);
  if (!r.hasStaticShape() || r.getShape() != output.getShape() ||
      !r.getElementType().isF16())
    return emitOpError("requires an f16 residual of the output's shape");
  if (!getBias())
    return emitOpError("requires a bias with a residual");
  if (!isResidualClass(true, x[2], x[3], w[0]))
    return emitOpError("requires even H and W and K % 8 == 0 with a "
                       "residual");
  return success();
}

LogicalResult RocMlirOp::verify() {
  if (getOutputs().empty())
    return emitOpError("requires at least one outs operand");
  bool tensorOuts = isa<RankedTensorType>(getOutputs().front().getType());
  if (llvm::any_of(getOutputs(), [&](Value out) {
        return isa<RankedTensorType>(out.getType()) != tensorOuts;
      }))
    return emitOpError("requires all outs operands to be tensors or all to be "
                       "memrefs");
  // The lowering reads every input through a contiguous memref pointer, so an
  // input of the other mode must not survive bufferization.
  if (llvm::any_of(getInputs(), [&](Value in) {
        return isa<RankedTensorType>(in.getType()) != tensorOuts;
      }))
    return emitOpError("requires ins operands of the same kind as its outs "
                       "(all tensors or all memrefs)");
  ArrayRef<int64_t> prefill = getPrefill();
  if (prefill.size() % 3 != 0)
    return emitOpError("prefill holds (index, bytes, pattern) triples");
  int64_t numInputs = getInputs().size();
  int64_t numArgs = numInputs + getOutputs().size();
  llvm::SmallDenseSet<int64_t> filled;
  for (size_t i = 0; i < prefill.size(); i += 3) {
    int64_t index = prefill[i];
    if (index < 0 || index >= numArgs)
      return emitOpError("prefill argument index ")
             << index << " is out of range";
    // rocMLIR pre-fills only the output that its kernel accumulates into
    // atomically. A fill of an input, or of an output that is also an input,
    // would wipe data that the kernel reads, before every launch.
    if (index < numInputs)
      return emitOpError("prefill argument index ")
             << index << " names an input; only an outs operand is pre-filled";
    // A view of an input shares its bytes, so the fill would wipe them too.
    Value arg = getOutputs()[index - numInputs];
    Value buffer = isa<MemRefType>(arg.getType()) ? getViewedBuffer(arg) : arg;
    if (llvm::any_of(getInputs(), [&](Value input) {
          return input == arg || (isa<MemRefType>(input.getType()) &&
                                  getViewedBuffer(input) == buffer);
        }))
      return emitOpError("pre-filled argument ")
             << index << " is also an input, or a view of one";
    if (!filled.insert(index).second)
      return emitOpError("prefill argument index ")
             << index << " is listed twice";
    if (prefill[i + 1] != 1 && prefill[i + 1] != 2 && prefill[i + 1] != 4)
      return emitOpError("prefill element size must be 1, 2 or 4 bytes");
    // The lowering fills getNumElements() elements of this width from the
    // buffer's base pointer, so the width must match the element type, the
    // count must be static, and the buffer must start at its base.
    auto shaped = cast<ShapedType>(arg.getType());
    Type element = shaped.getElementType();
    if (!element.isIntOrFloat() ||
        element.getIntOrFloatBitWidth() != 8 * prefill[i + 1])
      return emitOpError("prefill element size ")
             << prefill[i + 1] << " does not match the element type " << element
             << " of argument " << index;
    if (!shaped.hasStaticShape())
      return emitOpError("pre-filled argument ")
             << index << " needs a static shape";
    if (auto memref = dyn_cast<MemRefType>(arg.getType());
        memref && !isContiguousAtBase(memref))
      return emitOpError("pre-filled argument ")
             << index << " needs a contiguous layout with no offset";
  }
  if (!tensorOuts) {
    if (getNumResults() != 0)
      return emitOpError("on memrefs has no results");
    return success();
  }
  if (getNumResults() != getOutputs().size())
    return emitOpError("requires one result per outs operand");
  for (auto [result, init] : llvm::zip(getResults(), getOutputs()))
    if (result.getType() != init.getType())
      return emitOpError("result type ")
             << result.getType() << " differs from its outs type "
             << init.getType();
  return success();
}

void RocMlirOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// ConvOp: ins(input, weights, bias), outs(output)
// Uses declarative assemblyFormat - parse/print auto-generated by TableGen
//===----------------------------------------------------------------------===//

MutableOperandRange ConvOp::getDpsInitsMutable() { return getOutputMutable(); }

void ConvOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// ConvTransposeOp: ins(input, weights, bias), outs(output)
// Uses declarative assemblyFormat - parse/print auto-generated by TableGen
//===----------------------------------------------------------------------===//

MutableOperandRange ConvTransposeOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void ConvTransposeOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// ReduceProductOp: ins(lhs, rhs), outs(output)
// Sum or mean of lhs * rhs along one run of axes
//===----------------------------------------------------------------------===//

MutableOperandRange SinkhornNormOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void SinkhornNormOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult SinkhornNormOp::verify() {
  if (failed(verifyDpsComputeOp(*this, {getInput(), getOutput()},
                                /*numInits=*/1)))
    return failure();

  auto inputType = dyn_cast<ShapedType>(getInput().getType());
  auto outputType = dyn_cast<ShapedType>(getOutput().getType());
  if (!inputType || !outputType || !inputType.hasRank() ||
      !outputType.hasRank() || inputType.getRank() != 4 ||
      outputType.getRank() != 4)
    return emitOpError("expected rank-4 input and output");
  if (inputType.getShape() != outputType.getShape() ||
      inputType.getElementType() != outputType.getElementType() ||
      !inputType.getElementType().isF16())
    return emitOpError("expected same-shaped FP16 input and output");
  if (inputType.getDimSize(2) != 4 || inputType.getDimSize(3) != 4)
    return emitOpError("expected trailing dimensions 4x4");
  if (getIterations() <= 0)
    return emitOpError("iterations must be positive");
  auto axes = getAxesAttr();
  if (!axes)
    return emitOpError("axes must be the alternating pair [2, 3]");
  ArrayRef<int64_t> axisValues = axes.asArrayRef();
  if (axisValues.size() != 2 || axisValues[0] != 2 || axisValues[1] != 3)
    return emitOpError("axes must be the alternating pair [2, 3]");
  const int64_t epsilonBits = getEpsilonBits();
  if (epsilonBits < 0 || epsilonBits > 0xffff)
    return emitOpError("epsilon_bits must fit in a binary16 value");
  const uint16_t epsilon = static_cast<uint16_t>(epsilonBits);
  if ((epsilon & 0x8000u) != 0 || (epsilon & 0x7fffu) == 0 ||
      (epsilon & 0x7c00u) == 0x7c00u)
    return emitOpError("epsilon_bits must encode a finite positive value");
  return success();
}

MutableOperandRange ReduceProductOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void ReduceProductOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// WinogradConvOp: ins(input, weights, bias, residual), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange WinogradConvOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void WinogradConvOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult ReduceProductOp::verify() {
  if (failed(verifyDpsComputeOp(*this, {getLhs(), getRhs(), getOutput()},
                                /*numInits=*/1)))
    return failure();
  auto lhsType = cast<ShapedType>(getLhs().getType());
  auto rhsType = cast<ShapedType>(getRhs().getType());
  auto outputType = cast<ShapedType>(getOutput().getType());
  Type elementType = lhsType.getElementType();
  if ((!elementType.isF16() && !elementType.isF32()) ||
      rhsType.getElementType() != elementType ||
      outputType.getElementType() != elementType)
    return emitOpError("expected lhs, rhs and output of one element type, "
                       "f16 or f32");
  if (!lhsType.hasStaticShape() || !rhsType.hasStaticShape() ||
      !outputType.hasStaticShape())
    return emitOpError("expected static shapes");
  if (getMean() != 0 && getMean() != 1)
    return emitOpError("mean must be 0 (sum) or 1 (mean)");

  SmallVector<int64_t> shape;
  if (!OpTrait::util::getBroadcastedShape(lhsType.getShape(),
                                          rhsType.getShape(), shape))
    return emitOpError("lhs and rhs do not broadcast");
  int64_t rank = static_cast<int64_t>(shape.size());
  ArrayRef<int64_t> axes = getReducedAxes();
  if (axes.empty())
    return emitOpError("reduced_axes must not be empty");
  for (auto [index, axis] : llvm::enumerate(axes))
    if (axis < 0 || axis >= rank ||
        axis != axes.front() + static_cast<int64_t>(index))
      return emitOpError("reduced_axes must be ascending, adjacent axes of "
                         "the broadcast shape");
  // Along the reduced run an operand is either the broadcast shape or 1s.
  for (ShapedType type : {lhsType, rhsType}) {
    int64_t lead = rank - type.getRank();
    bool full = true, unit = true;
    for (int64_t axis : axes) {
      int64_t extent = axis < lead ? 1 : type.getDimSize(axis - lead);
      full &= extent == shape[axis];
      unit &= extent == 1;
    }
    if (!full && !unit)
      return emitOpError("along reduced_axes an operand has the broadcast "
                         "extents or extent 1 throughout");
  }
  SmallVector<int64_t> expected;
  for (int64_t axis = 0; axis < rank; ++axis) {
    if (!llvm::is_contained(axes, axis))
      expected.push_back(shape[axis]);
    else if (getKeepdims() != 0)
      expected.push_back(1);
  }
  if (outputType.getShape() != ArrayRef<int64_t>(expected))
    return emitOpError("output shape does not match the reduced broadcast "
                       "shape");
  return success();
}

//===----------------------------------------------------------------------===//
// QAddOp: ins(lhs, rhs), outs(output)
// Quantized elementwise add with integrated QDQ scales and zero points
//===----------------------------------------------------------------------===//

MutableOperandRange QAddOp::getDpsInitsMutable() { return getOutputMutable(); }

void QAddOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// QMulOp: ins(lhs, rhs), outs(output)
// Quantized elementwise mul with integrated QDQ scales and zero points
//===----------------------------------------------------------------------===//

MutableOperandRange QMulOp::getDpsInitsMutable() { return getOutputMutable(); }

void QMulOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// QConvOp: quantized ins(input, weights, scales, zero-points, [bias]),
// outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange QConvOp::getDpsInitsMutable() { return getOutputMutable(); }

void QConvOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// QLinearConvOp: onnx.QLinearConv, 8-bit grouped 2D
//===----------------------------------------------------------------------===//

MutableOperandRange QLinearConvOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void QLinearConvOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

static bool isEightBitInt(Type type) {
  auto integer = dyn_cast<IntegerType>(type);
  return integer && integer.getWidth() == 8;
}

// The activation types the integer anchors lower: rocMLIR takes signless i8,
// and HipToTosa rebiases ui8 to it. A signed si8 has no lowering.
static bool isAnchorByte(Type type) {
  return type.isSignlessInteger(8) || type.isUnsignedInteger(8);
}

// Two extents agree when either is dynamic or both are equal.
static bool extentsAgree(int64_t a, int64_t b) {
  return ShapedType::isDynamic(a) || ShapedType::isDynamic(b) || a == b;
}

// The static sizes of dim `dim` across `types` are all equal; dynamic ones
// are skipped. Unlike extentsAgree against one reference, a dynamic reference
// does not let two other static sizes differ.
static bool staticDimsAgree(ArrayRef<ShapedType> types, int64_t dim) {
  std::optional<int64_t> size;
  for (ShapedType t : types) {
    if (t.isDynamicDim(dim))
      continue;
    if (size && *size != t.getDimSize(dim))
      return false;
    size = t.getDimSize(dim);
  }
  return true;
}

static LogicalResult verifyPositivePair(Operation *op, ArrayAttr attr,
                                        StringRef name) {
  if (attr.size() != 2)
    return op->emitOpError() << name << " must have 2 entries";
  for (Attribute entry : attr) {
    auto intAttr = dyn_cast<IntegerAttr>(entry);
    if (!intAttr || intAttr.getInt() <= 0)
      return op->emitOpError() << name << " entries must be positive";
  }
  return success();
}

static LogicalResult verifyQuantParam(QLinearConvOp op, Value scale, Value zp,
                                      Type storage, StringRef name) {
  auto scaleType = dyn_cast<ShapedType>(scale.getType());
  auto zpType = dyn_cast<ShapedType>(zp.getType());
  if (!scaleType || !zpType || !scaleType.hasRank() || !zpType.hasRank() ||
      scaleType.getRank() > 1 || zpType.getRank() > 1)
    return op.emitOpError()
           << name << " scale and zero point must be rank 0 or 1";
  if (!scaleType.getElementType().isF32())
    return op.emitOpError() << name << " scale must be f32";
  if (zpType.getElementType() != storage)
    return op.emitOpError()
           << name
           << " zero point element type must match the quantized tensor";
  return success();
}

LogicalResult QLinearConvOp::verify() {
  auto inputType = dyn_cast<ShapedType>(getInput().getType());
  auto weightsType = dyn_cast<ShapedType>(getWeights().getType());
  auto outputType = dyn_cast<ShapedType>(getOutput().getType());
  if (!inputType || !weightsType || !outputType || !inputType.hasRank() ||
      !weightsType.hasRank() || !outputType.hasRank() ||
      inputType.getRank() != 4 || weightsType.getRank() != 4 ||
      outputType.getRank() != 4)
    return emitOpError("input, weights, and output must be rank 4");

  if (!isEightBitInt(inputType.getElementType()) ||
      !isEightBitInt(weightsType.getElementType()) ||
      !isEightBitInt(outputType.getElementType()))
    return emitOpError("input, weights, and output must be 8-bit integers");

  if (failed(verifyQuantParam(*this, getInputScale(), getInputZeroPoint(),
                              inputType.getElementType(), "input")))
    return failure();
  if (failed(verifyQuantParam(*this, getWeightScale(), getWeightZeroPoint(),
                              weightsType.getElementType(), "weight")))
    return failure();
  if (failed(verifyQuantParam(*this, getOutputScale(), getOutputZeroPoint(),
                              outputType.getElementType(), "output")))
    return failure();

  if (Value bias = getBias()) {
    auto biasType = dyn_cast<ShapedType>(bias.getType());
    if (!biasType || !biasType.hasRank() || biasType.getRank() != 1 ||
        !biasType.getElementType().isInteger(32))
      return emitOpError("bias must be rank-1 i32");
  }

  if (failed(verifyPositivePair(*this, getKernelShape(), "kernel_shape")) ||
      failed(verifyPositivePair(*this, getStrides(), "strides")) ||
      failed(verifyPositivePair(*this, getDilations(), "dilations")))
    return failure();
  if (getPads().size() != 4)
    return emitOpError("pads must have 4 entries");
  for (Attribute entry : getPads()) {
    if (!isa<IntegerAttr>(entry))
      return emitOpError("pads entries must be integers");
  }
  if (getGroup() < 1)
    return emitOpError("group must be positive");
  return success();
}

//===----------------------------------------------------------------------===//
// QuantConvOp: i8 x i8 -> i32 grouped 2D convolution
//===----------------------------------------------------------------------===//

MutableOperandRange QuantConvOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void QuantConvOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult QuantConvOp::verify() {
  if (failed(verifyDpsComputeOp(*this, {getInput(), getWeights(), getOutput()},
                                /*numInits=*/1)))
    return failure();
  auto inputType = dyn_cast<ShapedType>(getInput().getType());
  auto weightsType = dyn_cast<ShapedType>(getWeights().getType());
  auto outputType = dyn_cast<ShapedType>(getOutput().getType());
  if (!inputType || !weightsType || !outputType || !inputType.hasRank() ||
      !weightsType.hasRank() || !outputType.hasRank() ||
      inputType.getRank() != 4 || weightsType.getRank() != 4 ||
      outputType.getRank() != 4)
    return emitOpError("input, weights, and output must be rank 4");
  if (!isAnchorByte(inputType.getElementType()))
    return emitOpError("input must be i8 or ui8");
  if (!weightsType.getElementType().isSignlessInteger(8))
    return emitOpError("weights must be i8");
  if (!outputType.getElementType().isSignlessInteger(32))
    return emitOpError("output must be i32");
  if (failed(verifyPositivePair(*this, getKernelShape(), "kernel_shape")) ||
      failed(verifyPositivePair(*this, getStrides(), "strides")) ||
      failed(verifyPositivePair(*this, getDilations(), "dilations")))
    return failure();
  if (getPads().size() != 4 || llvm::any_of(getPads(), [](Attribute entry) {
        auto intAttr = dyn_cast<IntegerAttr>(entry);
        return !intAttr || intAttr.getInt() < 0;
      }))
    return emitOpError("pads must have 4 non-negative entries");
  int64_t group = getGroup();
  if (group < 1)
    return emitOpError("group must be positive");

  // The rules of the HipToTosa lowering, for the extents that are static.
  ArrayRef<int64_t> in = inputType.getShape();
  ArrayRef<int64_t> w = weightsType.getShape();
  ArrayRef<int64_t> out = outputType.getShape();
  auto divides = [&](int64_t extent) {
    return ShapedType::isDynamic(extent) || extent % group == 0;
  };
  if (!divides(in[1]) || !divides(out[1]))
    return emitOpError("input and output channels must be divisible by group");
  if (!ShapedType::isDynamic(in[1]) && !extentsAgree(w[1], in[1] / group))
    return emitOpError("weight input channels must equal C / group");
  if (!extentsAgree(in[0], out[0]) || !extentsAgree(w[0], out[1]))
    return emitOpError("batch or output channels disagree");
  for (int64_t dim : llvm::seq<int64_t>(2)) {
    int64_t kernel = cast<IntegerAttr>(getKernelShape()[dim]).getInt();
    if (!extentsAgree(w[dim + 2], kernel))
      return emitOpError("kernel_shape disagrees with the weight tensor");
    if (ShapedType::isDynamic(in[dim + 2]) ||
        ShapedType::isDynamic(out[dim + 2]))
      continue;
    int64_t stride = cast<IntegerAttr>(getStrides()[dim]).getInt();
    int64_t dilation = cast<IntegerAttr>(getDilations()[dim]).getInt();
    int64_t span = in[dim + 2] - 1 +
                   cast<IntegerAttr>(getPads()[dim]).getInt() +
                   cast<IntegerAttr>(getPads()[dim + 2]).getInt() -
                   (kernel - 1) * dilation;
    if (span < 0 || span / stride + 1 != out[dim + 2])
      return emitOpError("output shape disagrees with the convolution window");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// QLinearMatMulOp: onnx.QLinearMatMul, rank-2 8-bit
//===----------------------------------------------------------------------===//

MutableOperandRange QLinearMatMulOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void QLinearMatMulOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

// `axisExtent` is 1 for a per-tensor parameter. For B it is N, so the scale
// and zero point may each be one element or one value per output column.
static LogicalResult verifyQuantParam(QLinearMatMulOp op, Value scale, Value zp,
                                      Type storage, StringRef name,
                                      int64_t axisExtent) {
  auto scaleType = dyn_cast<ShapedType>(scale.getType());
  auto zpType = dyn_cast<ShapedType>(zp.getType());
  if (!scaleType || !zpType || !scaleType.hasRank() || !zpType.hasRank() ||
      scaleType.getRank() > 1 || zpType.getRank() > 1)
    return op.emitOpError()
           << name << " scale and zero point must be rank 0 or 1";
  if (!scaleType.getElementType().isF32())
    return op.emitOpError() << name << " scale must be f32";
  if (zpType.getElementType() != storage)
    return op.emitOpError()
           << name
           << " zero point element type must match the quantized tensor";
  auto fits = [&](int64_t count) { return count == 1 || count == axisExtent; };
  if (axisExtent == 1) {
    if (!scaleType.hasStaticShape() || !zpType.hasStaticShape() ||
        scaleType.getNumElements() != 1 || zpType.getNumElements() != 1)
      return op.emitOpError()
             << name << " scale and zero point must be a single element";
    return success();
  }
  if (!scaleType.hasStaticShape() || !zpType.hasStaticShape() ||
      !fits(scaleType.getNumElements()) || !fits(zpType.getNumElements()))
    return op.emitOpError()
           << name
           << " scale and zero point must be one element or one value per "
              "column";
  return success();
}

LogicalResult QLinearMatMulOp::verify() {
  auto aType = dyn_cast<ShapedType>(getA().getType());
  auto bType = dyn_cast<ShapedType>(getB().getType());
  auto yType = dyn_cast<ShapedType>(getOutput().getType());
  if (!aType || !bType || !yType || !aType.hasRank() || !bType.hasRank() ||
      !yType.hasRank() || aType.getRank() != 2 || bType.getRank() != 2 ||
      yType.getRank() != 2)
    return emitOpError("a, b, and output must be rank 2");
  // b is the weight and must be static: N and K come from it. a's M and K and
  // the output's M may be dynamic; the runtime reads them from the memref.
  if (!bType.hasStaticShape())
    return emitOpError("b must have a static shape");

  int64_t k = bType.getDimSize(0);
  int64_t n = bType.getDimSize(1);
  if (k < 1 || n < 1)
    return emitOpError("K and N must be positive");
  if (!aType.isDynamicDim(0) && aType.getDimSize(0) < 1)
    return emitOpError("M must be positive");
  if (!aType.isDynamicDim(1) && aType.getDimSize(1) != k)
    return emitOpError("b rows must equal a columns");
  if (yType.getDimSize(1) != n)
    return emitOpError("output shape must be [M, N]");
  // A dynamic M of a with a static output M cannot be checked at run time.
  if (aType.isDynamicDim(0) ? !yType.isDynamicDim(0)
                            : (!yType.isDynamicDim(0) &&
                               aType.getDimSize(0) != yType.getDimSize(0)))
    return emitOpError("output shape must be [M, N]");

  if (!isEightBitInt(aType.getElementType()) ||
      !isEightBitInt(bType.getElementType()) ||
      !isEightBitInt(yType.getElementType()))
    return emitOpError("a, b, and output must be 8-bit integers");

  if (failed(verifyQuantParam(*this, getAScale(), getAZeroPoint(),
                              aType.getElementType(), "a", /*axisExtent=*/1)) ||
      failed(verifyQuantParam(*this, getBScale(), getBZeroPoint(),
                              bType.getElementType(), "b", n)) ||
      failed(verifyQuantParam(*this, getYScale(), getYZeroPoint(),
                              yType.getElementType(), "y", /*axisExtent=*/1)))
    return failure();
  return success();
}

//===----------------------------------------------------------------------===//
// QuantMatmulOp: i8 x i8 -> i32 rank-2 matrix product
//===----------------------------------------------------------------------===//

MutableOperandRange QuantMatmulOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void QuantMatmulOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult QuantMatmulOp::verify() {
  if (failed(verifyDpsComputeOp(*this, {getA(), getB(), getOutput()},
                                /*numInits=*/1)))
    return failure();
  auto aType = dyn_cast<ShapedType>(getA().getType());
  auto bType = dyn_cast<ShapedType>(getB().getType());
  auto outputType = dyn_cast<ShapedType>(getOutput().getType());
  if (!aType || !bType || !outputType || !aType.hasRank() || !bType.hasRank() ||
      !outputType.hasRank() || aType.getRank() != 2 || bType.getRank() != 2 ||
      outputType.getRank() != 2)
    return emitOpError("a, b, and output must be rank 2");
  if (!isAnchorByte(aType.getElementType()))
    return emitOpError("a must be i8 or ui8");
  if (!bType.getElementType().isSignlessInteger(8))
    return emitOpError("b must be i8");
  if (!outputType.getElementType().isSignlessInteger(32))
    return emitOpError("output must be i32");
  if (!extentsAgree(bType.getDimSize(0), aType.getDimSize(1)))
    return emitOpError("b rows must equal a columns");
  if (!extentsAgree(outputType.getDimSize(0), aType.getDimSize(0)) ||
      !extentsAgree(outputType.getDimSize(1), bType.getDimSize(1)))
    return emitOpError("output shape must be [M, N]");
  return success();
}

//===----------------------------------------------------------------------===//
// QLpNormalizationOp: quantized ins(input), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange QLpNormalizationOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void QLpNormalizationOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// QSigmoidOp: quantized ins(input), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange QSigmoidOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void QSigmoidOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// HipblasltMatmulOp: ins(A, B), outs(C)
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// MatmulOp: ins(A, B), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange MatmulOp::getDpsInitsMutable() {
  // 0=ctx, 1=A, 2=B, 3=output
  return getOutputMutable();
}

void MatmulOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

static LogicalResult verifyDenseGemmDtypes(Operation *op, Value a, Value b,
                                           Value output) {
  Type input = getElementTypeOrSelf(a.getType());
  Type other = getElementTypeOrSelf(b.getType());
  Type result = getElementTypeOrSelf(output.getType());
  if (input != other)
    return op->emitOpError("GEMM inputs must have the same dtype");
  if (result != input && !((input.isF16() || input.isBF16()) && result.isF32()))
    return op->emitOpError(
        "GEMM output must match the input dtype or be f32 for f16/bf16 inputs");
  return success();
}

LogicalResult MatmulOp::verify() {
  // First the cross-cutting DPS contract (all-tensor-or-all-memref +
  // result-count parity); failures here also rule out bogus operand types,
  // so the matmul shape check below can rely on detail::getShapeOf().
  if (failed(verifyDpsComputeOp(*this, {getA(), getB(), getOutput()},
                                /*numInits=*/1)))
    return failure();

  // A half-precision B by f32 A is widened to f32: the product is f32.
  // Otherwise the dense GEMM dtype contract applies: A and B share their
  // element type, and the output is that type or f32 for f16/bf16 inputs.
  if (hasWidenedB()) {
    if (!getElementTypeOrSelf(getOutput()).isF32())
      return emitOpError("an f16 or bf16 B by an f32 A requires an f32 output");
  } else if (failed(
                 verifyDenseGemmDtypes(*this, getA(), getB(), getOutput()))) {
    return failure();
  }

  return mlir::hip::verifyHipOpShape(*this, [&] {
    return mlir::hip::inferMatmulShape(
        detail::getShapeOf(getA()), detail::getShapeOf(getB()),
        [&]() { return this->emitOpError(); }, getTransA(), getTransB());
  });
}

// `MatmulOp::reifyResultShapes` lives in
// `lib/Dialect/Hip/IR/HipReifyResultShapesImpl.cpp`. See the header banner in
// that file and `docs/design/hip-shape-inference.md` for the rationale.

//===----------------------------------------------------------------------===//
// QMatMulOp: ins(A, B, [B_scales, B_zero_points]), outs(Y)
// Quantized matrix multiplication with integrated QDQ scales and zero points
//===----------------------------------------------------------------------===//

MutableOperandRange QMatMulOp::getDpsInitsMutable() { return getYMutable(); }

void QMatMulOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult QMatMulOp::verify() {
  // SameVariadicOperandSize splits the two optional operands by operand count
  // alone and ODS emits no check for it, so an odd count would silently make
  // getY() read B_scales. 4 operands is the per-tensor form, 6 the per-column
  // one; nothing in between is meaningful.
  unsigned numOperands = getNumOperands();
  if (numOperands != 4 && numOperands != 6)
    return emitOpError("expected 4 operands for per-tensor B or 6 for "
                       "per-column B, got ")
           << numOperands;

  // The optional B_scales / B_zero_points join the tensor-vs-memref mode check
  // (that is all `dataOperands` drives); they are not DPS inits.
  SmallVector<Value, 5> dataOperands{getA(), getB()};
  if (getBScales())
    dataOperands.push_back(getBScales());
  if (getBZeroPoints())
    dataOperands.push_back(getBZeroPoints());
  dataOperands.push_back(getY());
  if (failed(verifyDpsComputeOp(*this, dataOperands, /*numInits=*/1)))
    return failure();

  // Per-tensor and per-column B are alternatives, not layers: the lowering
  // folds one coefficient in the first case and passes a device array in the
  // second, so a mixture has no meaning.
  if (getBScales()) {
    if (getBScaleAttr() || getBZeroPointAttr())
      return emitOpError("per-column B quantization must not also carry the "
                         "B_scale / B_zero_point attributes");
    if (!getBQuantAxis())
      return emitOpError("per-column B quantization requires B_quant_axis");
  } else {
    if (!getBScaleAttr() || !getBZeroPointAttr())
      return emitOpError("per-tensor B quantization requires both the B_scale "
                         "and B_zero_point attributes");
    if (getBQuantAxis())
      return emitOpError("B_quant_axis only describes the B_scales / "
                         "B_zero_points operands");
  }

  auto bType = dyn_cast<ShapedType>(getB().getType());
  if (!bType || !bType.hasRank())
    return emitOpError("B must be ranked");
  Type bElemType = bType.getElementType();

  // A packed operand keeps its logical element count and an 8-bit element
  // type, so the packing is only expressible as this flag over 8-bit storage.
  if (getPackedInt4() && !bElemType.isInteger(8))
    return emitOpError("packed_int4 requires 8-bit B storage, got ")
           << bElemType;

  if (getBScales()) {
    // transB swaps B's trailing two extents, so the column axis moves with it.
    int64_t rank = bType.getRank();
    if (rank < 2)
      return emitOpError("per-column B quantization requires a rank-2 or "
                         "higher B");
    int64_t columnAxis = getTransB() ? rank - 2 : rank - 1;
    if (*getBQuantAxis() != columnAxis)
      return emitOpError("B_quant_axis must name B's column axis ")
             << columnAxis << ", got " << *getBQuantAxis();

    auto scalesType = cast<ShapedType>(getBScales().getType());
    auto zeroPointsType = cast<ShapedType>(getBZeroPoints().getType());
    if (!scalesType.hasRank() || scalesType.getRank() != 1 ||
        !zeroPointsType.hasRank() || zeroPointsType.getRank() != 1)
      return emitOpError("B_scales and B_zero_points must be rank 1");
    if (!scalesType.getElementType().isF32())
      return emitOpError("B_scales must be f32, got ")
             << scalesType.getElementType();
    // ONNX guarantees zero_point.dtype == x.dtype, so one storage type
    // describes both weight buffers and one packed_int4 flag covers both.
    if (zeroPointsType.getElementType() != bElemType)
      return emitOpError("B_zero_points element type must match B's, got ")
             << zeroPointsType.getElementType() << " and " << bElemType;

    int64_t columns = bType.getDimSize(columnAxis);
    auto verifyLength = [&](StringRef name, ShapedType type) -> LogicalResult {
      int64_t length = type.getDimSize(0);
      if (ShapedType::isDynamic(columns) || ShapedType::isDynamic(length) ||
          length == columns)
        return success();
      return emitOpError(name) << " must hold one value per B column ("
                               << columns << "), got " << length;
    };
    if (failed(verifyLength("B_scales", scalesType)) ||
        failed(verifyLength("B_zero_points", zeroPointsType)))
      return failure();
  }

  return mlir::hip::verifyHipOpShape(*this, [&] {
    return mlir::hip::inferMatmulShape(
        detail::getShapeOf(getA()), detail::getShapeOf(getB()),
        [&]() { return this->emitOpError(); }, getTransA(), getTransB());
  });
}

// `QMatMulOp::reifyResultShapes` lives in
// `lib/Dialect/Hip/IR/HipReifyResultShapesImpl.cpp`.

//===----------------------------------------------------------------------===//
// QGemmOp: ins(A, B, [B_scales, B_zero_points], [C]), outs(Y)
// Quantized ONNX Gemm with integrated QDQ scales, zero points and bias
//===----------------------------------------------------------------------===//

MutableOperandRange QGemmOp::getDpsInitsMutable() { return getYMutable(); }

void QGemmOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult QGemmOp::verify() {
  SmallVector<Value> dataOperands{getA(), getB()};
  if (Value bScales = getBScales())
    dataOperands.push_back(bScales);
  if (Value bZeroPoints = getBZeroPoints())
    dataOperands.push_back(bZeroPoints);
  if (Value c = getC())
    dataOperands.push_back(c);
  dataOperands.push_back(getY());
  if (failed(verifyDpsComputeOp(*this, dataOperands, /*numInits=*/1)))
    return failure();

  ArrayRef<int64_t> aShape = detail::getShapeOf(getA());
  ArrayRef<int64_t> bShape = detail::getShapeOf(getB());
  if (aShape.size() != 2 || bShape.size() != 2)
    return emitOpError("expected rank-2 A and B operands");
  if (Value c = getC()) {
    if (detail::getShapeOf(c).size() > 2)
      return emitOpError("expected C to be broadcastable to [M, N]");
  }

  // A 4-bit B keeps an 8-bit element type and its logical shape; the packing is
  // defined against the storage width, so that width is what gets checked.
  Type bElemType = cast<ShapedType>(getB().getType()).getElementType();
  if (!bElemType.isInteger(8))
    return emitOpError("expected 8-bit integer storage for B, got ")
           << bElemType;
  if (getBBits() != 4 && getBBits() != 8)
    return emitOpError("B_bits must be 4 or 8, got ") << getBBits();

  // Per-channel quantization needs both halves: the kernel indexes a scale and
  // a zero point by the same N, and neither has a meaningful stand-in.
  if (static_cast<bool>(getBScales()) != static_cast<bool>(getBZeroPoints()))
    return emitOpError(
        "B_scales and B_zero_points must be given together or not at all");

  if (Value bScales = getBScales()) {
    Value bZeroPoints = getBZeroPoints();
    ArrayRef<int64_t> scaleShape = detail::getShapeOf(bScales);
    ArrayRef<int64_t> zpShape = detail::getShapeOf(bZeroPoints);
    if (scaleShape.size() != 1 || zpShape.size() != 1)
      return emitOpError("expected rank-1 B_scales and B_zero_points");
    if (!cast<ShapedType>(bScales.getType()).getElementType().isF32())
      return emitOpError("expected f32 B_scales");
    // ONNX guarantees zero_point.dtype == x.dtype, which is also what lets one
    // B_bits describe both buffers.
    if (cast<ShapedType>(bZeroPoints.getType()).getElementType() != bElemType)
      return emitOpError("B_zero_points element type must match B's");

    int64_t n = bShape[getTransB() ? 0 : 1];
    if (!ShapedType::isDynamic(n)) {
      if (!ShapedType::isDynamic(scaleShape[0]) && scaleShape[0] != n)
        return emitOpError("B_scales must hold one value per N (")
               << n << "), got " << scaleShape[0];
      if (!ShapedType::isDynamic(zpShape[0]) && zpShape[0] != n)
        return emitOpError("B_zero_points must hold one value per N (")
               << n << "), got " << zpShape[0];
    }
  }

  return mlir::hip::verifyHipOpShape(
      *this, [&]() -> FailureOr<SmallVector<int64_t>> {
        return SmallVector<int64_t>{aShape[getTransA() ? 1 : 0],
                                    bShape[getTransB() ? 0 : 1]};
      });
}

// `QGemmOp::reifyResultShapes` lives in
// `lib/Dialect/Hip/IR/HipReifyResultShapesImpl.cpp`.

//===----------------------------------------------------------------------===//
// RmsNormOp: ins(input, scale), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange RmsNormOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void RmsNormOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult RmsNormOp::verify() {
  return verifyDpsComputeOp(*this, {getInput(), getScale(), getOutput()},
                            /*numInits=*/1);
}

//===----------------------------------------------------------------------===//
// SkipRmsNormOp: ins(input, skip, gamma, [bias])  outs(...variadic...)
//===----------------------------------------------------------------------===//

MutableOperandRange SkipRmsNormOp::getDpsInitsMutable() {
  // outputs and quant_outputs are adjacent segments; together they are the
  // inits, tied to results in that order.
  OperandRange outs = getOutputs();
  return MutableOperandRange(getOperation(), outs.getBeginOperandIndex(),
                             outs.size() + getQuantOutputs().size());
}

void SkipRmsNormOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

// 0 or 2 quant_outputs with a 32-element block: an i8 copy shaped like
// `source` and f32 scales with one entry per 32-element run of its last axis.
// The kernels write both with the source's row stride and no bounds check,
// and always in 32-element groups, so another block size would size a_scale
// for fewer entries than they write. `allowQ8_1`: the operation's lowering
// also takes one quant_output, `source` as Q8_1 blocks.
template <typename OpT>
static LogicalResult verifyQuantOutputs(OpT op, Value source,
                                        bool allowQ8_1 = false) {
  size_t numQuant = op.getQuantOutputs().size();
  if (numQuant > 2 || (numQuant == 1 && !allowQ8_1))
    return op.emitOpError(allowQ8_1 ? "expected 0, 1 (Q8_1 blocks) or 2 "
                                      "quant_outputs (a_quant, a_scale), got "
                                    : "expected 0 or 2 quant_outputs (a_quant, "
                                      "a_scale), got ")
           << numQuant;
  if (numQuant == 0)
    return success();
  if (numQuant == 1) {
    // Q8_1 blocks of 32 values (hip/kquant_abi.h) of an F32 output.
    auto src = dyn_cast<ShapedType>(source.getType());
    auto blocks = dyn_cast<ShapedType>(op.getQuantOutputs()[0].getType());
    if (op.getQuantBlockSize() != 32 || !src || !src.hasRank() ||
        src.getRank() < 1 || !src.getElementType().isF32() || !blocks ||
        !blocks.hasRank() || !blocks.getElementType().isUnsignedInteger(8))
      return op.emitOpError("a Q8_1 quant_output must be ui8 blocks of an "
                            "f32 output, quant_block_size 32");
    const int64_t width = src.getShape().back();
    if (!ShapedType::isDynamic(width) && width % 32 != 0)
      return op.emitOpError("Q8_1 quantized width ")
             << width << " is not a multiple of 32";
    if (src.hasStaticShape() && blocks.hasStaticShape() &&
        blocks.getNumElements() != src.getNumElements() / 32 * 36)
      return op.emitOpError("a Q8_1 quant_output must hold 36 bytes per 32 "
                            "values of the output it quantizes");
    return success();
  }
  int64_t block = op.getQuantBlockSize();
  if (block != 32)
    return op.emitOpError("quant_outputs require quant_block_size 32, got ")
           << block;
  auto src = dyn_cast<ShapedType>(source.getType());
  auto quant = dyn_cast<ShapedType>(op.getQuantOutputs()[0].getType());
  auto scale = dyn_cast<ShapedType>(op.getQuantOutputs()[1].getType());
  if (!src || !src.hasRank() || src.getRank() < 1 || !quant ||
      !quant.hasRank() || !scale || !scale.hasRank())
    return op.emitOpError("quant_outputs and the output they copy must be "
                          "ranked");
  if (!quant.getElementType().isInteger(8) ||
      failed(verifyCompatibleShape(quant.getShape(), src.getShape())))
    return op.emitOpError("a_quant must be i8 shaped like the output it "
                          "quantizes");
  SmallVector<int64_t> scaleShape(src.getShape());
  int64_t width = scaleShape.back();
  if (!ShapedType::isDynamic(width)) {
    if (width % block != 0)
      return op.emitOpError("quantized width ")
             << width << " is not a multiple of quant_block_size " << block;
    scaleShape.back() = width / block;
  }
  if (!scale.getElementType().isF32() ||
      failed(verifyCompatibleShape(scale.getShape(), scaleShape)))
    return op.emitOpError("a_scale must be f32 with one entry per "
                          "quant_block_size run of the quantized output");
  return success();
}

LogicalResult SkipRmsNormOp::verify() {
  if (getOutputs().empty())
    return emitOpError("expected at least one output");
  if (getRoundSum() && !getQuantOutputs().empty())
    return emitOpError("round_sum excludes quant_outputs");
  return verifyQuantOutputs(*this, getOutputs()[0]);
}

//===----------------------------------------------------------------------===//
// SkipLayerNormOp: ins(input, skip, gamma, [beta], [bias])
//                  outs(output, [input_skip_bias_sum])
//===----------------------------------------------------------------------===//

MutableOperandRange SkipLayerNormOp::getDpsInitsMutable() {
  return getOutputsMutable();
}

void SkipLayerNormOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult SkipLayerNormOp::verify() {
  unsigned numOutputs = getOutputs().size();
  if (numOutputs < 1 || numOutputs > 2)
    return emitOpError("expected 1 or 2 output buffers (output, "
                       "[input_skip_bias_sum]), got ")
           << numOutputs;
  SmallVector<Value> dataOperands{getInput(), getSkip(), getGamma()};
  if (Value b = getBeta())
    dataOperands.push_back(b);
  if (Value b = getBias())
    dataOperands.push_back(b);
  for (Value out : getOutputs())
    dataOperands.push_back(out);

  // The runtime reads every operand as the input's element type, f16 or f32,
  // and takes gamma's element count as the row length. With quantized I/O
  // the two inputs and the one output hold codes of one integer type and
  // gamma, beta and bias are fp32.
  auto inputType = cast<ShapedType>(getInput().getType());
  Type elemType = inputType.getElementType();
  if (getQdqIo(getOperation())) {
    if (numOutputs != 1)
      return emitOpError("with qdq_* attributes has one output");
    for (Value v : {getGamma(), getBeta(), getBias()})
      if (v && !cast<ShapedType>(v.getType()).getElementType().isF32())
        return emitOpError(
            "with qdq_* attributes takes fp32 gamma, beta and bias");
  } else {
    if (!elemType.isF16() && !elemType.isF32())
      return emitOpError("expected f16 or f32 elements, got ") << elemType;
    for (Value v : dataOperands)
      if (cast<ShapedType>(v.getType()).getElementType() != elemType)
        return emitOpError("expected all operands to have element type ")
               << elemType;
  }
  if (failed(verifyQdqIo(getOperation(), getInput(), getOutputs().front())) ||
      failed(verifyQdqSecondInput(getOperation(), getInput(), getSkip())))
    return failure();
  // The kernel writes each output with the input's element count.
  if (inputType.hasRank()) {
    for (Value out : getOutputs()) {
      auto type = cast<ShapedType>(out.getType());
      if (!type.hasRank() ||
          failed(verifyCompatibleShape(inputType.getShape(), type.getShape())))
        return emitOpError("expected the outputs to have the input shape");
    }
  }
  if (inputType.hasRank() && inputType.getRank() >= 1) {
    int64_t hidden = inputType.getDimSize(inputType.getRank() - 1);
    for (Value v : {getGamma(), getBeta(), getBias()}) {
      if (!v)
        continue;
      auto type = cast<ShapedType>(v.getType());
      if (!ShapedType::isDynamic(hidden) && type.hasStaticShape() &&
          type.getNumElements() != hidden)
        return emitOpError("expected gamma / beta / bias to hold ")
               << hidden << " elements (the last input dimension)";
    }
  }
  return verifyDpsComputeOp(*this, dataOperands, /*numInits=*/numOutputs);
}

//===----------------------------------------------------------------------===//
// LayerNormOp: ins(input, scale, [bias]) outs(output, [mean, [inv_std]])
//===----------------------------------------------------------------------===//

MutableOperandRange LayerNormOp::getDpsInitsMutable() {
  return getOutputsMutable();
}

void LayerNormOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult LayerNormOp::verify() {
  // Outputs cardinality must be 1, 2, or 3 (output, [mean], [inv_std]).
  unsigned numOutputs = getOutputs().size();
  if (numOutputs < 1 || numOutputs > 3)
    return emitOpError("expected 1 to 3 output buffers (output, [mean, "
                       "[inv_std]]), got ")
           << numOutputs;

  // Defer the all-tensor-or-all-memref consistency check to the shared helper
  // so this op behaves like the rest of the DPS family.
  SmallVector<Value> dataOperands;
  dataOperands.push_back(getInput());
  dataOperands.push_back(getScale());
  if (Value b = getBias())
    dataOperands.push_back(b);
  for (Value out : getOutputs())
    dataOperands.push_back(out);
  if (failed(verifyDpsComputeOp(*this, dataOperands, /*numInits=*/numOutputs)))
    return failure();
  // Quantized I/O covers the normalized rows: no quantized mean / inv_std.
  if (getQdqIo(getOperation()) && numOutputs != 1)
    return emitOpError("with qdq_* attributes has one output");
  return verifyQdqIo(getOperation(), getInput(), getOutputs().front());
}

//===----------------------------------------------------------------------===//
// InstanceNormOp: ins(input, scale, bias), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange InstanceNormOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void InstanceNormOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult InstanceNormOp::verify() {
  SmallVector<Value> dataOperands{getInput(), getScale(), getBias(),
                                  getOutput()};
  if (failed(verifyDpsComputeOp(*this, dataOperands, /*numInits=*/1)))
    return failure();
  // With quantized I/O the tensor holds codes; scale and bias stay fp32.
  if (getQdqIo(getOperation()))
    for (Value v : {getScale(), getBias()})
      if (!cast<ShapedType>(v.getType()).getElementType().isF32())
        return emitOpError("with qdq_* attributes takes fp32 scale and bias");
  if (failed(verifyQdqIo(getOperation(), getInput(), getOutput())))
    return failure();

  auto rankedShape = [](Type t) -> std::optional<int64_t> {
    if (auto tensor = dyn_cast<RankedTensorType>(t))
      return tensor.getRank();
    if (auto memref = dyn_cast<MemRefType>(t))
      return memref.getRank();
    return std::nullopt;
  };

  auto inputRank = rankedShape(getInput().getType());
  if (!inputRank)
    return emitOpError("expected ranked input of rank >= 3 (N, C, D1, ...)");
  if (*inputRank < 3)
    return emitOpError("expected input rank >= 3 (N, C, D1, ...), got ")
           << *inputRank;

  auto scaleRank = rankedShape(getScale().getType());
  auto biasRank = rankedShape(getBias().getType());
  if (scaleRank && *scaleRank != 1)
    return emitOpError("expected 1-D scale of length C, got rank ")
           << *scaleRank;
  if (biasRank && *biasRank != 1)
    return emitOpError("expected 1-D bias of length C, got rank ") << *biasRank;
  return success();
}

//===----------------------------------------------------------------------===//
// BatchNormOp: ins(input, scale, bias, mean, variance), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange BatchNormOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void BatchNormOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult BatchNormOp::verify() {
  SmallVector<Value> dataOperands{getInput(), getScale(),    getBias(),
                                  getMean(),  getVariance(), getOutput()};
  if (failed(verifyDpsComputeOp(*this, dataOperands, /*numInits=*/1)))
    return failure();
  // With quantized I/O the tensor holds codes; the per-channel vectors stay
  // fp32.
  if (getQdqIo(getOperation()))
    for (Value v : {getScale(), getBias(), getMean(), getVariance()})
      if (!cast<ShapedType>(v.getType()).getElementType().isF32())
        return emitOpError("with qdq_* attributes takes fp32 scale, bias, "
                           "mean and variance");
  if (failed(verifyQdqIo(getOperation(), getInput(), getOutput())))
    return failure();

  auto rankedShape = [](Type t) -> std::optional<int64_t> {
    if (auto tensor = dyn_cast<RankedTensorType>(t))
      return tensor.getRank();
    if (auto memref = dyn_cast<MemRefType>(t))
      return memref.getRank();
    return std::nullopt;
  };

  auto inputRank = rankedShape(getInput().getType());
  if (!inputRank)
    return emitOpError("expected ranked input of rank >= 2 (N, C, ...)");
  if (*inputRank < 2)
    return emitOpError("expected input rank >= 2 (N, C, ...), got ")
           << *inputRank;

  auto expectRank1 = [&](Type type, StringRef name) -> LogicalResult {
    auto rank = rankedShape(type);
    if (rank && *rank != 1)
      return emitOpError("expected 1-D ")
             << name << " of length C, got rank " << *rank;
    return success();
  };
  if (failed(expectRank1(getScale().getType(), "scale")) ||
      failed(expectRank1(getBias().getType(), "bias")) ||
      failed(expectRank1(getMean().getType(), "mean")) ||
      failed(expectRank1(getVariance().getType(), "variance")))
    return failure();
  return success();
}

//===----------------------------------------------------------------------===//
// GroupNormOp: ins(input, scale, bias), residual(r)?, outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange GroupNormOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void GroupNormOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

std::optional<float> GroupNormOp::leakyReluAlpha(Type elementType,
                                                 double slope) {
  APFloat alpha(slope);
  bool losesInfo = false;
  alpha.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven,
                &losesInfo);
  // hip.leaky_relu narrows its slope to f32 for every element type but f64,
  // whose kernel multiplies by the f64 slope.
  if (losesInfo && elementType.isF64())
    return std::nullopt;
  return alpha.convertToFloat();
}

LogicalResult GroupNormOp::verify() {
  SmallVector<Value> dataOperands{getInput(), getScale(), getBias()};
  if (getResidual())
    dataOperands.push_back(getResidual());
  dataOperands.push_back(getOutput());
  if (failed(verifyDpsComputeOp(*this, dataOperands, /*numInits=*/1)))
    return failure();
  // With quantized I/O the tensor holds codes; scale and bias stay fp32.
  if (getQdqIo(getOperation()))
    for (Value v : {getScale(), getBias()})
      if (!cast<ShapedType>(v.getType()).getElementType().isF32())
        return emitOpError("with qdq_* attributes takes fp32 scale and bias");
  if (failed(verifyQdqIo(getOperation(), getInput(), getOutput())))
    return failure();
  // The quantized kernel has the norm's own activations and no residual: a
  // residual would be a second quantized input with its own parameters.
  if (getQdqIo(getOperation()) && (getResidual() || getActivation() > 1))
    return emitOpError("with qdq_* attributes takes no residual and no "
                       "activation other than SiLU");
  // The kernel reads the residual with the output's offsets, so the residual
  // has the input's runtime shape. The two types may still differ in which
  // extents are static: the residual is matched against the norm's result,
  // whose type can be refined past the input's.
  if (getResidual()) {
    auto residualType = cast<ShapedType>(getResidual().getType());
    auto inputType = cast<ShapedType>(getInput().getType());
    if (residualType.getElementType() != inputType.getElementType() ||
        failed(verifyCompatibleShape(residualType.getShape(),
                                     inputType.getShape())))
      return emitOpError("residual type ")
             << residualType << " must have the element type of the input type "
             << inputType << " and a shape compatible with it";
  }

  auto rankedShape = [](Type t) -> std::optional<int64_t> {
    if (auto tensor = dyn_cast<RankedTensorType>(t))
      return tensor.getRank();
    if (auto memref = dyn_cast<MemRefType>(t))
      return memref.getRank();
    return std::nullopt;
  };
  auto shapedType = [](Type t) -> ShapedType {
    if (auto tensor = dyn_cast<RankedTensorType>(t))
      return tensor;
    if (auto memref = dyn_cast<MemRefType>(t))
      return memref;
    return ShapedType();
  };

  auto inputRank = rankedShape(getInput().getType());
  if (!inputRank || *inputRank < 3)
    return emitOpError("expected input rank >= 3, got ")
           << (inputRank ? *inputRank : -1);
  if (getGroups() <= 0)
    return emitOpError("groups must be positive");
  if (getActivation() < 0 || getActivation() > 3)
    return emitOpError("activation must be 0 (none), 1 (SiLU), 2 (ReLU) or "
                       "3 (LeakyReLU)");
  if (getChannelsLast() != 0 && getChannelsLast() != 1)
    return emitOpError("channels_last must be 0 (NCHW) or 1 (NHWC)");

  int64_t channelAxis = getChannelsLast() ? *inputRank - 1 : 1;
  ShapedType inputShaped = shapedType(getInput().getType());
  if (inputShaped && !inputShaped.isDynamicDim(channelAxis)) {
    int64_t channels = inputShaped.getDimSize(channelAxis);
    if (channels % getGroups() != 0)
      return emitOpError("channel extent ")
             << channels << " is not divisible by groups " << getGroups();
  }

  auto scaleRank = rankedShape(getScale().getType());
  auto biasRank = rankedShape(getBias().getType());
  if (scaleRank && *scaleRank != 1)
    return emitOpError("expected 1-D scale of length C, got rank ")
           << *scaleRank;
  if (biasRank && *biasRank != 1)
    return emitOpError("expected 1-D bias of length C, got rank ") << *biasRank;
  return success();
}

//===----------------------------------------------------------------------===//
// GatedRmsNormOp: ins(input, scale, gate), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange GatedRmsNormOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void GatedRmsNormOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult GatedRmsNormOp::verify() {
  if (failed(verifyDpsComputeOp(
          *this, {getInput(), getScale(), getGate(), getOutput()},
          /*numInits=*/1))) {
    return failure();
  }
  if (getActivation() != "silu" && getActivation() != "sigmoid") {
    return emitOpError("activation must be \"silu\" or \"sigmoid\", got \"")
           << getActivation() << "\"";
  }

  auto inputType = dyn_cast<ShapedType>(getInput().getType());
  auto scaleType = dyn_cast<ShapedType>(getScale().getType());
  if (!inputType || !inputType.hasRank() || inputType.getRank() < 1) {
    return emitOpError("expected a ranked input of rank >= 1");
  }
  if (!scaleType || !scaleType.hasRank() || scaleType.getRank() != 1) {
    return emitOpError("expected 1-D scale");
  }
  auto gateType = dyn_cast<ShapedType>(getGate().getType());
  if (!gateType || !gateType.hasRank() ||
      gateType.getShape() != inputType.getShape()) {
    return emitOpError("gate shape must match the input");
  }
  int64_t last = inputType.getDimSize(inputType.getRank() - 1);
  int64_t groupWidth = scaleType.getDimSize(0);
  if (!ShapedType::isDynamic(last) && !ShapedType::isDynamic(groupWidth) &&
      (groupWidth <= 0 || last % groupWidth != 0)) {
    return emitOpError("input last dimension ")
           << last << " is not a multiple of the scale length " << groupWidth;
  }
  return success();
}

//===----------------------------------------------------------------------===//
// EngramGateOp: ins(key, query, value, kscale, qscale, [cscale])
//               outs(output, [normed])
//===----------------------------------------------------------------------===//

MutableOperandRange EngramGateOp::getDpsInitsMutable() {
  return getOutputsMutable();
}

void EngramGateOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult EngramGateOp::verify() {
  size_t numOutputs = getOutputs().size();
  if (numOutputs != 1 && numOutputs != 2) {
    return emitOpError("expected 1 or 2 outputs, got ") << numOutputs;
  }
  if (numOutputs == 2 && !getConvNormScale()) {
    return emitOpError("the second output requires conv_norm_scale");
  }
  auto keyType = dyn_cast<ShapedType>(getKey().getType());
  auto queryType = dyn_cast<ShapedType>(getQuery().getType());
  auto valueType = dyn_cast<ShapedType>(getValue().getType());
  if (!keyType || !keyType.hasRank() || keyType.getRank() != 4) {
    return emitOpError("expected key of rank 4 (B, S, hc, H)");
  }
  if (!queryType || !queryType.hasRank() ||
      queryType.getShape() != keyType.getShape()) {
    return emitOpError("query shape must match key");
  }
  if (!valueType || !valueType.hasRank() || valueType.getRank() != 3) {
    return emitOpError("expected value of rank 3 (B, S, H)");
  }

  auto compatible = [](int64_t a, int64_t b) {
    return ShapedType::isDynamic(a) || ShapedType::isDynamic(b) || a == b;
  };
  ArrayRef<int64_t> key = keyType.getShape();
  ArrayRef<int64_t> value = valueType.getShape();
  if (!compatible(value[0], key[0]) || !compatible(value[1], key[1]) ||
      !compatible(value[2], key[3])) {
    return emitOpError("value shape must be (B, S, H) of key (B, S, hc, H)");
  }
  SmallVector<Value> scales = {getKeyNormScale(), getQueryNormScale()};
  if (getConvNormScale()) {
    scales.push_back(getConvNormScale());
  }
  for (Value scale : scales) {
    auto scaleType = dyn_cast<ShapedType>(scale.getType());
    if (!scaleType || !scaleType.hasRank() || scaleType.getRank() != 2 ||
        !compatible(scaleType.getDimSize(0), key[2]) ||
        !compatible(scaleType.getDimSize(1), key[3])) {
      return emitOpError("norm scales must have shape (hc, H)");
    }
  }
  for (Value output : getOutputs()) {
    auto outputType = dyn_cast<ShapedType>(output.getType());
    if (!outputType || !outputType.hasRank() || outputType.getRank() != 4 ||
        !llvm::all_of(llvm::seq<int64_t>(0, 4), [&](int64_t i) {
          return compatible(outputType.getDimSize(i), key[i]);
        })) {
      return emitOpError("outputs must have the key shape");
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// HyperConnectionPreMixOp: ins(streams, pre_mix) outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange HyperConnectionPreMixOp::getDpsInitsMutable() {
  // output and quant_outputs are adjacent; together they are the inits.
  return MutableOperandRange(getOperation(),
                             getOutputMutable().getOperandNumber(),
                             1 + getQuantOutputs().size());
}

void HyperConnectionPreMixOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult HyperConnectionPreMixOp::verify() {
  if (failed(verifyQuantOutputs(*this, getOutput(), /*allowQ8_1=*/true)))
    return failure();
  SmallVector<Value> dataOperands{getStreams(), getPreMix(), getOutput()};
  llvm::append_range(dataOperands, getQuantOutputs());
  if (failed(verifyDpsComputeOp(*this, dataOperands,
                                /*numInits=*/1 + getQuantOutputs().size())))
    return failure();

  int64_t branches = getBranches();
  int64_t hidden = getHidden();
  int64_t flattened = getFlattened();
  if (branches <= 0 || hidden <= 0)
    return emitOpError("branches and hidden must be positive");
  if (flattened != 0 && flattened != 1)
    return emitOpError("flattened must be 0 or 1");
  if (getGateSigmoid() != 0 && getGateSigmoid() != 1)
    return emitOpError("gate_sigmoid must be 0 or 1");
  auto streams = dyn_cast<ShapedType>(getStreams().getType());
  if (!streams || !streams.hasRank())
    return emitOpError("expected ranked streams");
  if (!streams.getElementType().isF16() && !streams.getElementType().isF32())
    return emitOpError("streams must be f16 or f32");
  if (flattened) {
    if (streams.getRank() < 1)
      return emitOpError("flattened streams need rank >= 1");
    int64_t width = streams.getDimSize(streams.getRank() - 1);
    if (!ShapedType::isDynamic(width) && width != branches * hidden)
      return emitOpError("flattened stream width must be branches * hidden");
  } else {
    if (streams.getRank() < 2)
      return emitOpError("grouped streams need rank >= 2");
    int64_t rank = streams.getRank();
    int64_t branchDim = streams.getDimSize(rank - 2);
    int64_t hiddenDim = streams.getDimSize(rank - 1);
    if (!ShapedType::isDynamic(branchDim) && branchDim != branches ||
        !ShapedType::isDynamic(hiddenDim) && hiddenDim != hidden)
      return emitOpError("grouped streams must end in (branches, hidden)");
  }

  if (getGateLayout() != "branch" && getGateLayout() != "feature")
    return emitOpError("gate_layout must be \"branch\" or \"feature\"");
  auto gate = dyn_cast<ShapedType>(getPreMix().getType());
  if (!gate || !gate.hasRank())
    return emitOpError("expected a ranked gate");
  if (gate.getElementType() != streams.getElementType())
    return emitOpError("gate element type must match streams");
  size_t prefix = flattened ? streams.getRank() - 1 : streams.getRank() - 2;
  if (gate.getRank() < static_cast<int64_t>(prefix))
    return emitOpError("gate rank is shorter than the stream prefix");
  for (size_t i = 0; i < prefix; ++i) {
    if (!ShapedType::isDynamic(gate.getDimSize(i)) &&
        !ShapedType::isDynamic(streams.getDimSize(i)) &&
        gate.getDimSize(i) != streams.getDimSize(i))
      return emitOpError("gate leading dimensions must match streams");
  }

  auto output = dyn_cast<ShapedType>(getOutput().getType());
  if (!output || !output.hasRank() || output.getRank() < 1)
    return emitOpError("expected a ranked output");
  if (output.getElementType() != streams.getElementType())
    return emitOpError("output element type must match streams");
  int64_t outputHidden = output.getDimSize(output.getRank() - 1);
  if (!ShapedType::isDynamic(outputHidden) && outputHidden != hidden)
    return emitOpError("output must end in hidden");
  return success();
}

//===----------------------------------------------------------------------===//
// HyperConnectionUpPreMixOp: ins(x, B, scales, [zero_points], [bias], streams)
//                            outs(silu_out, gate, output, [quant_outputs])
//===----------------------------------------------------------------------===//

MutableOperandRange HyperConnectionUpPreMixOp::getDpsInitsMutable() {
  // silu_out, gate, output and quant_outputs are adjacent; together they are
  // the inits.
  return MutableOperandRange(getOperation(),
                             getSiluOutMutable().getOperandNumber(),
                             3 + getQuantOutputs().size());
}

void HyperConnectionUpPreMixOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult HyperConnectionUpPreMixOp::verify() {
  if (failed(verifyQuantOutputs(*this, getOutput())))
    return failure();
  SmallVector<Value> dataOperands{getX(), getB(), getScales()};
  if (Value zp = getZeroPoints())
    dataOperands.push_back(zp);
  if (Value bias = getBias())
    dataOperands.push_back(bias);
  llvm::append_range(dataOperands, ValueRange{getStreams(), getSiluOut(),
                                              getGate(), getOutput()});
  llvm::append_range(dataOperands, getQuantOutputs());
  if (failed(verifyDpsComputeOp(*this, dataOperands,
                                /*numInits=*/3 + getQuantOutputs().size())))
    return failure();

  int64_t k = getK(), n = getN(), branches = getBranches(),
          hidden = getHidden();
  if (k <= 0 || branches <= 0 || hidden <= 0 || n != branches * hidden)
    return emitOpError("expected positive K, branches and hidden with "
                       "N == branches * hidden");
  if (getGateSigmoid() != 0 && getGateSigmoid() != 1)
    return emitOpError("gate_sigmoid must be 0 or 1");
  auto lastDimIs = [](Value v, int64_t expected) {
    auto type = cast<ShapedType>(v.getType());
    if (!type.hasRank() || type.getRank() < 1 || !type.getElementType().isF16())
      return false;
    int64_t d = type.getDimSize(type.getRank() - 1);
    return ShapedType::isDynamic(d) || d == expected;
  };
  if (!lastDimIs(getX(), k) || !lastDimIs(getSiluOut(), k))
    return emitOpError("x and silu_out must be f16 ending in K");
  if (!lastDimIs(getGate(), n) || !lastDimIs(getStreams(), n))
    return emitOpError("gate and streams must be f16 ending in N");
  if (!lastDimIs(getOutput(), hidden))
    return emitOpError("output must be f16 ending in hidden");
  return success();
}

//===----------------------------------------------------------------------===//
// HyperConnectionPostMixOp: ins(streams, block_output, post_mix, [stream_mix])
//                           outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange HyperConnectionPostMixOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void HyperConnectionPostMixOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult HyperConnectionPostMixOp::verify() {
  SmallVector<Value> dataOperands{getStreams(), getBlockOutput(), getPostMix()};
  if (getStreamMix())
    dataOperands.push_back(getStreamMix());
  dataOperands.push_back(getOutput());
  if (failed(verifyDpsComputeOp(*this, dataOperands, /*numInits=*/1)))
    return failure();

  int64_t branches = getBranches();
  int64_t hidden = getHidden();
  int64_t flattened = getFlattened();
  if (branches <= 0 || hidden <= 0)
    return emitOpError("branches and hidden must be positive");
  if (flattened != 0 && flattened != 1)
    return emitOpError("flattened must be 0 or 1");
  auto streams = dyn_cast<ShapedType>(getStreams().getType());
  if (!streams || !streams.hasRank())
    return emitOpError("expected ranked streams");
  if (!streams.getElementType().isF16() && !streams.getElementType().isF32())
    return emitOpError("streams must be f16 or f32");
  if (flattened) {
    if (streams.getRank() < 1)
      return emitOpError("flattened streams need rank >= 1");
    int64_t width = streams.getDimSize(streams.getRank() - 1);
    if (!ShapedType::isDynamic(width) && width != branches * hidden)
      return emitOpError("flattened stream width must be branches * hidden");
  } else {
    if (streams.getRank() < 2)
      return emitOpError("grouped streams need rank >= 2");
    int64_t rank = streams.getRank();
    int64_t branchDim = streams.getDimSize(rank - 2);
    int64_t hiddenDim = streams.getDimSize(rank - 1);
    if (!ShapedType::isDynamic(branchDim) && branchDim != branches ||
        !ShapedType::isDynamic(hiddenDim) && hiddenDim != hidden)
      return emitOpError("grouped streams must end in (branches, hidden)");
  }

  auto block = dyn_cast<ShapedType>(getBlockOutput().getType());
  if (!block || !block.hasRank() || block.getRank() < 1)
    return emitOpError("expected a ranked block_output");
  if (block.getElementType() != streams.getElementType())
    return emitOpError("block_output element type must match streams");
  int64_t blockHidden = block.getDimSize(block.getRank() - 1);
  if (!ShapedType::isDynamic(blockHidden) && blockHidden != hidden)
    return emitOpError("block_output must end in hidden");

  if (getGateLayout() != "branch" && getGateLayout() != "feature")
    return emitOpError("gate_layout must be \"branch\" or \"feature\"");
  auto gate = dyn_cast<ShapedType>(getPostMix().getType());
  if (!gate || !gate.hasRank())
    return emitOpError("expected a ranked gate");
  if (gate.getElementType() != streams.getElementType())
    return emitOpError("gate element type must match streams");
  size_t prefix = flattened ? streams.getRank() - 1 : streams.getRank() - 2;
  if (gate.getRank() < static_cast<int64_t>(prefix))
    return emitOpError("gate rank is shorter than the stream prefix");
  for (size_t i = 0; i < prefix; ++i) {
    if (!ShapedType::isDynamic(gate.getDimSize(i)) &&
        !ShapedType::isDynamic(streams.getDimSize(i)) &&
        gate.getDimSize(i) != streams.getDimSize(i))
      return emitOpError("gate leading dimensions must match streams");
  }

  auto output = dyn_cast<ShapedType>(getOutput().getType());
  if (!output || !output.hasRank() || output.getShape() != streams.getShape() ||
      output.getElementType() != streams.getElementType())
    return emitOpError("output shape and element type must match streams");
  if (Value mix = getStreamMix()) {
    auto mixType = dyn_cast<ShapedType>(mix.getType());
    if (!mixType || !mixType.hasRank() ||
        mixType.getElementType() != streams.getElementType())
      return emitOpError("stream_mix element type must match streams");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// HyperConnectionPostMixNormOp:
//   ins(streams, block_output, gate, norm_scale, [stream_mix])
//   outs(residual, normed)
//===----------------------------------------------------------------------===//

MutableOperandRange HyperConnectionPostMixNormOp::getDpsInitsMutable() {
  // outputs and quant_outputs are adjacent; together they are the inits.
  OperandRange outs = getOutputs();
  return MutableOperandRange(getOperation(), outs.getBeginOperandIndex(),
                             outs.size() + getQuantOutputs().size());
}

void HyperConnectionPostMixNormOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult HyperConnectionPostMixNormOp::verify() {
  if (getOutputs().size() != 2)
    return emitOpError("expected residual and normed outputs");
  SmallVector<Value> dataOperands{getStreams(), getBlockOutput(), getGate(),
                                  getNormScale()};
  if (getStreamMix())
    dataOperands.push_back(getStreamMix());
  dataOperands.push_back(getOutputs()[0]);
  dataOperands.push_back(getOutputs()[1]);
  if (failed(verifyQuantOutputs(*this, getOutputs()[1], /*allowQ8_1=*/true)))
    return failure();
  llvm::append_range(dataOperands, getQuantOutputs());
  if (failed(verifyDpsComputeOp(*this, dataOperands,
                                /*numInits=*/2 + getQuantOutputs().size())))
    return failure();
  if (getBranches() <= 0 || getHidden() <= 0)
    return emitOpError("branches and hidden must be positive");
  if (getFlattened() != 0 && getFlattened() != 1)
    return emitOpError("flattened must be 0 or 1");
  if (getGateActivation() != 0 && getGateActivation() != 1)
    return emitOpError("gate_activation must be 0 or 1");
  if (getGateLayout() != "branch" && getGateLayout() != "feature")
    return emitOpError("gate_layout must be \"branch\" or \"feature\"");
  auto streams = dyn_cast<ShapedType>(getStreams().getType());
  auto scale = dyn_cast<ShapedType>(getNormScale().getType());
  if (!streams || !streams.hasRank() || !scale || !scale.hasRank() ||
      scale.getRank() != 1)
    return emitOpError("expected ranked streams and a 1-D norm scale");
  if (!streams.getElementType().isF16() && !streams.getElementType().isF32())
    return emitOpError("streams must be f16 or f32");
  int64_t branches = getBranches();
  int64_t hidden = getHidden();
  if (getFlattened()) {
    if (streams.getRank() < 1)
      return emitOpError("flattened streams need rank >= 1");
    int64_t width = streams.getDimSize(streams.getRank() - 1);
    if (!ShapedType::isDynamic(width) && width != branches * hidden)
      return emitOpError("flattened stream width must be branches * hidden");
  } else {
    if (streams.getRank() < 2)
      return emitOpError("grouped streams need rank >= 2");
    int64_t rank = streams.getRank();
    int64_t branchDim = streams.getDimSize(rank - 2);
    int64_t hiddenDim = streams.getDimSize(rank - 1);
    if (!ShapedType::isDynamic(branchDim) && branchDim != branches ||
        !ShapedType::isDynamic(hiddenDim) && hiddenDim != hidden)
      return emitOpError("grouped streams must end in (branches, hidden)");
  }
  auto gateType = dyn_cast<ShapedType>(getGate().getType());
  if (!gateType || gateType.getElementType() != streams.getElementType())
    return emitOpError("gate must match the streams element type");
  if (Value mix = getStreamMix()) {
    auto mixType = dyn_cast<ShapedType>(mix.getType());
    if (!mixType || mixType.getElementType() != streams.getElementType())
      return emitOpError("stream_mix must match the streams element type");
  }
  int64_t scaleLen = scale.getDimSize(0);
  if (!ShapedType::isDynamic(scaleLen) &&
      scaleLen != getBranches() * getHidden())
    return emitOpError("norm scale length must be branches * hidden");
  for (Value out : getOutputs()) {
    auto outType = dyn_cast<ShapedType>(out.getType());
    if (!outType || outType.getShape() != streams.getShape() ||
        outType.getElementType() != streams.getElementType())
      return emitOpError("outputs must match the streams shape and type");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// RopeOp: ins(input, [position_ids], cos_cache, sin_cache), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange RopeOp::getDpsInitsMutable() {
  // position_ids is Optional, so the raw operand index of `output` shifts when
  // it is absent. Use the generated accessor instead of a hardcoded index.
  return getOutputMutable();
}

void RopeOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// MRotaryEmbeddingOp: ins(input, position_ids, cos_cache, sin_cache),
//                     outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange MRotaryEmbeddingOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void MRotaryEmbeddingOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult MRotaryEmbeddingOp::verify() {
  if (failed(verifyDpsComputeOp(*this,
                                {getInput(), getPositionIds(), getCosCache(),
                                 getSinCache(), getOutput()},
                                1))) {
    return failure();
  }

  auto inputType = cast<ShapedType>(getInput().getType());
  Type elem = inputType.getElementType();
  if (!elem.isF16() && !elem.isF32()) {
    return emitOpError("input must be f16 or f32, got ") << elem;
  }
  if (inputType.getRank() != 3) {
    return emitOpError("input must be rank 3, got rank ")
           << inputType.getRank();
  }
  if (inputType.isDynamicDim(2)) {
    return emitOpError("input dim 2 must be static");
  }
  const int64_t hidden = inputType.getDimSize(2);
  const int64_t numHeads = getNumHeads();
  if (numHeads <= 0 || hidden % numHeads != 0) {
    return emitOpError("input dim 2 (")
           << hidden << ") must be a positive multiple of num_heads ("
           << numHeads << ")";
  }
  const int64_t headSize = hidden / numHeads;
  const int64_t rotaryDim = getRotaryEmbeddingDim();
  if (rotaryDim <= 0 || rotaryDim % 2 != 0 || rotaryDim > headSize) {
    return emitOpError("rotary_embedding_dim must be positive, even and at "
                       "most the head size ")
           << headSize << ", got " << rotaryDim;
  }
  const int64_t half = rotaryDim / 2;

  ArrayAttr section = getMropeSection();
  if (section.size() != 3) {
    return emitOpError("mrope_section must have 3 elements, got ")
           << section.size();
  }
  int64_t sectionSum = 0;
  for (Attribute a : section) {
    int64_t v = cast<IntegerAttr>(a).getInt();
    if (v < 0) {
      return emitOpError("mrope_section values must be non-negative");
    }
    sectionSum += v;
  }
  if (sectionSum != half) {
    return emitOpError("mrope_section must sum to rotary_embedding_dim / 2 = ")
           << half << ", got " << sectionSum;
  }
  if (getMropeLayout() != 0 && getMropeLayout() != 1) {
    return emitOpError("mrope_layout must be 0 or 1, got ") << getMropeLayout();
  }

  auto dimMismatch = [](int64_t got, int64_t want) {
    return !ShapedType::isDynamic(got) && !ShapedType::isDynamic(want) &&
           got != want;
  };

  auto posType = cast<ShapedType>(getPositionIds().getType());
  if (!posType.getElementType().isInteger(64) || posType.getRank() != 3 ||
      posType.getDimSize(0) != 3 ||
      dimMismatch(posType.getDimSize(1), inputType.getDimSize(0)) ||
      dimMismatch(posType.getDimSize(2), inputType.getDimSize(1))) {
    return emitOpError("position_ids must be i64 [3, B, S], got ") << posType;
  }

  for (Value cache : {getCosCache(), getSinCache()}) {
    auto cacheType = cast<ShapedType>(cache.getType());
    if (cacheType.getElementType() != elem || cacheType.getRank() != 2 ||
        cacheType.getDimSize(1) != half) {
      return emitOpError("cos_cache and sin_cache must be ")
             << elem << " [max_position, " << half << "], got " << cacheType;
    }
  }
  if (dimMismatch(cast<ShapedType>(getCosCache().getType()).getDimSize(0),
                  cast<ShapedType>(getSinCache().getType()).getDimSize(0))) {
    return emitOpError("cos_cache and sin_cache must have the same shape");
  }

  auto outputType = cast<ShapedType>(getOutput().getType());
  if (outputType.getElementType() != elem || outputType.getRank() != 3 ||
      dimMismatch(outputType.getDimSize(0), inputType.getDimSize(0)) ||
      dimMismatch(outputType.getDimSize(1), inputType.getDimSize(1)) ||
      dimMismatch(outputType.getDimSize(2), hidden)) {
    return emitOpError("output must match the input shape and type, got ")
           << outputType;
  }
  return success();
}

//===----------------------------------------------------------------------===//
// MiopenAddOp: ins(A, B), outs(C)
//===----------------------------------------------------------------------===//

MutableOperandRange MiopenAddOp::getDpsInitsMutable() { return getCMutable(); }

void MiopenAddOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult MiopenAddOp::verify() {
  return verifyDpsComputeOp(*this, {getA(), getB(), getC()}, /*numInits=*/1);
}

ParseResult MiopenAddOp::parse(OpAsmParser &parser, OperationState &result) {
  return parseSingleInitDpsOp(parser, result, /*numIns=*/2);
}

void MiopenAddOp::print(OpAsmPrinter &p) {
  printSingleInitDpsOp(p, *this, getCtx(), /*scalarArgs=*/{}, {getA(), getB()},
                       {getC()});
}

//===----------------------------------------------------------------------===//
// MulOp: ins(lhs, rhs), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange MulOp::getDpsInitsMutable() { return getOutputMutable(); }

void MulOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult MulOp::verify() {
  return verifyDpsComputeOp(*this, {getLhs(), getRhs(), getOutput()},
                            /*numInits=*/1);
}

ParseResult MulOp::parse(OpAsmParser &parser, OperationState &result) {
  return parseSingleInitDpsOp(parser, result, /*numIns=*/2);
}

void MulOp::print(OpAsmPrinter &p) {
  printSingleInitDpsOp(p, *this, getCtx(), /*scalarArgs=*/{},
                       {getLhs(), getRhs()}, {getOutput()});
}

//===----------------------------------------------------------------------===//
// AddOp: ins(lhs, rhs), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange AddOp::getDpsInitsMutable() { return getOutputMutable(); }

void AddOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult AddOp::verify() {
  return verifyDpsComputeOp(*this, {getLhs(), getRhs(), getOutput()},
                            /*numInits=*/1);
}

ParseResult AddOp::parse(OpAsmParser &parser, OperationState &result) {
  return parseSingleInitDpsOp(parser, result, /*numIns=*/2);
}

void AddOp::print(OpAsmPrinter &p) {
  printSingleInitDpsOp(p, *this, getCtx(), /*scalarArgs=*/{},
                       {getLhs(), getRhs()}, {getOutput()});
}

//===----------------------------------------------------------------------===//
// MiopenSoftmaxOp: ins(input), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange MiopenSoftmaxOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void MiopenSoftmaxOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult MiopenSoftmaxOp::verify() {
  if (failed(
          verifyDpsComputeOp(*this, {getInput(), getOutput()}, /*numInits=*/1)))
    return failure();
  if (getLogOutput() && getQdqIo(getOperation()))
    return emitOpError("has no log softmax with qdq_* attributes");
  if (failed(verifyQdqIo(getOperation(), getInput(), getOutput())))
    return failure();

  // -1 names the last axis and needs no rank; any other value must be a
  // dimension of the input.
  const int64_t axis = getAxis();
  bool isLastAxis = axis == -1;
  if (axis != -1) {
    if (axis < 0)
      return emitOpError("axis must be -1 (last) or a non-negative dimension, "
                         "got ")
             << axis;
    if (auto shaped = dyn_cast<ShapedType>(getInput().getType());
        shaped && shaped.hasRank()) {
      if (axis >= shaped.getRank())
        return emitOpError("axis ")
               << axis << " is out of range for rank " << shaped.getRank();
      isLastAxis = axis == shaped.getRank() - 1;
    }
  }
  if (!isLastAxis && (getLogOutput() || getQdqIo(getOperation())))
    return emitOpError("log_output and qdq_* require the last axis");
  return success();
}

ParseResult MiopenSoftmaxOp::parse(OpAsmParser &parser,
                                   OperationState &result) {
  return parseSingleInitDpsOp(parser, result, /*numIns=*/1);
}

void MiopenSoftmaxOp::print(OpAsmPrinter &p) {
  SmallVector<StringRef, 2> elided;
  if (getAxis() == -1)
    elided.push_back(getAxisAttrName());
  if (!getLogOutput())
    elided.push_back(getLogOutputAttrName());
  printSingleInitDpsOp(p, *this, getCtx(), /*scalarArgs=*/{}, {getInput()},
                       {getOutput()}, elided);
}

//===----------------------------------------------------------------------===//
// TransposeOp: ins(input), outs(output), attrs: perm
//===----------------------------------------------------------------------===//

MutableOperandRange TransposeOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void TransposeOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult TransposeOp::verify() {
  if (failed(
          verifyDpsComputeOp(*this, {getInput(), getOutput()}, /*numInits=*/1)))
    return failure();

  // Determine input rank when available (ranked tensor or memref).
  int64_t rank = -1;
  if (auto t = dyn_cast<RankedTensorType>(getInput().getType()))
    rank = t.getRank();
  else if (auto m = dyn_cast<MemRefType>(getInput().getType()))
    rank = m.getRank();

  ArrayAttr permAttr = getPerm();
  if (rank >= 0 && static_cast<int64_t>(permAttr.size()) != rank)
    return emitOpError("perm length (")
           << permAttr.size() << ") must match input rank (" << rank << ")";

  // perm must be a permutation of [0, rank).
  llvm::SmallVector<bool> seen(permAttr.size(), false);
  for (Attribute a : permAttr) {
    auto intAttr = dyn_cast<IntegerAttr>(a);
    if (!intAttr)
      return emitOpError("perm must be a list of integers");
    int64_t v = intAttr.getValue().getSExtValue();
    if (v < 0 || v >= static_cast<int64_t>(permAttr.size()))
      return emitOpError("perm value ") << v << " is out of range";
    if (seen[v])
      return emitOpError("perm must be a permutation (duplicate value ")
             << v << ")";
    seen[v] = true;
  }
  return success();
}

//===----------------------------------------------------------------------===//
// ReverseOp: ins(input), outs(output), attrs: axes
//===----------------------------------------------------------------------===//

MutableOperandRange ReverseOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void ReverseOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult ReverseOp::verify() {
  if (failed(
          verifyDpsComputeOp(*this, {getInput(), getOutput()}, /*numInits=*/1)))
    return failure();

  auto inputType = cast<ShapedType>(getInput().getType());
  auto outputType = cast<ShapedType>(getOutput().getType());
  if (inputType.getElementType() != outputType.getElementType())
    return emitOpError("input and output element types must match");
  if (inputType.getRank() != outputType.getRank())
    return emitOpError("input and output ranks must match");
  for (int64_t d : llvm::seq<int64_t>(inputType.getRank()))
    if (!inputType.isDynamicDim(d) && !outputType.isDynamicDim(d) &&
        inputType.getDimSize(d) != outputType.getDimSize(d))
      return emitOpError("input and output shapes must match");

  llvm::SmallVector<bool> seen(inputType.getRank(), false);
  for (Attribute a : getAxes()) {
    auto intAttr = dyn_cast<IntegerAttr>(a);
    if (!intAttr)
      return emitOpError("axes must be a list of integers");
    int64_t axis = intAttr.getInt();
    if (axis < 0 || axis >= inputType.getRank())
      return emitOpError("axis ") << axis << " is out of range";
    if (seen[axis])
      return emitOpError("duplicate axis ") << axis;
    seen[axis] = true;
  }
  return success();
}

//===----------------------------------------------------------------------===//
// ConcatOp: ins(inputs...), outs(output), attrs: axis
//===----------------------------------------------------------------------===//

MutableOperandRange ConcatOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void ConcatOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult ConcatOp::verify() {
  if (getInputs().empty())
    return emitOpError("expected at least one input");
  llvm::SmallVector<Value> data(getInputs().begin(), getInputs().end());
  data.push_back(getOutput());
  if (failed(verifyDpsComputeOp(*this, data, /*numInits=*/1)))
    return failure();

  auto outputType = cast<ShapedType>(getOutput().getType());
  int64_t rank = outputType.getRank();
  int64_t axis = getAxis();
  if (axis < 0 || axis >= rank)
    return emitOpError("axis ") << axis << " is out of range";

  int64_t axisSum = 0;
  bool axisStatic = true;
  for (Value input : getInputs()) {
    auto inputType = cast<ShapedType>(input.getType());
    if (inputType.getElementType() != outputType.getElementType())
      return emitOpError("input and output element types must match");
    if (inputType.getRank() != rank)
      return emitOpError("input and output ranks must match");
    for (int64_t d : llvm::seq<int64_t>(rank)) {
      if (d == axis || inputType.isDynamicDim(d) || outputType.isDynamicDim(d))
        continue;
      if (inputType.getDimSize(d) != outputType.getDimSize(d))
        return emitOpError("input dim ")
               << d << " does not match the output off the concat axis";
    }
    if (inputType.isDynamicDim(axis))
      axisStatic = false;
    else
      axisSum += inputType.getDimSize(axis);
  }
  if (axisStatic && !outputType.isDynamicDim(axis) &&
      axisSum != outputType.getDimSize(axis))
    return emitOpError("output axis extent ")
           << outputType.getDimSize(axis)
           << " is not the sum of the input extents (" << axisSum << ")";
  return success();
}

//===----------------------------------------------------------------------===//
// GatherOp: ins(indices, table), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange GatherOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void GatherOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// OneHotOp: ins(indices, depth, values), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange OneHotOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void OneHotOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// CompressOp: ins(input, condition), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange CompressOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void CompressOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// ScatterElementsOp: ins(data, indices, updates), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange ScatterElementsOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void ScatterElementsOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// GatherElementsOp: ins(data, indices), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange GatherElementsOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void GatherElementsOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// TopKOp: ins(x, k), outs(values, indices)
//===----------------------------------------------------------------------===//

// Operand order is (ctx, x, k, values, indices); the two DPS inits are the
// trailing contiguous range.
MutableOperandRange TopKOp::getDpsInitsMutable() {
  return MutableOperandRange(*this, /*start=*/3, /*length=*/2);
}

void TopKOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// RandomNormalLikeOp: ins(input), outs(output)
//===----------------------------------------------------------------------===//

// Operand order is (ctx, input, output). The input is a shape donor; the
// kernel fills `output` and does not load input elements.
MutableOperandRange RandomNormalLikeOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void RandomNormalLikeOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
  // Tensor-mode DPS effects are empty, so an unseeded fill looks pure and
  // CSE can merge two calls that must each take a new clock seed. A Write
  // on the default resource keeps only the seeded (deterministic) form
  // eligible for CSE.
  if (!getSeedAttr())
    effects.emplace_back(MemoryEffects::Write::get(),
                         SideEffects::DefaultResource::get());
}

//===----------------------------------------------------------------------===//
// ArgMaxOp: ins(data), outs(output)
//===----------------------------------------------------------------------===//

// Operand order is (ctx, data, output); the DPS init is the trailing output.
MutableOperandRange ArgMaxOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void ArgMaxOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// RangeOp: ins(start, limit, delta), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange RangeOp::getDpsInitsMutable() { return getOutputMutable(); }

void RangeOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// SiluOp: ins(input), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange SiluOp::getDpsInitsMutable() { return getOutputMutable(); }

void SiluOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult SiluOp::verify() {
  return verifyDpsComputeOp(*this, {getInput(), getOutput()}, /*numInits=*/1);
}

ParseResult SiluOp::parse(OpAsmParser &parser, OperationState &result) {
  return parseSingleInitDpsOp(parser, result, /*numIns=*/1);
}

void SiluOp::print(OpAsmPrinter &p) {
  printSingleInitDpsOp(p, *this, getCtx(), /*scalarArgs=*/{}, {getInput()},
                       {getOutput()});
}

//===----------------------------------------------------------------------===//
// SigmoidOp: ins(x), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange SigmoidOp::getDpsInitsMutable() { return getYMutable(); }

void SigmoidOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// TanhOp: ins(x), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange TanhOp::getDpsInitsMutable() { return getYMutable(); }

void TanhOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// SoftplusOp: ins(x), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange SoftplusOp::getDpsInitsMutable() { return getYMutable(); }

void SoftplusOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// GeluOp: ins(input), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange GeluOp::getDpsInitsMutable() { return getOutputMutable(); }

void GeluOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// BiasGeluOp: ins(data, bias), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange BiasGeluOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void BiasGeluOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// FastGeluOp: ins(input, [bias]), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange FastGeluOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void FastGeluOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// PReluOp: ins(x, slope), outs(output). slope broadcasts onto x.
//===----------------------------------------------------------------------===//

MutableOperandRange PReluOp::getDpsInitsMutable() { return getOutputMutable(); }

void PReluOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// LeakyReluOp: ins(input), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange LeakyReluOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void LeakyReluOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// LRNOp: channel-window normalization, ins(input), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange LRNOp::getDpsInitsMutable() { return getOutputMutable(); }

void LRNOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult LRNOp::verify() {
  auto inType = dyn_cast<ShapedType>(getInput().getType());
  auto outType = dyn_cast<ShapedType>(getOutput().getType());
  if (!inType || !outType || !inType.hasRank() || !outType.hasRank() ||
      inType.getRank() < 2 || inType.getRank() != outType.getRank())
    return emitOpError(
        "input and output must have the same rank of at least 2");

  for (int64_t dim : llvm::seq<int64_t>(inType.getRank())) {
    if (inType.isDynamicDim(dim) || outType.isDynamicDim(dim))
      continue;
    if (inType.getDimSize(dim) != outType.getDimSize(dim))
      return emitOpError("input and output shapes must match");
  }

  Type elemType = inType.getElementType();
  if (elemType != outType.getElementType() ||
      (!elemType.isF16() && !elemType.isBF16() && !elemType.isF32() &&
       !elemType.isF64()))
    return emitOpError("input and output must be f16, bf16, f32, or f64");
  if (getSize() < 1)
    return emitOpError("size must be positive");
  return success();
}

//===----------------------------------------------------------------------===//
// TriluOp: ins(input), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange TriluOp::getDpsInitsMutable() { return getOutputMutable(); }

void TriluOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// SwishOp: ins(input), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange SwishOp::getDpsInitsMutable() { return getOutputMutable(); }

void SwishOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// PowOp: ins(input), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange PowOp::getDpsInitsMutable() { return getOutputMutable(); }

void PowOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// SwigluOp: ins(gate, up), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange SwigluOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void SwigluOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult SwigluOp::verify() {
  if (!isClamped())
    return success();
  if (getPromoteActivation())
    return emitOpError("promote_activation does not combine with the clamped "
                       "form (activation_alpha, activation_beta, "
                       "swiglu_limit)");
  if (!std::isfinite(getActivationAlpha().convertToFloat()) ||
      !std::isfinite(getActivationBeta().convertToFloat()))
    return emitOpError("activation_alpha and activation_beta must be finite");
  float limit = getSwigluLimit().convertToFloat();
  if (!std::isfinite(limit) || limit < 0.0f)
    return emitOpError("swiglu_limit must be finite and not negative (0 "
                       "clamps nothing)");
  Type element = getElementTypeOrSelf(getOutput().getType());
  if (!element.isF32() && !element.isF16() && !element.isBF16())
    return emitOpError("the clamped form takes f32, f16 or bf16, not ")
           << element;
  return success();
}

//===----------------------------------------------------------------------===//
// ScaledMaskedSoftmaxOp: ins(input, row_ids, col_ids), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange ScaledMaskedSoftmaxOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void ScaledMaskedSoftmaxOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult ScaledMaskedSoftmaxOp::verify() {
  if (failed(verifyDpsComputeOp(
          *this, {getInput(), getRowIds(), getColIds(), getOutput()},
          /*numInits=*/1)))
    return failure();
  auto inputType = dyn_cast<ShapedType>(getInput().getType());
  auto outputType = dyn_cast<ShapedType>(getOutput().getType());
  if (!inputType || !outputType || !inputType.hasRank() ||
      inputType.getRank() < 2)
    return emitOpError("input must be ranked with rank >= 2");
  Type elemType = inputType.getElementType();
  if (!elemType.isF16() && !elemType.isF32())
    return emitOpError("input must be f16 or f32");
  if (!outputType.hasRank() || outputType.getElementType() != elemType ||
      failed(
          verifyCompatibleShape(inputType.getShape(), outputType.getShape())))
    return emitOpError("output must match the input shape and element type");
  int64_t rank = inputType.getRank();
  for (auto [ids, axis] :
       {std::pair(getRowIds(), rank - 2), std::pair(getColIds(), rank - 1)}) {
    auto idsType = dyn_cast<ShapedType>(ids.getType());
    if (!idsType || !idsType.hasRank() || idsType.getRank() != 1 ||
        !idsType.getElementType().isInteger(64))
      return emitOpError("row_ids and col_ids must be rank-1 i64");
    // Where's broadcast rule: an id vector spans its scores axis or is 1 long.
    int64_t len = idsType.getDimSize(0);
    int64_t extent = inputType.getDimSize(axis);
    if (!ShapedType::isDynamic(len) && !ShapedType::isDynamic(extent) &&
        len != 1 && len != extent)
      return emitOpError("id vector of length ")
             << len << " neither broadcasts nor matches scores axis " << axis
             << " of size " << extent;
  }
  return success();
}

//===----------------------------------------------------------------------===//
// GegluOp: ins(input [.., 2F]), outs(output [.., F])
//===----------------------------------------------------------------------===//

MutableOperandRange GegluOp::getDpsInitsMutable() { return getOutputMutable(); }

void GegluOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult GegluOp::verify() {
  if (failed(verifyDpsComputeOp(*this, {getInput(), getOutput()},
                                /*numInits=*/1)))
    return failure();
  auto inputType = dyn_cast<ShapedType>(getInput().getType());
  auto outputType = dyn_cast<ShapedType>(getOutput().getType());
  if (!inputType || !outputType || !inputType.hasRank() ||
      !outputType.hasRank() || inputType.getRank() < 1 ||
      inputType.getRank() != outputType.getRank())
    return emitOpError("expected input and output of the same rank >= 1");
  if (inputType.getElementType() != outputType.getElementType())
    return emitOpError("input and output element types must match");
  const int64_t rank = inputType.getRank();
  for (int64_t d : llvm::seq<int64_t>(0, rank - 1)) {
    const int64_t in = inputType.getDimSize(d), out = outputType.getDimSize(d);
    if (!ShapedType::isDynamic(in) && !ShapedType::isDynamic(out) && in != out)
      return emitOpError("leading extent ")
             << d << " differs between input (" << in << ") and output (" << out
             << ")";
  }
  const int64_t in = inputType.getDimSize(rank - 1);
  const int64_t out = outputType.getDimSize(rank - 1);
  if (!ShapedType::isDynamic(in) && !ShapedType::isDynamic(out) &&
      in != 2 * out)
    return emitOpError("input last extent ")
           << in << " must be twice the output's " << out;
  return success();
}

//===----------------------------------------------------------------------===//
// GemmGegluOp: ins(input [M, K], weight [K, 2H], bias [2H]), outs([M, H])
//===----------------------------------------------------------------------===//

MutableOperandRange GemmGegluOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void GemmGegluOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult GemmGegluOp::verify() {
  if (failed(verifyDpsComputeOp(
          *this, {getInput(), getWeight(), getBias(), getOutput()},
          /*numInits=*/1)))
    return failure();
  auto input = dyn_cast<ShapedType>(getInput().getType());
  auto weight = dyn_cast<ShapedType>(getWeight().getType());
  auto bias = dyn_cast<ShapedType>(getBias().getType());
  auto output = dyn_cast<ShapedType>(getOutput().getType());
  if (!input || !weight || !bias || !output || !input.hasRank() ||
      !weight.hasRank() || !bias.hasRank() || !output.hasRank() ||
      input.getRank() != 2 || weight.getRank() != 2 || bias.getRank() != 1 ||
      output.getRank() != 2)
    return emitOpError("expected rank-2 input, weight and output and a rank-1 "
                       "bias");
  for (ShapedType t : {input, weight, bias, output})
    if (!t.getElementType().isF16())
      return emitOpError("supports only f16");
  auto mismatch = [](int64_t a, int64_t b) {
    return !ShapedType::isDynamic(a) && !ShapedType::isDynamic(b) && a != b;
  };
  if (mismatch(input.getDimSize(1), weight.getDimSize(0)))
    return emitOpError("input K ")
           << input.getDimSize(1) << " differs from weight K "
           << weight.getDimSize(0);
  if (mismatch(weight.getDimSize(1), bias.getDimSize(0)))
    return emitOpError("bias extent ")
           << bias.getDimSize(0) << " differs from weight columns "
           << weight.getDimSize(1);
  if (mismatch(input.getDimSize(0), output.getDimSize(0)))
    return emitOpError("output rows ")
           << output.getDimSize(0) << " differ from input rows "
           << input.getDimSize(0);
  const int64_t n = weight.getDimSize(1), h = output.getDimSize(1);
  if (!ShapedType::isDynamic(n) && !ShapedType::isDynamic(h) && n != 2 * h)
    return emitOpError("weight columns ")
           << n << " must be twice the output's " << h;
  return success();
}

//===----------------------------------------------------------------------===//
// PoolOp: ins(input), outs([output] or [output, indices])
//===----------------------------------------------------------------------===//

MutableOperandRange PoolOp::getDpsInitsMutable() { return getOutputsMutable(); }

// The window size K of a pool whose attributes are those of the tiling class
// (AVERAGE or MAX, a K x K kernel with stride K, K 2 or 4, no padding, no
// dilation, one output, no quantized I/O), else 0.
static int64_t tilingPoolKernel(PoolOp pool) {
  if ((pool.getPoolMode() != 0 && pool.getPoolMode() != 1) ||
      pool.getOutputs().size() != 1 || getQdqIo(pool.getOperation()))
    return 0;
  auto values = [](ArrayAttr attr) {
    SmallVector<int64_t, 4> out;
    for (Attribute a : attr)
      out.push_back(cast<IntegerAttr>(a).getInt());
    return out;
  };
  SmallVector<int64_t, 4> kernel = values(pool.getKernelShape());
  if (kernel.size() != 2 || kernel[0] != kernel[1] ||
      (kernel[0] != 2 && kernel[0] != 4) ||
      values(pool.getStrides()) != kernel ||
      values(pool.getDilations()) != SmallVector<int64_t, 4>{1, 1} ||
      values(pool.getPads()) != SmallVector<int64_t, 4>{0, 0, 0, 0})
    return 0;
  return kernel[0];
}

int64_t PoolOp::getChannelsLastClassKernel() {
  const int64_t k = tilingPoolKernel(*this);
  if (k == 0)
    return 0;
  auto in = dyn_cast<ShapedType>(getInput().getType());
  auto out = dyn_cast<ShapedType>(getOutputs().front().getType());
  if (!in || !out || !in.hasStaticShape() || !out.hasStaticShape() ||
      in.getRank() != 4 || out.getRank() != 4 ||
      !isa<FloatType>(in.getElementType()) ||
      in.getElementTypeBitWidth() > 32 ||
      in.getElementType() != out.getElementType())
    return 0;
  ArrayRef<int64_t> x = in.getShape(), y = out.getShape();
  if (x[2] % k != 0 || x[3] % k != 0 || y[0] != x[0] || y[1] != x[1] ||
      y[2] * k != x[2] || y[3] * k != x[3])
    return 0;
  return k;
}

LogicalResult PoolOp::verify() {
  // Quantized I/O covers the pooled values; there is no quantized form of
  // the argmax indices.
  if (getQdqIo(getOperation()) && getOutputs().size() != 1)
    return emitOpError("with qdq_* attributes has one output");
  if (getChannelsLast() != 0) {
    // The channels-last form exists for the tiling class only, on
    // [N, H, W, C] -> [N, H / K, W / K, C].
    const int64_t k = tilingPoolKernel(*this);
    auto in = dyn_cast<ShapedType>(getInput().getType());
    auto out = getOutputs().empty()
                   ? ShapedType()
                   : dyn_cast<ShapedType>(getOutputs().front().getType());
    bool ok = getChannelsLast() == 1 && k != 0 && in && out &&
              in.hasStaticShape() && out.hasStaticShape() &&
              in.getRank() == 4 && out.getRank() == 4 &&
              isa<FloatType>(in.getElementType()) &&
              in.getElementTypeBitWidth() <= 32 &&
              in.getElementType() == out.getElementType();
    if (ok) {
      ArrayRef<int64_t> x = in.getShape(), y = out.getShape();
      ok = x[1] % k == 0 && x[2] % k == 0 && y[0] == x[0] && y[3] == x[3] &&
           y[1] * k == x[1] && y[2] * k == x[2];
    }
    if (!ok)
      return emitOpError(
          "channels_last = 1 requires a static [N, H, W, C] float AVERAGE or "
          "MAX pool with a K x K kernel and stride K (K 2 or 4), no padding, "
          "no dilation, one output [N, H / K, W / K, C] and no qdq_* "
          "attributes");
  }
  if (getOutputs().empty())
    return success();
  return verifyQdqIo(getOperation(), getInput(), getOutputs().front());
}

void PoolOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// ResizeOp: ins(input), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange ResizeOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void ResizeOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult ResizeOp::verify() {
  if (getRuntimeScales().empty())
    return success();
  // Runtime scales are indexed by window axis, so the launch split cannot be
  // replanned from compile-time scales during lowering.
  if (getScalesAttr())
    return emitOpError("runtime_scales and scales are mutually exclusive");
  auto spatialAttr = (*this)->getAttrOfType<IntegerAttr>("spatial_rank");
  if (!spatialAttr || !(*this)->hasAttr("prefix_count"))
    return emitOpError("runtime_scales requires prefix_count and spatial_rank");
  if (static_cast<int64_t>(getRuntimeScales().size()) != spatialAttr.getInt())
    return emitOpError("expected one runtime scale per window axis (")
           << spatialAttr.getInt() << "), got " << getRuntimeScales().size();
  return success();
}

//===----------------------------------------------------------------------===//
// GridSampleOp: ins(input, grid), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange GridSampleOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void GridSampleOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult GridSampleOp::verify() {
  SmallVector<Value> dataOperands{getInput(), getGrid(), getOutput()};
  if (failed(verifyDpsComputeOp(*this, dataOperands, /*numInits=*/1)))
    return failure();

  auto rankedShape = [](Type t) -> std::optional<int64_t> {
    if (auto tensor = dyn_cast<RankedTensorType>(t))
      return tensor.getRank();
    if (auto memref = dyn_cast<MemRefType>(t))
      return memref.getRank();
    return std::nullopt;
  };

  auto inputRank = rankedShape(getInput().getType());
  auto gridRank = rankedShape(getGrid().getType());
  auto outputRank = rankedShape(getOutput().getType());
  if (!inputRank || *inputRank != 4)
    return emitOpError("expected 4-D input (N, C, H, W)");
  if (!gridRank || *gridRank != 4)
    return emitOpError("expected 4-D grid (N, H_out, W_out, 2)");
  if (!outputRank || *outputRank != 4)
    return emitOpError("expected 4-D output (N, C, H_out, W_out)");

  int64_t mode = getMode();
  if (mode != 0 && mode != 1)
    return emitOpError("mode must be 0 (nearest) or 1 (bilinear), got ")
           << mode;
  int64_t padding = getPaddingMode();
  if (padding < 0 || padding > 2)
    return emitOpError("padding_mode must be 0 (zeros), 1 (border), or 2 "
                       "(reflection), got ")
           << padding;
  int64_t align = getAlignCorners();
  if (align != 0 && align != 1)
    return emitOpError("align_corners must be 0 or 1, got ") << align;
  return success();
}

//===----------------------------------------------------------------------===//
// RoiAlignOp: ins(input, rois, batch_indices), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange RoiAlignOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void RoiAlignOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult RoiAlignOp::verify() {
  SmallVector<Value> dataOperands{getInput(), getRois(), getBatchIndices(),
                                  getOutput()};
  if (failed(verifyDpsComputeOp(*this, dataOperands, /*numInits=*/1)))
    return failure();

  auto inputShape = detail::getShapeOf(getInput());
  auto roisShape = detail::getShapeOf(getRois());
  auto indicesShape = detail::getShapeOf(getBatchIndices());
  auto outputShape = detail::getShapeOf(getOutput());
  if (inputShape.size() != 4)
    return emitOpError("expected 4-D input (N, C, H, W)");
  if (roisShape.size() != 2 ||
      (!ShapedType::isDynamic(roisShape[1]) && roisShape[1] != 4))
    return emitOpError("expected rois of shape (num_rois, 4)");
  if (indicesShape.size() != 1)
    return emitOpError("expected 1-D batch_indices (num_rois)");
  if (outputShape.size() != 4)
    return emitOpError(
        "expected 4-D output (num_rois, C, output_height, output_width)");

  Type elemTy = getElementTypeOrSelf(getInput().getType());
  if (getElementTypeOrSelf(getRois().getType()) != elemTy ||
      getElementTypeOrSelf(getOutput().getType()) != elemTy)
    return emitOpError("input, rois and output must share an element type");
  if (!getElementTypeOrSelf(getBatchIndices().getType()).isInteger(64))
    return emitOpError("batch_indices must be i64");

  int64_t mode = getMode();
  if (mode != 0 && mode != 1)
    return emitOpError("mode must be 0 (avg) or 1 (max), got ") << mode;
  if (getOutputHeight() < 1 || getOutputWidth() < 1)
    return emitOpError("output_height and output_width must be >= 1");
  if (getSamplingRatio() < 0)
    return emitOpError("sampling_ratio must be >= 0");
  int64_t halfPixel = getHalfPixel();
  if (halfPixel != 0 && halfPixel != 1)
    return emitOpError("half_pixel must be 0 or 1, got ") << halfPixel;

  auto checkDim = [&](int64_t outDim, int64_t expected,
                      StringRef what) -> LogicalResult {
    if (ShapedType::isDynamic(outDim) || ShapedType::isDynamic(expected) ||
        outDim == expected)
      return success();
    return emitOpError("output ")
           << what << " " << outDim << " does not match expected " << expected;
  };
  if (failed(checkDim(outputShape[0], roisShape[0], "num_rois")) ||
      failed(checkDim(outputShape[0], indicesShape[0], "num_rois")) ||
      failed(checkDim(outputShape[1], inputShape[1], "channels")) ||
      failed(checkDim(outputShape[2], getOutputHeight(), "height")) ||
      failed(checkDim(outputShape[3], getOutputWidth(), "width")))
    return failure();
  return success();
}

//===----------------------------------------------------------------------===//
// GlobalPoolOp: ins(input), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange GlobalPoolOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void GlobalPoolOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// ReciprocalOp: ins(x), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange ReciprocalOp::getDpsInitsMutable() { return getYMutable(); }

void ReciprocalOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// SqrtOp: ins(x), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange SqrtOp::getDpsInitsMutable() { return getYMutable(); }

void SqrtOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// SubOp: ins(lhs, rhs), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange SubOp::getDpsInitsMutable() { return getOutputMutable(); }

void SubOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// MinOp: ins(lhs, rhs), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange MinOp::getDpsInitsMutable() { return getOutputMutable(); }

void MinOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// MaxOp: ins(lhs, rhs), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange MaxOp::getDpsInitsMutable() { return getOutputMutable(); }

void MaxOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// WhereOp: ins(condition, x, y), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange WhereOp::getDpsInitsMutable() { return getOutputMutable(); }

void WhereOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// CastOp: ins(input), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange CastOp::getDpsInitsMutable() { return getOutputMutable(); }

void CastOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// ReduceSumOp: ins(data, axes), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange ReduceSumOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void ReduceSumOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// ReduceSumOp / ReduceMeanOp: the quantized I/O attributes
//===----------------------------------------------------------------------===//

LogicalResult ReduceSumOp::verify() {
  return verifyQdqIo(getOperation(), getData(), getOutput());
}

LogicalResult ReduceMeanOp::verify() {
  return verifyQdqIo(getOperation(), getData(), getOutput());
}

//===----------------------------------------------------------------------===//
// ReduceMeanOp: ins(data, axes), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange ReduceMeanOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void ReduceMeanOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// ReduceL2Op: ins(data, axes), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange ReduceL2Op::getDpsInitsMutable() {
  return getOutputMutable();
}

void ReduceL2Op::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// ReduceMaxOp: ins(data, axes), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange ReduceMaxOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void ReduceMaxOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// ReduceMinOp: ins(data, axes), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange ReduceMinOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void ReduceMinOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// PackedMatmulOp
//===----------------------------------------------------------------------===//

MutableOperandRange PackedMatmulOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void PackedMatmulOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// MatMulNBitsOp
//===----------------------------------------------------------------------===//

MutableOperandRange MatMulNBitsOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void MatMulNBitsOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

MutableOperandRange MatMulNBitsHcPreMixOp::getDpsInitsMutable() {
  return MutableOperandRange(getOperation(),
                             getOutputMutable().getOperandNumber(),
                             1 + getQuantOutputs().size());
}

void MatMulNBitsHcPreMixOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult MatMulNBitsHcPreMixOp::verify() {
  if (failed(verifyQuantOutputs(*this, getOutput())))
    return failure();
  SmallVector<Value> dataOperands{getA(), getB(), getScales(), getStreams(),
                                  getOutput()};
  llvm::append_range(dataOperands, getQuantOutputs());
  if (failed(verifyDpsComputeOp(*this, dataOperands,
                                /*numInits=*/1 + getQuantOutputs().size())))
    return failure();
  auto branches = static_cast<int64_t>(getBranches());
  auto hidden = static_cast<int64_t>(getHidden());
  if (branches <= 0 || hidden <= 0)
    return emitOpError("branches and hidden must be positive");
  if (static_cast<int64_t>(getN()) != branches * hidden)
    return emitOpError("N must be branches * hidden");
  auto a = dyn_cast<ShapedType>(getA().getType());
  auto streams = dyn_cast<ShapedType>(getStreams().getType());
  auto output = dyn_cast<ShapedType>(getOutput().getType());
  if (!a || !streams || !output || !a.hasRank() || !streams.hasRank() ||
      !output.hasRank() || a.getRank() < 1 ||
      streams.getRank() != a.getRank() || output.getRank() != a.getRank())
    return emitOpError("A, streams and output must be ranked with equal rank");
  Type elem = a.getElementType();
  if (streams.getElementType() != elem || output.getElementType() != elem)
    return emitOpError("A, streams and output must share an element type");
  int64_t last = a.getRank() - 1;
  if (!extentsAgree(a.getDimSize(last), getK()) ||
      !extentsAgree(streams.getDimSize(last), getN()) ||
      !extentsAgree(output.getDimSize(last), hidden))
    return emitOpError("expected A [..., K], streams [..., N] and output "
                       "[..., hidden]");
  for (int64_t d = 0; d < last; ++d)
    if (!extentsAgree(a.getDimSize(d), streams.getDimSize(d)) ||
        !extentsAgree(a.getDimSize(d), output.getDimSize(d)))
      return emitOpError("A, streams and output must share leading dims");
  return success();
}

LogicalResult mlir::hip::verifyMatMulNBitsRowLayout(MatMulNBitsOp op) {
  auto b = dyn_cast<ShapedType>(op.getB().getType());
  int64_t k = op.getK(), block = op.getBlockSize(), bits = op.getBits();
  if (!b || !b.hasStaticShape() || b.getRank() < 1 || b.getDimSize(0) <= 0 ||
      k <= 0 || block <= 0 ||
      (bits != 2 && bits != 3 && bits != 4 && bits != 8))
    return failure();
  int64_t rows = b.getDimSize(0);
  int64_t groups = k / block + (k % block != 0);
  auto hasWidth = [&](Value value, int64_t width) {
    if (!value)
      return true;
    auto type = dyn_cast<ShapedType>(value.getType());
    return type && type.hasStaticShape() &&
           type.getNumElements() / rows == width &&
           type.getNumElements() % rows == 0;
  };
  if (!b.getElementType().isInteger(8) ||
      !hasWidth(op.getB(), groups * ((block * bits + 7) / 8)) ||
      !hasWidth(op.getScales(), groups) ||
      !hasWidth(op.getZeroPoints(),
                op.getZpElemSize() == 1 ? (groups * bits + 7) / 8 : groups) ||
      !hasWidth(op.getBias(), 1))
    return failure();
  return success();
}

// The lowering offsets each weight pointer by row_offset whole rows. B's first
// axis is the row count; scales and zero_points may be flattened
// ([rows * blocks]), so their row size is their element count over B's rows.
LogicalResult MatMulNBitsOp::verify() {
  auto rowOffset = static_cast<int64_t>(getRowOffset());
  if (rowOffset < 0)
    return emitOpError("row_offset must be non-negative");
  if (rowOffset == 0)
    return success();
  if (getGIdx())
    return emitOpError("row_offset is not supported with g_idx");
  auto bType = dyn_cast<ShapedType>(getB().getType());
  const int64_t n = static_cast<int64_t>(getN());
  if (!bType || !bType.hasStaticShape() || bType.getRank() < 1 || n <= 0 ||
      rowOffset > bType.getDimSize(0) || n > bType.getDimSize(0) - rowOffset)
    return emitOpError(
        "row_offset needs a static B with at least row_offset + N rows");
  int64_t rows = bType.getDimSize(0);
  for (Value weight : {getScales(), getZeroPoints(), getBias()}) {
    if (!weight)
      continue;
    auto type = dyn_cast<ShapedType>(weight.getType());
    if (!type || !type.hasStaticShape() || type.getNumElements() % rows != 0)
      return emitOpError("row_offset needs static scales, zero_points and "
                         "bias holding a whole number of elements per B row");
  }
  if (failed(verifyMatMulNBitsRowLayout(*this)))
    return emitOpError(
        "row_offset operand widths must match K, block_size and bits");
  return success();
}

MutableOperandRange UnpackInt4Op::getDpsInitsMutable() {
  return getOutputMutable();
}

void UnpackInt4Op::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult UnpackInt4Op::verify() {
  if (failed(verifyDpsComputeOp(*this, {getPacked(), getOutput()},
                                /*numInits=*/1)))
    return failure();

  auto packedType = cast<ShapedType>(getPacked().getType());
  auto outputType = cast<ShapedType>(getOutput().getType());
  if (!packedType.getElementType().isUnsignedInteger(8) ||
      !outputType.getElementType().isUnsignedInteger(8))
    return emitOpError("packed input and output must be ui8");
  if (!packedType.hasStaticShape() || !outputType.hasStaticShape())
    return emitOpError("packed input and output must have static shapes");
  if (packedType.getRank() < 1 || packedType.getRank() != outputType.getRank())
    return emitOpError("packed input and output ranks must match");
  if (packedType.getShape().drop_back() != outputType.getShape().drop_back())
    return emitOpError("only the last dimension changes when unpacking int4");
  int64_t packedK = packedType.getShape().back();
  int64_t unpackedK = outputType.getShape().back();
  if (packedK <= 0 || unpackedK != packedK * 2)
    return emitOpError("last dimension must double");
  return success();
}

MutableOperandRange DequantBnb4Op::getDpsInitsMutable() {
  return getOutputMutable();
}

void DequantBnb4Op::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult DequantBnb4Op::verify() {
  if (failed(verifyDpsComputeOp(*this, {getPacked(), getAbsmax(), getOutput()},
                                /*numInits=*/1)))
    return failure();

  auto shaped = [](Value value) { return cast<ShapedType>(value.getType()); };
  ShapedType packedType = shaped(getPacked());
  ShapedType absmaxType = shaped(getAbsmax());
  ShapedType outputType = shaped(getOutput());
  if (!packedType.getElementType().isUnsignedInteger(8))
    return emitOpError("packed weights must be ui8");
  if (!absmaxType.getElementType().isF32() ||
      !outputType.getElementType().isF32())
    return emitOpError("absmax and output must be f32");
  if (!packedType.hasStaticShape() || !absmaxType.hasStaticShape() ||
      !outputType.hasStaticShape())
    return emitOpError("packed, absmax, and output must have static shapes");
  if (outputType.getRank() != 2)
    return emitOpError("output must be rank 2 [N, K]");

  int64_t n = getN();
  int64_t k = getK();
  int64_t blockSize = getBlockSize();
  int64_t quantType = getQuantType();
  if (quantType != 0 && quantType != 1)
    return emitOpError("quant_type must be 0 (FP4) or 1 (NF4)");
  if (blockSize != 16 && blockSize != 32 && blockSize != 64 &&
      blockSize != 128 && blockSize != 256)
    return emitOpError("block_size must be 16, 32, 64, 128, or 256");
  if (n <= 0 || k <= 0)
    return emitOpError("N and K must be positive");
  if (n > std::numeric_limits<int64_t>::max() / k)
    return emitOpError("N * K overflows");
  int64_t numel = n * k;
  if (numel % 2 != 0 || numel % blockSize != 0)
    return emitOpError("N * K must fill nibble pairs and whole blocks");
  if (outputType.getDimSize(0) != n || outputType.getDimSize(1) != k)
    return emitOpError("output shape must be [N, K]");
  if (packedType.getNumElements() != numel / 2)
    return emitOpError("packed length must be N * K / 2");
  if (absmaxType.getNumElements() != numel / blockSize)
    return emitOpError("absmax length must be N * K / block_size");
  return success();
}

//===----------------------------------------------------------------------===//
// MatMulNBitsGroupOp
//===----------------------------------------------------------------------===//

MutableOperandRange MatMulNBitsGroupOp::getDpsInitsMutable() {
  return getOutputsMutable();
}

void MatMulNBitsGroupOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult MatMulNBitsGroupOp::verify() {
  size_t numWeights = getWeights().size();
  if (numWeights < 1 || numWeights > 4)
    return emitOpError("expected 1 to 4 weights, got ") << numWeights;
  if (getScales().size() != numWeights)
    return emitOpError("expected one scales operand per weight");
  if (!getZeroPoints().empty() && getZeroPoints().size() != numWeights)
    return emitOpError("expected no zero_points or one per weight");
  ArrayAttr nAttr = getN();
  if (nAttr.size() != numWeights)
    return emitOpError("expected one N entry per weight");
  for (Attribute a : nAttr) {
    auto n = dyn_cast<IntegerAttr>(a);
    if (!n || n.getInt() <= 0)
      return emitOpError("N entries must be positive integers");
  }
  if (std::optional<ArrayRef<int64_t>> offsets = getRowOffsets()) {
    if (offsets->size() != numWeights)
      return emitOpError("expected one row_offsets entry per weight");
    for (auto [i, offset] : llvm::enumerate(*offsets)) {
      if (offset < 0)
        return emitOpError("row_offsets entries must be non-negative");
      int64_t end = offset + cast<IntegerAttr>(nAttr[i]).getInt();
      for (Value v : {getWeights()[i], getScales()[i]}) {
        auto type = dyn_cast<ShapedType>(v.getType());
        if (type && type.hasRank() && type.getRank() >= 2 &&
            !type.isDynamicDim(0) && end > type.getDimSize(0))
          return emitOpError("member ")
                 << i << " reads rows [" << offset << ", " << end
                 << ") of an operand with " << type.getDimSize(0) << " rows";
      }
    }
  }

  int64_t epilogue = getEpilogue();
  if (epilogue == 0) {
    if (getOutputs().size() != numWeights)
      return emitOpError("concat epilogue expects one output per weight");
  } else if (epilogue == 1) {
    if (numWeights != 2 || getOutputs().size() != 1)
      return emitOpError("silu_mul epilogue expects 2 weights and 1 output");
    if (cast<IntegerAttr>(nAttr[0]).getInt() !=
        cast<IntegerAttr>(nAttr[1]).getInt())
      return emitOpError("silu_mul epilogue expects equal N");
  } else {
    return emitOpError("unknown epilogue ") << epilogue;
  }
  if (getBits() != 4 && getBits() != 8)
    return emitOpError("bits must be 4 or 8");
  if (getK() <= 0 || getBlockSize() <= 0)
    return emitOpError("K and block_size must be positive");
  if (static_cast<bool>(getAQuant()) != static_cast<bool>(getAScale()))
    return emitOpError("a_quant and a_scale must be given together");
  int64_t zpElemSize = getZpElemSize();
  if (!getZeroPoints().empty() && zpElemSize != 1 && zpElemSize != 2)
    return emitOpError(
               "zp_elem_size must be 1 or 2 when zero_points are present, got ")
           << zpElemSize;

  // Packed uint8 zero points hold ceil(k_blocks * bits / 8) elements per row;
  // fp16 zero points hold k_blocks elements per row. Member i reads rows
  // [row_offsets[i], row_offsets[i] + N[i]).
  int64_t kBlocks = (getK() + getBlockSize() - 1) / getBlockSize();
  int64_t zpRowElems =
      (zpElemSize == 2) ? kBlocks : (kBlocks * getBits() + 7) / 8;
  for (auto [i, zp] : llvm::enumerate(getZeroPoints())) {
    auto type = dyn_cast<ShapedType>(zp.getType());
    if (!type || !type.hasStaticShape())
      continue;
    if (zpElemSize == 2 && !type.getElementType().isF16())
      return emitOpError("member ")
             << i << " expects f16 zero_points for zp_elem_size=2";
    int64_t offset = getRowOffsets() ? (*getRowOffsets())[i] : 0;
    int64_t end = offset + cast<IntegerAttr>(nAttr[i]).getInt();
    int64_t rows = type.getNumElements() / zpRowElems;
    if (end > rows)
      return emitOpError("member ")
             << i << " reads zero-point rows [" << offset << ", " << end
             << ") of an operand with " << rows << " rows of " << zpRowElems
             << (zpElemSize == 2 ? " elements" : " bytes");
  }

  SmallVector<Value> dataOperands;
  dataOperands.push_back(getA());
  llvm::append_range(dataOperands, getWeights());
  llvm::append_range(dataOperands, getScales());
  llvm::append_range(dataOperands, getZeroPoints());
  if (getAQuant()) {
    dataOperands.push_back(getAQuant());
    dataOperands.push_back(getAScale());
  }
  llvm::append_range(dataOperands, getOutputs());
  return verifyDpsComputeOp(*this, dataOperands,
                            /*numInits=*/getOutputs().size());
}

//===----------------------------------------------------------------------===//
// QMoEOp
//===----------------------------------------------------------------------===//

MutableOperandRange QMoEOp::getDpsInitsMutable() { return getOutputMutable(); }

LogicalResult QMoEOp::verify() {
  if (!hip_ep::findQMoEActivation(getActivationType(), getSwigluFusion()))
    return emitOpError(
               "unsupported activation_type/swiglu_fusion combination: ")
           << getActivationType() << "/" << getSwigluFusion();

  StringRef routing = getRoutingType();
  auto verifyLayout = [&]() -> LogicalResult {
    StringRef error = checkQMoEOperandLayout(
        getFc1ExpertsWeights(), getSwigluFusion(),
        {getInput(), getOutput(), getFc1Scales(), getFc2Scales(),
         getFc1ExpertsBias(), getFc2ExpertsBias(),
         routing == "softmax" ? getRouterProbs() : Value{},
         getRouterWeights()});
    if (!error.empty())
      return emitOpError(error);
    return success();
  };
  const float normEps = getRoutingNormEps().convertToFloat();
  if (routing == "softmax") {
    if (getCorrectionBias())
      return emitOpError("correction_bias requires routing_type sigmoid_bias");
    if (normEps != 0.0f)
      return emitOpError("routing_norm_eps requires routing_type sigmoid_bias");
    return verifyLayout();
  }
  if (routing != "sigmoid_bias")
    return emitOpError("routing_type must be softmax or sigmoid_bias, got ")
           << routing;
  if (getRouterWeights())
    return emitOpError("sigmoid_bias routing computes its own weights; "
                       "router_weights must be absent");
  if (!std::isfinite(normEps) || normEps < 0.0f)
    return emitOpError("routing_norm_eps must be finite and non-negative, got ")
           << normEps;
  auto logitsTy = dyn_cast<ShapedType>(getRouterProbs().getType());
  auto biasTy = getCorrectionBias()
                    ? dyn_cast<ShapedType>(getCorrectionBias().getType())
                    : ShapedType();
  if (!logitsTy || !logitsTy.getElementType().isF32())
    return emitOpError("sigmoid_bias routing needs fp32 router logits");
  if (!biasTy || biasTy.getRank() != 1 || !biasTy.getElementType().isF32())
    return emitOpError("sigmoid_bias routing needs a rank-1 fp32 "
                       "correction_bias");
  if (logitsTy.hasRank() && logitsTy.getRank() > 0) {
    int64_t experts = logitsTy.getDimSize(logitsTy.getRank() - 1);
    int64_t biasLen = biasTy.getDimSize(0);
    if (!ShapedType::isDynamic(experts) && !ShapedType::isDynamic(biasLen) &&
        experts != biasLen)
      return emitOpError("correction_bias length ")
             << biasLen << " does not match " << experts << " experts";
  }
  return verifyLayout();
}

void QMoEOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

bool QMoEOp::isExpertOperand(OpOperand &operand) {
  auto in = [&](MutableOperandRange range) {
    return llvm::any_of(range, [&](OpOperand &o) { return &o == &operand; });
  };
  return in(getFc1ExpertsWeightsMutable()) || in(getFc1ScalesMutable()) ||
         in(getFc1ExpertsBiasMutable()) || in(getFc2ExpertsWeightsMutable()) ||
         in(getFc2ScalesMutable()) || in(getFc2ExpertsBiasMutable());
}

//===----------------------------------------------------------------------===//
// QMoEAmdOp
//===----------------------------------------------------------------------===//

MutableOperandRange QMoEAmdOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void QMoEAmdOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// GatherBlockQuantizedOp: ins(data, indices, scales, [zero_points])
//                          outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange GatherBlockQuantizedOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void GatherBlockQuantizedOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// CausalConvWithStateOp: ins(input, weight, [bias], [past_state])
//                        outs(output, present_state)
//===----------------------------------------------------------------------===//

MutableOperandRange CausalConvWithStateOp::getDpsInitsMutable() {
  // DPS inits: output, present_state (always 2)
  // Count actual inputs before the inits
  unsigned numInputs = 1; // ctx
  numInputs++;            // input
  numInputs++;            // weight
  if (getBias())
    ++numInputs;
  if (getPastState())
    ++numInputs;

  return MutableOperandRange(*this, /*start=*/numInputs, /*length=*/2);
}

void CausalConvWithStateOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult CausalConvWithStateOp::verify() {
  auto dilation = static_cast<int64_t>(getDilation());
  if (dilation < 1) {
    return emitOpError("dilation must be at least 1, got ") << dilation;
  }
  if (getStateChannelsLast() && !getChannelsLast()) {
    return emitOpError("state_channels_last requires channels_last");
  }
  if (dilation != 1 && !getStateChannelsLast()) {
    return emitOpError("dilation > 1 requires state_channels_last");
  }
  if (!getStateChannelsLast()) {
    return success();
  }

  auto inputType = cast<ShapedType>(getInput().getType());
  auto weightType = cast<ShapedType>(getWeight().getType());
  if (inputType.getRank() != 3 || weightType.getRank() != 3) {
    return emitOpError("state_channels_last requires rank-3 input and weight");
  }
  if (weightType.isDynamicDim(2)) {
    return emitOpError("state_channels_last requires a static kernel size");
  }
  int64_t stateLen = (weightType.getDimSize(2) - 1) * dilation;
  int64_t channels = inputType.getDimSize(2);
  SmallVector<Value, 2> states = {getPresentState()};
  if (getPastState()) {
    states.push_back(getPastState());
  }
  for (Value state : states) {
    auto stateType = cast<ShapedType>(state.getType());
    if (stateType.getRank() != 3) {
      return emitOpError("state must be rank 3, got rank ")
             << stateType.getRank();
    }
    if (!stateType.isDynamicDim(1) && stateType.getDimSize(1) != stateLen) {
      return emitOpError("state dim 1 must be (kernel_size - 1) * dilation = ")
             << stateLen << ", got " << stateType.getDimSize(1);
    }
    if (!ShapedType::isDynamic(channels) && !stateType.isDynamicDim(2) &&
        stateType.getDimSize(2) != channels) {
      return emitOpError("state dim 2 must match the input channels ")
             << channels << ", got " << stateType.getDimSize(2);
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// VarlenCausalConvWithStateOp
//===----------------------------------------------------------------------===//

MutableOperandRange VarlenCausalConvWithStateOp::getDpsInitsMutable() {
  // The trailing operands are the two outs (output, final_state).
  return MutableOperandRange(*this, /*start=*/getNumOperands() - 2,
                             /*length=*/2);
}

void VarlenCausalConvWithStateOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult VarlenCausalConvWithStateOp::verify() {
  auto dilation = static_cast<int64_t>(getDilation());
  if (dilation < 1)
    return emitOpError("dilation must be at least 1, got ") << dilation;
  auto activation = getActivation();
  if (activation != "none" && activation != "silu" && activation != "swish")
    return emitOpError("activation must be none, silu, or swish");

  auto inputType = cast<ShapedType>(getInput().getType());
  auto weightType = cast<ShapedType>(getWeight().getType());
  auto cuType = cast<ShapedType>(getCumulativeSequenceLength().getType());
  auto stateType = cast<ShapedType>(getInitialState().getType());
  auto finalType = cast<ShapedType>(getFinalState().getType());
  auto outputType = cast<ShapedType>(getOutput().getType());
  if (inputType.getRank() != 2 || weightType.getRank() != 3 ||
      cuType.getRank() != 1 || stateType.getRank() != 3 ||
      finalType.getRank() != 3 || outputType.getRank() != 2)
    return emitOpError("input and output rank 2, weight rank 3, cumulative "
                       "rank 1, state rank 3");
  if (!cuType.getElementType().isInteger(32))
    return emitOpError("cumulative_sequence_length must be i32");

  mlir::Type elemType = inputType.getElementType();
  if (!isa<FloatType>(elemType))
    return emitOpError("input must have a floating-point element type");
  auto checkElemType = [&](mlir::Type type, StringRef name) -> LogicalResult {
    if (type != elemType)
      return emitOpError(name)
             << " element type must match the input element type";
    return success();
  };
  if (failed(checkElemType(weightType.getElementType(), "weight")) ||
      failed(checkElemType(stateType.getElementType(), "initial_state")) ||
      failed(checkElemType(outputType.getElementType(), "output")) ||
      failed(checkElemType(finalType.getElementType(), "final_state")))
    return failure();
  if (auto bias = getBias()) {
    auto biasType = cast<ShapedType>(bias.getType());
    if (failed(checkElemType(biasType.getElementType(), "bias")))
      return failure();
    if (biasType.getRank() != 1)
      return emitOpError("bias must be rank 1");
    if (!biasType.isDynamicDim(0) && !inputType.isDynamicDim(1) &&
        biasType.getDimSize(0) != inputType.getDimSize(1))
      return emitOpError("bias length must match the input channels");
  }

  for (int64_t dim = 0; dim < 2; ++dim) {
    if (!outputType.isDynamicDim(dim) && !inputType.isDynamicDim(dim) &&
        outputType.getDimSize(dim) != inputType.getDimSize(dim))
      return emitOpError("output shape must match the input shape");
  }

  // cumulative_sequence_length has batch + 1 entries.
  if (!cuType.isDynamicDim(0) && !stateType.isDynamicDim(0) &&
      cuType.getDimSize(0) != stateType.getDimSize(0) + 1)
    return emitOpError("cumulative_sequence_length must have batch + 1 "
                       "entries, where batch is initial_state dim 0");
  if (!stateType.isDynamicDim(0) && !finalType.isDynamicDim(0) &&
      stateType.getDimSize(0) != finalType.getDimSize(0))
    return emitOpError("final_state batch must match initial_state");

  if (!weightType.isDynamicDim(1) && weightType.getDimSize(1) != 1)
    return emitOpError("weight dim 1 must be 1");
  if (!weightType.isDynamicDim(2) && weightType.getDimSize(2) < 1)
    return emitOpError("kernel_size must be at least 1");

  int64_t channels = inputType.getDimSize(1);
  if (!ShapedType::isDynamic(channels) && !weightType.isDynamicDim(0) &&
      weightType.getDimSize(0) != channels)
    return emitOpError("weight channels must match the input");
  if (!weightType.isDynamicDim(2)) {
    int64_t stateLen = (weightType.getDimSize(2) - 1) * dilation;
    auto checkState = [&](ShapedType type, StringRef name) -> LogicalResult {
      if (!type.isDynamicDim(2) && type.getDimSize(2) != stateLen)
        return emitOpError(name)
               << " dim 2 must be (kernel_size - 1) * dilation = " << stateLen;
      if (!ShapedType::isDynamic(channels) && !type.isDynamicDim(1) &&
          type.getDimSize(1) != channels)
        return emitOpError(name) << " dim 1 must match the input channels";
      return success();
    };
    if (failed(checkState(stateType, "initial_state")) ||
        failed(checkState(finalType, "final_state")))
      return failure();
  }
  return success();
}

//===----------------------------------------------------------------------===//
// NGramHashMappingOp: ins(input_ids, multipliers, vocab_sizes, [past_ids],
//                         [head_offsets], [eos_token_id], [segment_ids])
//                     outs(hash_ids, [present_ids])
//===----------------------------------------------------------------------===//

MutableOperandRange NGramHashMappingOp::getDpsInitsMutable() {
  return getOutputsMutable();
}

void NGramHashMappingOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult NGramHashMappingOp::verify() {
  SmallVector<Value> data = {getInputIds(), getMultipliers(), getVocabSizes()};
  for (Value v :
       {getPastIds(), getHeadOffsets(), getEosTokenId(), getSegmentIds()}) {
    if (v) {
      data.push_back(v);
    }
  }
  llvm::append_range(data, getOutputs());
  if (getOutputs().empty() || getOutputs().size() > 2) {
    return emitOpError("expects 1 or 2 outputs, got ") << getOutputs().size();
  }
  if (failed(verifyDpsComputeOp(*this, data, getOutputs().size()))) {
    return failure();
  }

  const int64_t ngram = getMaxNgramSize();
  const int64_t headsPerNgram = getNHeadPerNgram();
  if (ngram < 2) {
    return emitOpError("max_ngram_size must be >= 2, got ") << ngram;
  }
  if (headsPerNgram < 1) {
    return emitOpError("n_head_per_ngram must be >= 1, got ") << headsPerNgram;
  }
  const int64_t history = ngram - 1;
  const int64_t numHeads = history * headsPerNgram;
  constexpr int64_t kAny = ShapedType::kDynamic;

  auto ids = cast<ShapedType>(getInputIds().getType());
  Type elem = ids.getElementType();
  if (!elem.isSignlessInteger(32) && !elem.isSignlessInteger(64)) {
    return emitOpError("input_ids must be i32 or i64, got ") << elem;
  }
  const auto padId = static_cast<int64_t>(getPadId());
  if (elem.isSignlessInteger(32) &&
      (padId < std::numeric_limits<int32_t>::min() ||
       padId > std::numeric_limits<int32_t>::max())) {
    return emitOpError("pad_id ") << padId << " does not fit in i32";
  }
  if (ids.getRank() != 2) {
    return emitOpError("input_ids must be rank 2, got rank ") << ids.getRank();
  }
  const int64_t batch = ids.getDimSize(0);
  const int64_t seq = ids.getDimSize(1);

  auto check = [&](Value v, StringRef name, Type expectedElem,
                   ArrayRef<int64_t> expected) -> LogicalResult {
    auto type = cast<ShapedType>(v.getType());
    if (type.getElementType() != expectedElem) {
      return emitOpError() << name << " must have element type " << expectedElem
                           << ", got " << type.getElementType();
    }
    if (type.getRank() != static_cast<int64_t>(expected.size())) {
      return emitOpError() << name << " must be rank " << expected.size()
                           << ", got rank " << type.getRank();
    }
    for (auto [i, want] : llvm::enumerate(expected)) {
      int64_t got = type.getDimSize(i);
      if (want != kAny && got != ShapedType::kDynamic && got != want) {
        return emitOpError() << name << " dim " << i << " must be " << want
                             << ", got " << got;
      }
    }
    return success();
  };

  auto mult = cast<ShapedType>(getMultipliers().getType());
  if (failed(check(getMultipliers(), "multipliers", elem, {kAny}))) {
    return failure();
  }
  if (!mult.isDynamicDim(0) && mult.getDimSize(0) < ngram) {
    return emitOpError("multipliers must have at least ")
           << ngram << " elements, got " << mult.getDimSize(0);
  }
  if (failed(check(getVocabSizes(), "vocab_sizes", elem, {numHeads}))) {
    return failure();
  }
  if (getPastIds() &&
      failed(check(getPastIds(), "past_ids", elem, {batch, history}))) {
    return failure();
  }
  if (getHeadOffsets() &&
      failed(check(getHeadOffsets(), "head_offsets", elem, {numHeads}))) {
    return failure();
  }
  if (getEosTokenId() &&
      failed(check(getEosTokenId(), "eos_token_id", elem, {}))) {
    return failure();
  }
  if (getSegmentIds() &&
      failed(check(getSegmentIds(), "segment_ids",
                   IntegerType::get(getContext(), 32), {batch, seq}))) {
    return failure();
  }
  if (failed(
          check(getOutputs()[0], "hash_ids", elem, {batch, seq, numHeads}))) {
    return failure();
  }
  if (getOutputs().size() == 2 &&
      failed(check(getOutputs()[1], "present_ids", elem, {batch, history}))) {
    return failure();
  }
  return success();
}

//===----------------------------------------------------------------------===//
// GemmOp
//===----------------------------------------------------------------------===//

MutableOperandRange GemmOp::getDpsInitsMutable() { return getOutputMutable(); }

LogicalResult GemmOp::verify() {
  SmallVector<Value> data = {getInputA(), getInputB(), getOutput()};
  if (getInputC())
    data.push_back(getInputC());
  if (failed(verifyDpsComputeOp(*this, data, /*numInits=*/1)) ||
      failed(
          verifyDenseGemmDtypes(*this, getInputA(), getInputB(), getOutput())))
    return failure();
  if (getInputC() && getElementTypeOrSelf(getInputC().getType()) !=
                         getElementTypeOrSelf(getOutput().getType()))
    return emitOpError("GEMM C must have the output dtype");
  return success();
}

void GemmOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// GqaOp: Full MS spec implementation
//        ins(query, [key, value, past_key, past_value], seqlens_k,
//        total_seq_len,
//            [cos_cache, sin_cache, position_ids, attention_bias, head_sink,
//             k_scale, v_scale])
//        outs(output, present_state)
//===----------------------------------------------------------------------===//

MutableOperandRange LinearAttentionOp::getDpsInitsMutable() {
  return MutableOperandRange(
      *this, /*start=*/getOutputMutable().getOperandNumber(), /*length=*/2);
}

LogicalResult LinearAttentionOp::verify() {
  Value bias = getDecayBias();
  Value scale = getDecayScale();
  if (!bias && !scale)
    return success();
  if (!bias || !scale || !getDecay())
    return emitOpError("decay_bias and decay_scale require each other and "
                       "decay");
  auto shaped = [](Value v) { return cast<ShapedType>(v.getType()); };
  int64_t heads = static_cast<int64_t>(getKvNumHeads());
  for (Value v : {bias, scale})
    if (shaped(v).getRank() != 1 || shaped(v).getDimSize(0) != heads ||
        !shaped(v).getElementType().isF32())
      return emitOpError("decay_bias and decay_scale must be [kv_num_heads] "
                         "f32");
  ShapedType decay = shaped(getDecay());
  int64_t last = decay.getRank() ? decay.getDimSize(decay.getRank() - 1) : 0;
  if (last != heads)
    return emitOpError("a gated decay must be per head [B, T, kv_num_heads]");
  if (decay.getElementType() != shaped(getQuery()).getElementType())
    return emitOpError("a gated decay has the query element type");
  if (!shaped(getPresentState()).getElementType().isF32())
    return emitOpError("a gated decay requires an f32 state");
  return success();
}

void LinearAttentionOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// GatedDeltaNetOp: ins(qkv, decay, beta, initial_state, a_log, dt_bias)
//                  [cu(cumulative_sequence_length)] outs(output, final_state)
//===----------------------------------------------------------------------===//

MutableOperandRange GatedDeltaNetOp::getDpsInitsMutable() {
  return MutableOperandRange(
      *this, /*start=*/getOutputMutable().getOperandNumber(), /*length=*/2);
}

void GatedDeltaNetOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult GatedDeltaNetOp::verify() {
  Value cu = getCumulativeSequenceLength();
  SmallVector<Value> data = {getQkv(), getDecay(), getBeta()};
  if (cu) {
    data.push_back(cu);
  }
  data.append({getInitialState(), getALog(), getDtBias(), getOutput(),
               getFinalState()});
  if (failed(verifyDpsComputeOp(*this, data, 2))) {
    return failure();
  }

  constexpr int64_t kAny = ShapedType::kDynamic;
  Type f32 = Float32Type::get(getContext());

  // Without cumulative_sequence_length the requests form a [B, L] pair; with
  // it they share one token axis.
  const int64_t qkvRank = cu ? 2 : 3;
  auto qkvType = cast<ShapedType>(getQkv().getType());
  Type elem = qkvType.getElementType();
  if (!elem.isF16() && !elem.isF32()) {
    return emitOpError("qkv must be f16 or f32, got ") << elem;
  }
  if (qkvType.getRank() != qkvRank) {
    return emitOpError("qkv must be rank ")
           << qkvRank << ", got rank " << qkvType.getRank();
  }
  if (qkvType.isDynamicDim(qkvRank - 1)) {
    return emitOpError("qkv dim ") << qkvRank - 1 << " must be static";
  }

  auto stateType = cast<ShapedType>(getInitialState().getType());
  if (stateType.getElementType() != f32) {
    return emitOpError("initial_state must be f32, got ")
           << stateType.getElementType();
  }
  if (stateType.getRank() != 4) {
    return emitOpError("initial_state must be rank 4, got rank ")
           << stateType.getRank();
  }
  for (int64_t i = 1; i < 4; ++i) {
    if (stateType.isDynamicDim(i)) {
      return emitOpError("initial_state dim ") << i << " must be static";
    }
  }

  if (cu) {
    auto cuType = cast<ShapedType>(cu.getType());
    if (!cuType.getElementType().isInteger(32)) {
      return emitOpError("cumulative_sequence_length must be i32, got ")
             << cuType.getElementType();
    }
    if (cuType.getRank() != 1) {
      return emitOpError("cumulative_sequence_length must be rank 1, got rank ")
             << cuType.getRank();
    }
    if (!cuType.isDynamicDim(0) && !stateType.isDynamicDim(0) &&
        cuType.getDimSize(0) != stateType.getDimSize(0) + 1) {
      return emitOpError("cumulative_sequence_length must have batch + 1 = ")
             << stateType.getDimSize(0) + 1 << " entries, got "
             << cuType.getDimSize(0);
    }
  }

  const int64_t batch = cu ? kAny : qkvType.getDimSize(0);
  const int64_t seq = qkvType.getDimSize(qkvRank - 2);
  const int64_t packed = qkvType.getDimSize(qkvRank - 1);
  const int64_t numHeadsV = stateType.getDimSize(1);
  const int64_t headSizeV = stateType.getDimSize(2);
  const int64_t headSizeQk = stateType.getDimSize(3);
  if (headSizeQk != 32 && headSizeQk != 64 && headSizeQk != 128 &&
      headSizeQk != 256) {
    return emitOpError("head size dk must be 32, 64, 128 or 256, got ")
           << headSizeQk;
  }
  const int64_t qkWidth = packed - numHeadsV * headSizeV;
  if (qkWidth <= 0 || qkWidth % (2 * headSizeQk) != 0) {
    return emitOpError("qkv dim ")
           << qkvRank - 1 << " (" << packed << ") minus Hv*dv ("
           << numHeadsV * headSizeV << ") must be a positive multiple of 2*dk ("
           << 2 * headSizeQk << ")";
  }
  const int64_t numHeadsQk = qkWidth / (2 * headSizeQk);
  if (numHeadsV % numHeadsQk != 0) {
    return emitOpError("Hv (")
           << numHeadsV << ") must be a multiple of Hqk (" << numHeadsQk << ")";
  }

  auto check = [&](Value v, StringRef name, Type expectedElem,
                   ArrayRef<int64_t> expected) -> LogicalResult {
    auto type = cast<ShapedType>(v.getType());
    if (type.getElementType() != expectedElem) {
      return emitOpError() << name << " must have element type " << expectedElem
                           << ", got " << type.getElementType();
    }
    if (type.getRank() != static_cast<int64_t>(expected.size())) {
      return emitOpError() << name << " must be rank " << expected.size()
                           << ", got rank " << type.getRank();
    }
    for (auto [i, want] : llvm::enumerate(expected)) {
      int64_t got = type.getDimSize(i);
      if (want != kAny && got != ShapedType::kDynamic && got != want) {
        return emitOpError() << name << " dim " << i << " must be " << want
                             << ", got " << got;
      }
    }
    return success();
  };

  SmallVector<int64_t, 3> gateShape;
  SmallVector<int64_t, 4> outputShape;
  if (!cu) {
    gateShape.push_back(batch);
    outputShape.push_back(batch);
  }
  gateShape.append({seq, numHeadsV});
  outputShape.append({seq, numHeadsV, headSizeV});
  // decay and beta: f32 or f16 alike.
  Type gateElem = cast<ShapedType>(getDecay().getType()).getElementType();
  if (!gateElem.isF32() && !gateElem.isF16()) {
    return emitOpError("decay must have element type f32 or f16, got ")
           << gateElem;
  }

  if (failed(check(getInitialState(), "initial_state", f32,
                   {batch, numHeadsV, headSizeV, headSizeQk})) ||
      failed(check(getDecay(), "decay", gateElem, gateShape)) ||
      failed(check(getBeta(), "beta", gateElem, gateShape)) ||
      failed(check(getALog(), "a_log", f32, {numHeadsV})) ||
      failed(check(getDtBias(), "dt_bias", f32, {numHeadsV})) ||
      failed(check(getOutput(), "output", elem, outputShape)) ||
      failed(
          check(getFinalState(), "final_state", f32,
                {stateType.getDimSize(0), numHeadsV, headSizeV, headSizeQk}))) {
    return failure();
  }
  return success();
}

//===----------------------------------------------------------------------===//
// DynamicSparseAttentionOp:
//   ins(query) [kv(key, value)] cache(past_key, past_value)
//   select(selected_indices, selected_counts, seqlens_k) [gate(gate)]
//   [prologue(q_norm_weight, k_norm_weight, position_ids, cos_cache,
//             sin_cache)] [pair(past_sequence_length)]
//   outs(output, present_key, present_value)
//===----------------------------------------------------------------------===//

MutableOperandRange DynamicSparseAttentionOp::getDpsInitsMutable() {
  return MutableOperandRange(
      *this, /*start=*/getOutputMutable().getOperandNumber(), /*length=*/3);
}

void DynamicSparseAttentionOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult DynamicSparseAttentionOp::verify() {
  if (static_cast<bool>(getKey()) != static_cast<bool>(getValue())) {
    return emitOpError("key and value must be both given or both absent");
  }
  const SmallVector<Value> prologue = {getQNormWeight(), getKNormWeight(),
                                       getPositionIds(), getCosCache(),
                                       getSinCache()};
  const int64_t prologueParts =
      llvm::count_if(prologue, [](Value v) { return static_cast<bool>(v); });
  const int64_t prologueAttrs = static_cast<int64_t>(bool(getNormEpsilon())) +
                                bool(getMropeSection()) +
                                bool(getMropeLayout());
  const bool hasPrologue = prologueParts == 5 && prologueAttrs == 3;
  if (!hasPrologue && (prologueParts != 0 || prologueAttrs != 0)) {
    return emitOpError("q_norm_weight, k_norm_weight, position_ids, "
                       "cos_cache, sin_cache, norm_epsilon, mrope_section and "
                       "mrope_layout must be given together");
  }
  SmallVector<Value> data = {getQuery()};
  if (getKey()) {
    data.append({getKey(), getValue()});
  }
  data.append({getPastKey(), getPastValue(), getSelectedIndices(),
               getSelectedCounts(), getSeqlensK()});
  if (getGate()) {
    data.push_back(getGate());
  }
  if (hasPrologue) {
    data.append(prologue.begin(), prologue.end());
  }
  if (getPastSequenceLength()) {
    data.push_back(getPastSequenceLength());
  }
  data.append({getOutput(), getPresentKey(), getPresentValue()});
  if (failed(verifyDpsComputeOp(*this, data, 3))) {
    return failure();
  }

  const int64_t numHeads = getNumHeads();
  const int64_t kvNumHeads = getKvNumHeads();
  if (numHeads <= 0 || kvNumHeads <= 0 || numHeads % kvNumHeads != 0) {
    return emitOpError("num_heads (")
           << numHeads << ") must be a positive multiple of kv_num_heads ("
           << kvNumHeads << ")";
  }
  if (numHeads / kvNumHeads > 16) {
    return emitOpError("num_heads / kv_num_heads must be at most 16, got ")
           << numHeads / kvNumHeads;
  }

  const float scale = getScale().convertToFloat();
  if (!std::isfinite(scale) || scale < 0.0f) {
    return emitOpError("scale must be finite and non-negative");
  }

  constexpr int64_t kAny = ShapedType::kDynamic;
  auto queryType = cast<ShapedType>(getQuery().getType());
  const bool packed = !getKey();
  const int64_t queryHeads = packed ? numHeads + 2 * kvNumHeads : numHeads;
  if (queryType.getRank() != 3 || queryType.isDynamicDim(2) ||
      queryType.getDimSize(2) % queryHeads != 0) {
    return emitOpError("query must be rank 3 with a static last dim that is a "
                       "multiple of ")
           << (packed ? "num_heads + 2 * kv_num_heads" : "num_heads");
  }
  const int64_t headSize = queryType.getDimSize(2) / queryHeads;
  if (headSize != 128 && headSize != 256) {
    return emitOpError("head size must be 128 or 256, got ") << headSize;
  }
  int64_t halfRotary = kAny;
  if (hasPrologue) {
    ArrayRef<int64_t> section = *getMropeSection();
    const float eps = getNormEpsilon()->convertToFloat();
    if (section.size() != 3 ||
        llvm::any_of(section, [](int64_t s) { return s < 0; })) {
      return emitOpError("mrope_section must be three non-negative entries");
    }
    halfRotary = section[0] + section[1] + section[2];
    if (halfRotary <= 0 || 2 * halfRotary > headSize) {
      return emitOpError("rotary width 2 * sum(mrope_section) must be in "
                         "(0, head size], got ")
             << 2 * halfRotary;
    }
    if (*getMropeLayout() != 0 && *getMropeLayout() != 1) {
      return emitOpError("mrope_layout must be 0 or 1");
    }
    if (!std::isfinite(eps) || eps < 0.0f) {
      return emitOpError("norm_epsilon must be finite and non-negative");
    }
  }
  auto pastType = cast<ShapedType>(getPastKey().getType());
  if (pastType.getRank() != 4) {
    return emitOpError("past_key must be rank 4, got rank ")
           << pastType.getRank();
  }
  const int64_t batch = queryType.getDimSize(0);
  const int64_t seq = queryType.getDimSize(1);
  const int64_t rows =
      ShapedType::isDynamic(batch) || ShapedType::isDynamic(seq) ? kAny
                                                                 : batch * seq;
  const int64_t cap = pastType.getDimSize(2);

  Type f16 = Float16Type::get(getContext());
  Type i32 = IntegerType::get(getContext(), 32);
  auto check = [&](Value v, StringRef name, Type expectedElem,
                   ArrayRef<int64_t> expected) -> LogicalResult {
    auto type = cast<ShapedType>(v.getType());
    if (type.getElementType() != expectedElem) {
      return emitOpError() << name << " must have element type " << expectedElem
                           << ", got " << type.getElementType();
    }
    if (type.getRank() != static_cast<int64_t>(expected.size())) {
      return emitOpError() << name << " must be rank " << expected.size()
                           << ", got rank " << type.getRank();
    }
    for (auto [i, want] : llvm::enumerate(expected)) {
      int64_t got = type.getDimSize(i);
      if (want != kAny && got != ShapedType::kDynamic && got != want) {
        return emitOpError() << name << " dim " << i << " must be " << want
                             << ", got " << got;
      }
    }
    return success();
  };

  const SmallVector<int64_t> cacheShape = {batch, kvNumHeads, cap, headSize};
  const int64_t qWidth = numHeads * headSize;
  const int64_t kvWidth = kvNumHeads * headSize;
  if (failed(check(getQuery(), "query", f16,
                   {batch, seq, queryHeads * headSize})) ||
      (!packed &&
       (failed(check(getKey(), "key", f16, {batch, seq, kvWidth})) ||
        failed(check(getValue(), "value", f16, {batch, seq, kvWidth})))) ||
      (getGate() &&
       failed(check(getGate(), "gate", f16, {batch, seq, qWidth}))) ||
      (hasPrologue &&
       (failed(check(getQNormWeight(), "q_norm_weight", f16, {headSize})) ||
        failed(check(getKNormWeight(), "k_norm_weight", f16, {headSize})) ||
        failed(check(getPositionIds(), "position_ids",
                     IntegerType::get(getContext(), 64), {3, batch, seq})) ||
        failed(check(getCosCache(), "cos_cache", f16, {kAny, halfRotary})) ||
        failed(check(getSinCache(), "sin_cache", f16, {kAny, halfRotary})))) ||
      failed(check(getPastKey(), "past_key", f16, cacheShape)) ||
      failed(check(getPastValue(), "past_value", f16, cacheShape)) ||
      failed(
          check(getSelectedIndices(), "selected_indices", i32, {rows, kAny})) ||
      failed(check(getSelectedCounts(), "selected_counts", i32, {rows})) ||
      failed(check(getSeqlensK(), "seqlens_k", i32, {batch})) ||
      (getPastSequenceLength() &&
       failed(
           check(getPastSequenceLength(), "past_sequence_length", i32, {1}))) ||
      failed(check(getOutput(), "output", f16, {batch, seq, qWidth})) ||
      failed(check(getPresentKey(), "present_key", f16, cacheShape)) ||
      failed(check(getPresentValue(), "present_value", f16, cacheShape))) {
    return failure();
  }
  return success();
}

//===----------------------------------------------------------------------===//
// SparseAttentionIndexerOp:
//   ins(query, query_norm_weight, key_norm_weight, cos_cache, sin_cache,
//       past_key) [mask(mask)] [past_sequence_length(past_sequence_length)]
//       [rotary_position_ids(rotary_position_ids)]
//   outs(selected_indices, present_key) [counts(selected_counts)]
//===----------------------------------------------------------------------===//

MutableOperandRange SparseAttentionIndexerOp::getDpsInitsMutable() {
  return MutableOperandRange(
      *this, /*start=*/getSelectedIndicesMutable().getOperandNumber(),
      /*length=*/getSelectedCounts() ? 3 : 2);
}

void SparseAttentionIndexerOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult SparseAttentionIndexerOp::verify() {
  SmallVector<Value> data = {getQuery(),         getQueryNormWeight(),
                             getKeyNormWeight(), getCosCache(),
                             getSinCache(),      getPastKey()};
  if (getMask()) {
    data.push_back(getMask());
  }
  if (getPastSequenceLength()) {
    data.push_back(getPastSequenceLength());
  }
  if (getRotaryPositionIds()) {
    data.push_back(getRotaryPositionIds());
  }
  data.push_back(getSelectedIndices());
  data.push_back(getPresentKey());
  if (getSelectedCounts()) {
    data.push_back(getSelectedCounts());
  }
  if (failed(verifyDpsComputeOp(*this, data, getSelectedCounts() ? 3 : 2))) {
    return failure();
  }
  const bool gathered = static_cast<bool>(getRotaryPositionIds());
  if (gathered != getRotarySections().has_value()) {
    return emitOpError(
        "rotary_position_ids and rotary_sections must be given together");
  }
  if (getPairFormat() &&
      (getMask() || !getPastSequenceLength() || !getSelectedCounts())) {
    return emitOpError("pair_format needs past_sequence_length and "
                       "selected_counts and no mask");
  }

  const int64_t ratio = getCompressRatio();
  const int64_t budget = getTokenBudget();
  if (ratio <= 0 || budget <= 0 || budget % ratio != 0) {
    return emitOpError("token_budget (")
           << budget << ") must be a positive multiple of compress_ratio ("
           << ratio << ")";
  }
  if (budget / ratio > 512) {
    return emitOpError("token_budget / compress_ratio must be at most 512, "
                       "got ")
           << budget / ratio;
  }
  const float epsilon = getEpsilon().convertToFloat();
  if (!std::isfinite(epsilon) || epsilon < 0.0f) {
    return emitOpError("epsilon must be finite and non-negative");
  }

  constexpr int64_t kAny = ShapedType::kDynamic;
  constexpr int64_t kHeadSize = 128;
  auto queryType = cast<ShapedType>(getQuery().getType());
  Type elem = queryType.getElementType();
  if (!elem.isF16() && !elem.isF32()) {
    return emitOpError("query element type must be f16 or f32, got ") << elem;
  }
  if (queryType.getRank() != 3 || queryType.isDynamicDim(2)) {
    return emitOpError("query must be rank 3 with a static width");
  }
  const int64_t width = queryType.getDimSize(2);
  const int64_t numHeads = width / kHeadSize - 1;
  if (width % kHeadSize != 0 || numHeads < 1 || numHeads > 8) {
    return emitOpError("query width must be (N + 1) * 128 with 1 <= N <= 8, "
                       "got ")
           << width;
  }
  const int64_t batch = queryType.getDimSize(0);
  const int64_t seq = queryType.getDimSize(1);

  auto cosType = cast<ShapedType>(getCosCache().getType());
  const int64_t cosRank = cosType.getRank();
  if ((cosRank != 2 && cosRank != 3) || cosType.isDynamicDim(cosRank - 1)) {
    return emitOpError("cos_cache must be rank 2 or 3 with a static width");
  }
  if (gathered && cosRank != 2) {
    return emitOpError("cos_cache must be a rank 2 base table with "
                       "rotary_position_ids");
  }
  const int64_t rotary = cosType.getDimSize(cosRank - 1) * (gathered ? 2 : 1);
  if (rotary <= 0 || rotary % 2 != 0 || rotary > kHeadSize) {
    return emitOpError("rotary width must be even and in (0, 128], got ")
           << rotary;
  }

  auto pastType = cast<ShapedType>(getPastKey().getType());
  if (pastType.getRank() != 3) {
    return emitOpError("past_key must be rank 3, got rank ")
           << pastType.getRank();
  }
  auto selectedType = cast<ShapedType>(getSelectedIndices().getType());
  auto presentType = cast<ShapedType>(getPresentKey().getType());
  if (pastType.isDynamicDim(2) ||
      (presentType.getRank() == 3 && presentType.isDynamicDim(2)) ||
      (selectedType.getRank() == 3 && selectedType.isDynamicDim(2))) {
    return emitOpError("past_key, present_key and selected_indices must have "
                       "a static last dim");
  }
  const bool shared = static_cast<bool>(getPastSequenceLength());
  const int64_t past = pastType.getDimSize(1);
  const int64_t total =
      shared || ShapedType::isDynamic(past) || ShapedType::isDynamic(seq)
          ? kAny
          : past + seq;
  const int64_t presentRows = shared ? past : total;

  Type i32 = IntegerType::get(getContext(), 32);
  Type i64 = IntegerType::get(getContext(), 64);
  auto check = [&](Value v, StringRef name, Type expectedElem,
                   ArrayRef<int64_t> expected) -> LogicalResult {
    auto type = cast<ShapedType>(v.getType());
    if (type.getElementType() != expectedElem) {
      return emitOpError() << name << " must have element type " << expectedElem
                           << ", got " << type.getElementType();
    }
    if (type.getRank() != static_cast<int64_t>(expected.size())) {
      return emitOpError() << name << " must be rank " << expected.size()
                           << ", got rank " << type.getRank();
    }
    for (auto [i, want] : llvm::enumerate(expected)) {
      int64_t got = type.getDimSize(i);
      if (want != kAny && got != ShapedType::kDynamic && got != want) {
        return emitOpError() << name << " dim " << i << " must be " << want
                             << ", got " << got;
      }
    }
    return success();
  };

  SmallVector<int64_t> cacheShape = {kAny, gathered ? rotary / 2 : rotary};
  if (cosRank == 3) {
    cacheShape.insert(cacheShape.begin(), batch);
  }
  if (gathered) {
    Value ids = getRotaryPositionIds();
    if (failed(check(ids, "rotary_position_ids", i64, {kAny, batch, kAny}))) {
      return failure();
    }
    ArrayRef<int32_t> sections = *getRotarySections();
    if (static_cast<int64_t>(sections.size()) != rotary / 2) {
      return emitOpError("rotary_sections must have ")
             << rotary / 2 << " entries, got " << sections.size();
    }
    // The kernels store the section map as bytes.
    constexpr int64_t kMaxRotarySections = 256;
    const int64_t numSections = cast<ShapedType>(ids.getType()).getDimSize(0);
    const int64_t limit =
        ShapedType::isDynamic(numSections)
            ? kMaxRotarySections
            : std::min<int64_t>(numSections, kMaxRotarySections);
    for (int32_t s : sections) {
      if (s < 0 || s >= limit) {
        return emitOpError("rotary_sections entries must be in [0, ")
               << limit << "), got " << s;
      }
    }
  }
  if (failed(check(getQueryNormWeight(), "query_norm_weight", elem,
                   {kHeadSize})) ||
      failed(check(getKeyNormWeight(), "key_norm_weight", elem, {kHeadSize})) ||
      failed(check(getCosCache(), "cos_cache", elem, cacheShape)) ||
      failed(check(getSinCache(), "sin_cache", elem, cacheShape)) ||
      failed(check(getPastKey(), "past_key", elem, {batch, kAny, kHeadSize})) ||
      (getMask() && failed(check(getMask(), "mask", i64, {batch, total}))) ||
      (shared && failed(check(getPastSequenceLength(), "past_sequence_length",
                              i32, {1}))) ||
      failed(check(getSelectedIndices(), "selected_indices", i32,
                   {batch, seq, budget + ratio - 1})) ||
      failed(check(getPresentKey(), "present_key", elem,
                   {batch, presentRows, kHeadSize})) ||
      (getSelectedCounts() &&
       failed(
           check(getSelectedCounts(), "selected_counts", i32, {batch, seq})))) {
    return failure();
  }
  auto sinType = cast<ShapedType>(getSinCache().getType());
  for (int64_t i = 0; i < cosRank; ++i) {
    if (!cosType.isDynamicDim(i) && !sinType.isDynamicDim(i) &&
        cosType.getDimSize(i) != sinType.getDimSize(i)) {
      return emitOpError("sin_cache must have the shape of cos_cache");
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// PackedSparseAttentionIndexerOp:
//   ins(query, [key], query_norm_weight, key_norm_weight, cos_cache,
//       sin_cache, cumulative_sequence_lengths, past_sequence_lengths,
//       past_key_state, past_kv_buffer, past_state_lengths)
//   outs(selected_indices, selected_counts, present_key_state,
//        present_kv_buffer, present_state_lengths)
//===----------------------------------------------------------------------===//

MutableOperandRange PackedSparseAttentionIndexerOp::getDpsInitsMutable() {
  return MutableOperandRange(
      *this, /*start=*/getSelectedIndicesMutable().getOperandNumber(),
      /*length=*/5);
}

void PackedSparseAttentionIndexerOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult PackedSparseAttentionIndexerOp::verify() {
  SmallVector<Value> data = {getQuery()};
  if (getKey()) {
    data.push_back(getKey());
  }
  data.append({getQueryNormWeight(), getKeyNormWeight(), getCosCache(),
               getSinCache(), getCumulativeSequenceLengths(),
               getPastSequenceLengths(), getPastKeyState(), getPastKvBuffer(),
               getPastStateLengths(), getSelectedIndices(), getSelectedCounts(),
               getPresentKeyState(), getPresentKvBuffer(),
               getPresentStateLengths()});
  if (failed(verifyDpsComputeOp(*this, data, /*numInits=*/5))) {
    return failure();
  }

  constexpr int64_t kMaxBlockTopK = 512;
  constexpr int64_t kMaxRatio = 32;
  const int64_t ratio = getCompressRatio();
  const int64_t budget = getTokenBudget();
  if (ratio <= 0 || ratio > kMaxRatio || budget <= 0 || budget % ratio != 0) {
    return emitOpError("compress_ratio (")
           << ratio << ") must be in [1, " << kMaxRatio
           << "] and token_budget (" << budget << ") a positive multiple of it";
  }
  if (budget / ratio > kMaxBlockTopK) {
    return emitOpError("token_budget / compress_ratio must be at most ")
           << kMaxBlockTopK << ", got " << budget / ratio;
  }
  const float epsilon = getEpsilon().convertToFloat();
  if (!std::isfinite(epsilon) || epsilon < 0.0f) {
    return emitOpError("epsilon must be finite and non-negative");
  }

  constexpr int64_t kAny = ShapedType::kDynamic;
  constexpr int64_t kHeadSize = 128;
  constexpr int64_t kMaxHeads = 8;
  auto queryType = cast<ShapedType>(getQuery().getType());
  Type elem = queryType.getElementType();
  if (!elem.isF16() && !elem.isF32()) {
    return emitOpError("query element type must be f16 or f32, got ") << elem;
  }
  if (queryType.getRank() != 2 || queryType.isDynamicDim(1)) {
    return emitOpError("query must be rank 2 with a static width");
  }
  const int64_t width = queryType.getDimSize(1);
  const bool packedKey = !getKey();
  const int64_t numHeads =
      packedKey ? width / kHeadSize - 1 : width / kHeadSize;
  if (width % kHeadSize != 0 || numHeads < 1 || numHeads > kMaxHeads) {
    return emitOpError("query width must be ")
           << (packedKey ? "(N + 1)" : "N")
           << " * 128 with 1 <= N <= " << kMaxHeads << ", got " << width;
  }
  const int64_t tokens = queryType.getDimSize(0);

  auto cosType = cast<ShapedType>(getCosCache().getType());
  const int64_t cosRank = cosType.getRank();
  if ((cosRank != 2 && cosRank != 3) || cosType.isDynamicDim(cosRank - 1)) {
    return emitOpError("cos_cache must be rank 2 or 3 with a static width");
  }
  const int64_t rotary = cosType.getDimSize(cosRank - 1);
  if (rotary <= 0 || rotary % 2 != 0 || rotary > kHeadSize) {
    return emitOpError("rotary width must be even and in (0, 128], got ")
           << rotary;
  }

  auto stateType = cast<ShapedType>(getPastKeyState().getType());
  if (stateType.getRank() != 3 || stateType.isDynamicDim(1) ||
      stateType.isDynamicDim(2)) {
    return emitOpError("past_key_state must be rank 3 with a static "
                       "capacity and head size");
  }
  const int64_t batch = stateType.getDimSize(0);
  const int64_t capacity = stateType.getDimSize(1);
  const int64_t pending = 2 * ratio - 1;
  if (capacity <= 0 || capacity > INT32_MAX) {
    return emitOpError("state capacity must be in (0, INT32_MAX], got ")
           << capacity;
  }

  Type i32 = IntegerType::get(getContext(), 32);
  auto check = [&](Value v, StringRef name, Type expectedElem,
                   ArrayRef<int64_t> expected) -> LogicalResult {
    auto type = cast<ShapedType>(v.getType());
    if (type.getElementType() != expectedElem) {
      return emitOpError() << name << " must have element type " << expectedElem
                           << ", got " << type.getElementType();
    }
    if (type.getRank() != static_cast<int64_t>(expected.size())) {
      return emitOpError() << name << " must be rank " << expected.size()
                           << ", got rank " << type.getRank();
    }
    for (auto [i, want] : llvm::enumerate(expected)) {
      int64_t got = type.getDimSize(i);
      if (want != kAny && got != ShapedType::kDynamic && got != want) {
        return emitOpError() << name << " dim " << i << " must be " << want
                             << ", got " << got;
      }
    }
    return success();
  };

  SmallVector<int64_t> cacheShape = {kAny, rotary};
  if (cosRank == 3) {
    cacheShape.insert(cacheShape.begin(), batch);
  }
  const int64_t batchPlusOne = ShapedType::isDynamic(batch) ? kAny : batch + 1;
  if (failed(check(getQueryNormWeight(), "query_norm_weight", elem,
                   {kHeadSize})) ||
      failed(check(getKeyNormWeight(), "key_norm_weight", elem, {kHeadSize})) ||
      failed(check(getCosCache(), "cos_cache", elem, cacheShape)) ||
      failed(check(getSinCache(), "sin_cache", elem, cacheShape)) ||
      (getKey() && failed(check(getKey(), "key", elem, {tokens, kHeadSize}))) ||
      failed(check(getCumulativeSequenceLengths(),
                   "cumulative_sequence_lengths", i32, {batchPlusOne})) ||
      failed(check(getPastSequenceLengths(), "past_sequence_lengths", i32,
                   {batch})) ||
      failed(check(getPastKeyState(), "past_key_state", elem,
                   {batch, capacity, kHeadSize})) ||
      failed(check(getPastKvBuffer(), "past_kv_buffer", elem,
                   {batch, pending, kHeadSize})) ||
      failed(check(getPastStateLengths(), "past_state_lengths", i32,
                   {batch, 2})) ||
      failed(check(getSelectedIndices(), "selected_indices", i32,
                   {tokens, budget + ratio - 1})) ||
      failed(check(getSelectedCounts(), "selected_counts", i32, {tokens})) ||
      failed(check(getPresentKeyState(), "present_key_state", elem,
                   {batch, capacity, kHeadSize})) ||
      failed(check(getPresentKvBuffer(), "present_kv_buffer", elem,
                   {batch, pending, kHeadSize})) ||
      failed(check(getPresentStateLengths(), "present_state_lengths", i32,
                   {batch, 2}))) {
    return failure();
  }
  auto sinType = cast<ShapedType>(getSinCache().getType());
  for (int64_t i = 0; i < cosRank; ++i) {
    if (!cosType.isDynamicDim(i) && !sinType.isDynamicDim(i) &&
        cosType.getDimSize(i) != sinType.getDimSize(i)) {
      return emitOpError("sin_cache must have the shape of cos_cache");
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// MultiHeadAttentionOp:
//   ins(query, [key, value, bias, key_padding_mask, attention_bias,
//                past_key, past_value, past_sequence_length,
//                cache_indirection])
//   outs(output, [present_key, present_value, qk])
//===----------------------------------------------------------------------===//

MutableOperandRange MultiHeadAttentionOp::getDpsInitsMutable() {
  // Count actual inputs (skip ctx which is always first)
  unsigned numInputs = 1; // ctx
  if (getQuery())
    ++numInputs;
  if (getKey())
    ++numInputs;
  if (getValue())
    ++numInputs;
  if (getBias())
    ++numInputs;
  if (getKeyPaddingMask())
    ++numInputs;
  if (getAttentionBias())
    ++numInputs;
  if (getPastKey())
    ++numInputs;
  if (getPastValue())
    ++numInputs;
  if (getPastSequenceLength())
    ++numInputs;
  if (getCacheIndirection())
    ++numInputs;
  if (getRowIds())
    ++numInputs;
  if (getColIds())
    ++numInputs;

  // DPS inits: output (always), [present_key, present_value, qk] (optional)
  unsigned numInits = 1;
  if (getPresentKey())
    ++numInits;
  if (getPresentValue())
    ++numInits;
  if (getQk())
    ++numInits;

  return MutableOperandRange(*this, /*start=*/numInputs, /*length=*/numInits);
}

void MultiHeadAttentionOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult MultiHeadAttentionOp::verify() {
  if (!getRowIds() && !getColIds())
    return success();
  if (!getRowIds() || !getColIds())
    return emitOpError("row_ids and col_ids must be given together");
  for (Value ids : {getRowIds(), getColIds()}) {
    auto type = dyn_cast<ShapedType>(ids.getType());
    if (!type || !type.hasRank() || type.getRank() != 1 ||
        !type.getElementType().isInteger(64))
      return emitOpError("id mask vectors must be rank-1 i64, got ")
             << ids.getType();
  }
  return success();
}

//===----------------------------------------------------------------------===//
// GqaOp: ins(query, [key, value, past_key, past_value,]
//             seqlens_k, total_seq_len, [cos_cache, ...])
//        outs(output, present_key, present_value, [output_qk])
//===----------------------------------------------------------------------===//

MutableOperandRange GqaOp::getDpsInitsMutable() {
  // DPS inits start after all inputs
  // Required inputs: ctx(0), query(1), seqlens_k(6), total_seq_len(7)
  // Optional inputs: key(2), value(3), past_key(4), past_value(5),
  //                  cos_cache(8-14: 7 optional inputs)
  // Then DPS outputs: output, present_key, present_value, [output_qk]

  // Count actual inputs (skip ctx which is always first)
  unsigned numInputs = 1; // ctx
  if (getQuery())
    ++numInputs;
  if (getKey())
    ++numInputs;
  if (getValue())
    ++numInputs;
  if (getPastKey())
    ++numInputs;
  if (getPastValue())
    ++numInputs;
  if (getSeqlensK())
    ++numInputs;
  if (getTotalSeqLen())
    ++numInputs;
  if (getCosCache())
    ++numInputs;
  if (getSinCache())
    ++numInputs;
  if (getPositionIds())
    ++numInputs;
  if (getAttentionBias())
    ++numInputs;
  if (getHeadSink())
    ++numInputs;
  if (getKScale())
    ++numInputs;
  if (getVScale())
    ++numInputs;
  if (getKeyBias())
    ++numInputs;

  // DPS inits: output, present_key, present_value, [output_qk]
  unsigned numInits = 3;
  if (getOutputQk())
    numInits = 4;

  return MutableOperandRange(*this, /*start=*/numInputs, /*length=*/numInits);
}

void GqaOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult GqaOp::verify() {
  // Verify quantization parameter consistency
  auto kQuantType = getKQuantType().str();
  auto vQuantType = getVQuantType().str();

  // If k_quant_type != "NONE", k_scale must be provided
  if (kQuantType != "NONE" && !getKScale()) {
    return emitOpError("k_quant_type is '")
           << kQuantType << "' but k_scale is not provided";
  }

  // If v_quant_type != "NONE", v_scale must be provided
  if (vQuantType != "NONE" && !getVScale()) {
    return emitOpError("v_quant_type is '")
           << vQuantType << "' but v_scale is not provided";
  }

  // Verify quant_type values
  if (kQuantType != "NONE" && kQuantType != "PER_TENSOR" &&
      kQuantType != "PER_CHANNEL") {
    return emitOpError("k_quant_type must be 'NONE', 'PER_TENSOR', or "
                       "'PER_CHANNEL', got '")
           << kQuantType << "'";
  }

  if (vQuantType != "NONE" && vQuantType != "PER_TENSOR" &&
      vQuantType != "PER_CHANNEL") {
    return emitOpError("v_quant_type must be 'NONE', 'PER_TENSOR', or "
                       "'PER_CHANNEL', got '")
           << vQuantType << "'";
  }

  // Verify bit width
  int64_t bitWidth = getKvCacheBitWidth();
  if (bitWidth != 4 && bitWidth != 8) {
    return emitOpError("kv_cache_bit_width must be 4 or 8, got ") << bitWidth;
  }

  // Verify qk_output mode
  int64_t qkOutput = getQkOutput();
  if (qkOutput < 0 || qkOutput > 2) {
    return emitOpError("qk_output must be 0, 1, or 2, got ") << qkOutput;
  }

  // If qk_output != 0, output_qk must be provided
  if (qkOutput != 0 && !getOutputQk()) {
    return emitOpError("qk_output is ")
           << qkOutput << " but output_qk buffer is not provided";
  }

  // Verify paired optional inputs: cos_cache/sin_cache must both be present or
  // both absent
  bool hasCosCache = getCosCache() != nullptr;
  bool hasSinCache = getSinCache() != nullptr;
  if (hasCosCache != hasSinCache) {
    return emitOpError("cos_cache and sin_cache must both be provided or both "
                       "be omitted (found cos_cache=")
           << (hasCosCache ? "present" : "absent")
           << ", sin_cache=" << (hasSinCache ? "present" : "absent") << ")";
  }

  // cos/sin are [max_pos, rotary_dim / 2]; the rotated width cannot exceed
  // head_dim. Checked here when the extents are static.
  if (hasCosCache) {
    auto cosType = dyn_cast<ShapedType>(getCosCache().getType());
    auto sinType = dyn_cast<ShapedType>(getSinCache().getType());
    if (cosType && sinType && cosType.hasStaticShape() &&
        sinType.hasStaticShape() && cosType.getShape() != sinType.getShape())
      return emitOpError("cos_cache and sin_cache shapes differ");
    auto queryType = dyn_cast<ShapedType>(getQuery().getType());
    int64_t heads =
        getKey() ? getNumHeads() : getNumHeads() + 2 * getKvNumHeads();
    if (cosType && cosType.hasRank() && cosType.getRank() >= 1 && queryType &&
        queryType.hasRank() && queryType.getRank() == 3 && heads > 0 &&
        !cosType.isDynamicDim(cosType.getRank() - 1) &&
        !queryType.isDynamicDim(2)) {
      int64_t width = cosType.getDimSize(cosType.getRank() - 1);
      int64_t headDim = queryType.getDimSize(2) / heads;
      if (width <= 0 || 2 * width > headDim)
        return emitOpError("cos_cache width ")
               << width << " gives rotary_dim " << 2 * width
               << ", which must be in (0, head_dim = " << headDim << "]";
    }
  }

  // Verify paired optional inputs: key/value must both be present or both
  // absent
  bool hasKey = getKey() != nullptr;
  bool hasValue = getValue() != nullptr;
  if (hasKey != hasValue) {
    return emitOpError("key and value must both be provided or both be omitted "
                       "(found key=")
           << (hasKey ? "present" : "absent")
           << ", value=" << (hasValue ? "present" : "absent") << ")";
  }

  // key_bias is one fp16 row per batch entry, [B, T]. It refines the mask the
  // runtime already applies, so it cannot stand in for a full attention_bias.
  if (Value keyBias = getKeyBias()) {
    auto type = dyn_cast<ShapedType>(keyBias.getType());
    if (!type || !type.hasRank() || type.getRank() != 2 ||
        !type.getElementType().isF16())
      return emitOpError("key_bias must be a rank-2 f16 [batch, total_seq_len]"
                         " tensor or memref");
    if (getAttentionBias())
      return emitOpError("key_bias and attention_bias are mutually exclusive");
    if (getNoCausal())
      return emitOpError("key_bias requires causal attention (no_causal must "
                         "be false)");
  }

  return success();
}

//===----------------------------------------------------------------------===//
// PagedAttentionOp: ins(query, [key, value], key_cache, value_cache,
//                       cumulative_sequence_length, past_seqlens, block_table,
//                       [cos_cache, sin_cache], [attention_metadata])
//                   outs(output, key_cache_out, value_cache_out)
//===----------------------------------------------------------------------===//

MutableOperandRange PagedAttentionOp::getDpsInitsMutable() {
  return MutableOperandRange(
      *this, /*start=*/getOutputMutable().getOperandNumber(), /*length=*/3);
}

void PagedAttentionOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult PagedAttentionOp::verify() {
  if (static_cast<bool>(getKey()) != static_cast<bool>(getValue())) {
    return emitOpError("key and value must be both given or both absent");
  }

  // attention_metadata is a host-side hint, not a device compute operand.
  SmallVector<Value> data = {getQuery()};
  if (getKey()) {
    data.append({getKey(), getValue()});
  }
  data.append({getKeyCache(), getValueCache(), getCumulativeSequenceLength(),
               getPastSeqlens(), getBlockTable()});
  for (Value rope : {getCosCache(), getSinCache()}) {
    if (rope) {
      data.push_back(rope);
    }
  }
  data.append({getOutput(), getKeyCacheOut(), getValueCacheOut()});
  if (failed(verifyDpsComputeOp(*this, data, /*numInits=*/3))) {
    return failure();
  }

  const int64_t numHeads = getNumHeads();
  const int64_t kvNumHeads = getKvNumHeads();
  if (numHeads <= 0 || kvNumHeads <= 0 || numHeads % kvNumHeads != 0) {
    return emitOpError("num_heads (")
           << numHeads << ") must be a positive multiple of kv_num_heads ("
           << kvNumHeads << ")";
  }
  if (static_cast<int64_t>(getLocalWindowSize()) < -1) {
    return emitOpError("local_window_size must be -1 or non-negative");
  }
  if (getDoRotary() == 1 && (!getCosCache() || !getSinCache())) {
    return emitOpError("do_rotary requires cos_cache and sin_cache");
  }
  const float scale = getScale().convertToFloat();
  if (!std::isfinite(scale) || scale < 0.0f) {
    return emitOpError("scale must be finite and non-negative");
  }

  constexpr int64_t kAny = ShapedType::kDynamic;
  auto queryType = cast<ShapedType>(getQuery().getType());
  Type elem = queryType.getElementType();
  if (!elem.isF16()) {
    return emitOpError("query must be f16, got ") << elem;
  }
  const bool packed = !getKey();
  const int64_t queryHeads = packed ? numHeads + 2 * kvNumHeads : numHeads;
  if (queryType.getRank() != 2 || queryType.isDynamicDim(1) ||
      queryType.getDimSize(1) % queryHeads != 0 ||
      queryType.getDimSize(1) == 0) {
    return emitOpError("query must be rank 2 with a static, positive dim 1 "
                       "that is a multiple of ")
           << (packed ? "num_heads + 2 * kv_num_heads" : "num_heads");
  }
  const int64_t headSize = queryType.getDimSize(1) / queryHeads;
  const int64_t tokens = queryType.getDimSize(0);

  auto check = [&](Value v, StringRef name, Type expectedElem,
                   ArrayRef<int64_t> expected) -> LogicalResult {
    auto type = cast<ShapedType>(v.getType());
    if (type.getElementType() != expectedElem) {
      return emitOpError() << name << " must have element type " << expectedElem
                           << ", got " << type.getElementType();
    }
    if (type.getRank() != static_cast<int64_t>(expected.size())) {
      return emitOpError() << name << " must be rank " << expected.size()
                           << ", got rank " << type.getRank();
    }
    for (auto [i, want] : llvm::enumerate(expected)) {
      int64_t got = type.getDimSize(i);
      if (want != kAny && got != ShapedType::kDynamic && got != want) {
        return emitOpError() << name << " dim " << i << " must be " << want
                             << ", got " << got;
      }
    }
    return success();
  };

  // The op carries no k_scale/v_scale, so the caches are unquantized and share
  // the query element type.
  Type cacheElem = elem;
  Type i32 = IntegerType::get(getContext(), 32);
  if (failed(check(getKeyCache(), "key_cache", cacheElem,
                   {kAny, kAny, kvNumHeads, headSize}))) {
    return failure();
  }
  auto keyCacheType = cast<ShapedType>(getKeyCache().getType());
  const SmallVector<int64_t> cacheShape = {keyCacheType.getDimSize(0),
                                           keyCacheType.getDimSize(1),
                                           kvNumHeads, headSize};
  if (failed(check(getPastSeqlens(), "past_seqlens", i32, {kAny}))) {
    return failure();
  }
  const int64_t batch =
      cast<ShapedType>(getPastSeqlens().getType()).getDimSize(0);
  const int64_t cuLen = ShapedType::isDynamic(batch) ? kAny : batch + 1;
  if (failed(check(getValueCache(), "value_cache", cacheElem, cacheShape)) ||
      failed(check(getCumulativeSequenceLength(), "cumulative_sequence_length",
                   i32, {cuLen})) ||
      failed(check(getBlockTable(), "block_table", i32, {batch, kAny})) ||
      failed(
          check(getOutput(), "output", elem, {tokens, numHeads * headSize})) ||
      (getKey() &&
       (failed(check(getKey(), "key", elem, {tokens, kvNumHeads * headSize})) ||
        failed(check(getValue(), "value", elem,
                     {tokens, kvNumHeads * headSize})))) ||
      (getCosCache() &&
       failed(check(getCosCache(), "cos_cache", elem, {kAny, headSize / 2}))) ||
      (getSinCache() &&
       failed(check(getSinCache(), "sin_cache", elem, {kAny, headSize / 2}))) ||
      failed(check(getKeyCacheOut(), "key_cache_out", cacheElem, cacheShape)) ||
      failed(check(getValueCacheOut(), "value_cache_out", cacheElem,
                   cacheShape))) {
    return failure();
  }
  return success();
}

//===----------------------------------------------------------------------===//
// MlaAttentionOp: ins(query, cache, k_b, v_b, [k_b_scales, v_b_scales,
//                     kv_seqlen])
//                 outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange MlaAttentionOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void MlaAttentionOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult MlaAttentionOp::verify() {
  const int64_t heads = getNumHeads();
  const int64_t lat = getKvLoraRank();
  const int64_t nope = getQkNopeDim();
  const int64_t rope = getQkRopeDim();
  const int64_t dv = getVDim();
  const int64_t block = getBlockSize();
  if (heads <= 0 || lat <= 0 || nope <= 0 || rope <= 0 || dv <= 0)
    return emitOpError("num_heads and every head dim must be positive");
  if (dv != nope + rope)
    return emitOpError("v_dim must equal qk_nope_dim + qk_rope_dim (prefill "
                       "attends with one head dim)");
  const double scale = getScaleAttr().getValueAsDouble();
  if (!(scale > 0.0) || !std::isfinite(scale))
    return emitOpError("scale must be positive");
  if (block < 0 ||
      (block > 0 &&
       (block < 16 || !llvm::isPowerOf2_64(static_cast<uint64_t>(block)) ||
        lat % block != 0)))
    return emitOpError("block_size must be 0 or a power of two >= 16 that "
                       "divides kv_lora_rank");

  auto lastDimIs = [](Value v, int64_t rank, int64_t want) {
    auto t = cast<ShapedType>(v.getType());
    return t.getRank() == rank &&
           (t.isDynamicDim(rank - 1) || t.getDimSize(rank - 1) == want);
  };
  if (!lastDimIs(getQuery(), 3, heads * (nope + rope)))
    return emitOpError("query must be [B, S, num_heads * (qk_nope_dim + "
                       "qk_rope_dim)]");
  auto cacheType = cast<ShapedType>(getCache().getType());
  if (!lastDimIs(getCache(), 4, lat + rope) || cacheType.isDynamicDim(1) ||
      cacheType.getDimSize(1) != 1)
    return emitOpError("cache must be [B, 1, T, kv_lora_rank + qk_rope_dim]");
  if (!lastDimIs(getOutput(), 3, heads * dv))
    return emitOpError("output must be [B, S, num_heads * v_dim]");
  auto q = cast<ShapedType>(getQuery().getType());
  auto out = cast<ShapedType>(getOutput().getType());
  if (!staticDimsAgree({q, cacheType, out}, 0))
    return emitOpError("query, cache and output must have the same batch");
  if (!staticDimsAgree({q, out}, 1))
    return emitOpError("query and output must have the same sequence length");
  auto isF16 = [](Value v) {
    return !v || cast<ShapedType>(v.getType()).getElementType().isF16();
  };
  if (!isF16(getQuery()) || !isF16(getCache()) || !isF16(getOutput()) ||
      !isF16(getKBScales()) || !isF16(getVBScales()))
    return emitOpError("query, cache, output and scales must be fp16");
  if (Value lengths = getKvSeqlen()) {
    auto t = cast<ShapedType>(lengths.getType());
    if (t.getRank() != 1 || !t.getElementType().isInteger(64) ||
        !staticDimsAgree({t, q, cacheType, out}, 0))
      return emitOpError("kv_seqlen must be [B] int64");
  }

  const bool quantized = block > 0;
  if (quantized != (getKBScales() != nullptr) ||
      quantized != (getVBScales() != nullptr))
    return emitOpError("k_b_scales and v_b_scales are required exactly when "
                       "block_size > 0");
  auto weightOk = [&](Value w, int64_t n) {
    auto t = cast<ShapedType>(w.getType());
    if (!t.hasStaticShape())
      return false;
    if (!quantized)
      return t.getRank() == 2 && t.getDimSize(0) == lat &&
             t.getDimSize(1) == heads * n && t.getElementType().isF16();
    return t.getRank() == 3 && t.getDimSize(0) == heads * n &&
           t.getDimSize(1) == lat / block && t.getDimSize(2) == block / 2 &&
           t.getElementType().isInteger(8);
  };
  if (!weightOk(getKB(), nope) || !weightOk(getVB(), dv))
    return emitOpError("k_b/v_b must be fp16 [kv_lora_rank, num_heads * dim] "
                       "or int4-packed [num_heads * dim, kv_lora_rank / "
                       "block_size, block_size / 2]");
  auto scalesOk = [&](Value s, int64_t n) {
    auto t = cast<ShapedType>(s.getType());
    return t.hasStaticShape() &&
           t.getNumElements() == heads * n * (lat / block);
  };
  if (quantized &&
      (!scalesOk(getKBScales(), nope) || !scalesOk(getVBScales(), dv)))
    return emitOpError("k_b_scales/v_b_scales must hold num_heads * dim * "
                       "(kv_lora_rank / block_size) elements");
  return success();
}

//===----------------------------------------------------------------------===//
// SparsePagedAttentionOp: ins(query, key, value, key_cache, value_cache,
//                             cumulative_sequence_length, past_seqlens,
//                             block_table, selected_indices, selected_counts,
//                             [attention_metadata])
//                         outs(output, key_cache_out, value_cache_out)
//===----------------------------------------------------------------------===//

MutableOperandRange SparsePagedAttentionOp::getDpsInitsMutable() {
  return MutableOperandRange(
      *this, /*start=*/getOutputMutable().getOperandNumber(), /*length=*/3);
}

void SparsePagedAttentionOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult SparsePagedAttentionOp::verify() {
  // attention_metadata is a host-side hint, not a device compute operand.
  if (failed(verifyDpsComputeOp(
          *this,
          {getQuery(), getKey(), getValue(), getKeyCache(), getValueCache(),
           getCumulativeSequenceLength(), getPastSeqlens(), getBlockTable(),
           getSelectedIndices(), getSelectedCounts(), getOutput(),
           getKeyCacheOut(), getValueCacheOut()},
          /*numInits=*/3))) {
    return failure();
  }

  const int64_t numHeads = getNumHeads();
  const int64_t kvNumHeads = getKvNumHeads();
  if (numHeads <= 0 || kvNumHeads <= 0 || numHeads % kvNumHeads != 0 ||
      numHeads / kvNumHeads > 16) {
    return emitOpError("num_heads (")
           << numHeads << ") must be a positive multiple of kv_num_heads ("
           << kvNumHeads << ") with at most 16 query heads per KV head";
  }
  const float scale = getScale().convertToFloat();
  if (!std::isfinite(scale) || scale < 0.0f) {
    return emitOpError("scale must be finite and non-negative");
  }

  constexpr int64_t kAny = ShapedType::kDynamic;
  auto queryType = cast<ShapedType>(getQuery().getType());
  Type elem = queryType.getElementType();
  if (!elem.isF16()) {
    return emitOpError("query must be f16, got ") << elem;
  }
  if (queryType.getRank() != 2 || queryType.isDynamicDim(1) ||
      queryType.getDimSize(1) % numHeads != 0) {
    return emitOpError("query must be rank 2 with a static dim 1 that is a "
                       "multiple of num_heads");
  }
  const int64_t headSize = queryType.getDimSize(1) / numHeads;
  if (headSize != 128 && headSize != 256) {
    return emitOpError("head size must be 128 or 256, got ") << headSize;
  }
  const int64_t tokens = queryType.getDimSize(0);

  auto check = [&](Value v, StringRef name, Type expectedElem,
                   ArrayRef<int64_t> expected) -> LogicalResult {
    auto type = cast<ShapedType>(v.getType());
    if (type.getElementType() != expectedElem) {
      return emitOpError() << name << " must have element type " << expectedElem
                           << ", got " << type.getElementType();
    }
    if (type.getRank() != static_cast<int64_t>(expected.size())) {
      return emitOpError() << name << " must be rank " << expected.size()
                           << ", got rank " << type.getRank();
    }
    for (auto [i, want] : llvm::enumerate(expected)) {
      int64_t got = type.getDimSize(i);
      if (want != kAny && got != ShapedType::kDynamic && got != want) {
        return emitOpError() << name << " dim " << i << " must be " << want
                             << ", got " << got;
      }
    }
    return success();
  };

  Type i32 = IntegerType::get(getContext(), 32);
  if (failed(check(getKeyCache(), "key_cache", elem,
                   {kAny, kAny, kvNumHeads, headSize}))) {
    return failure();
  }
  auto keyCacheType = cast<ShapedType>(getKeyCache().getType());
  const SmallVector<int64_t> cacheShape = {keyCacheType.getDimSize(0),
                                           keyCacheType.getDimSize(1),
                                           kvNumHeads, headSize};
  if (failed(check(getPastSeqlens(), "past_seqlens", i32, {kAny}))) {
    return failure();
  }
  const int64_t batch =
      cast<ShapedType>(getPastSeqlens().getType()).getDimSize(0);
  const int64_t cuLen = ShapedType::isDynamic(batch) ? kAny : batch + 1;
  if (failed(check(getValueCache(), "value_cache", elem, cacheShape)) ||
      failed(check(getCumulativeSequenceLength(), "cumulative_sequence_length",
                   i32, {cuLen})) ||
      failed(check(getBlockTable(), "block_table", i32, {batch, kAny})) ||
      failed(check(getSelectedIndices(), "selected_indices", i32,
                   {tokens, kAny})) ||
      failed(check(getSelectedCounts(), "selected_counts", i32, {tokens})) ||
      failed(check(getKey(), "key", elem, {tokens, kvNumHeads * headSize})) ||
      failed(
          check(getValue(), "value", elem, {tokens, kvNumHeads * headSize})) ||
      failed(
          check(getOutput(), "output", elem, {tokens, numHeads * headSize})) ||
      failed(check(getKeyCacheOut(), "key_cache_out", elem, cacheShape)) ||
      failed(check(getValueCacheOut(), "value_cache_out", elem, cacheShape))) {
    return failure();
  }
  return success();
}

//===----------------------------------------------------------------------===//
// GqaCachedOp: ins(query, key, value, [kv_seqlen]) outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange GqaCachedOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void GqaCachedOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult GqaCachedOp::verify() {
  const int64_t heads = getNumHeads();
  const int64_t kvHeads = getKvNumHeads();
  if (heads <= 0 || kvHeads <= 0 || heads % kvHeads != 0)
    return emitOpError("num_heads must be a positive multiple of "
                       "kv_num_heads");
  const double scale = getScaleAttr().getValueAsDouble();
  if (!(scale > 0.0) || !std::isfinite(scale))
    return emitOpError("scale must be positive");

  auto q = cast<ShapedType>(getQuery().getType());
  auto k = cast<ShapedType>(getKey().getType());
  auto v = cast<ShapedType>(getValue().getType());
  auto out = cast<ShapedType>(getOutput().getType());
  if (q.getRank() != 3 || out.getRank() != 3)
    return emitOpError("query and output must be rank 3 [B, S, heads * dim]");
  if (k.getRank() != 4 || v.getRank() != 4)
    return emitOpError("key and value must be rank 4 [B, kv_num_heads, T, "
                       "dim]");
  if (k.isDynamicDim(3) || v.isDynamicDim(3))
    return emitOpError("key and value head dims must be static");
  const int64_t dk = k.getDimSize(3);
  const int64_t dv = v.getDimSize(3);
  auto dimIs = [](ShapedType t, int64_t dim, int64_t want) {
    return t.isDynamicDim(dim) || t.getDimSize(dim) == want;
  };
  if (!staticDimsAgree({q, k, v, out}, 0))
    return emitOpError("query, key, value and output must have the same "
                       "batch");
  if (!staticDimsAgree({q, out}, 1))
    return emitOpError("query and output must have the same sequence length");
  if (!dimIs(k, 1, kvHeads) || !dimIs(v, 1, kvHeads))
    return emitOpError("key and value must have kv_num_heads heads");
  if (!dimIs(q, 2, heads * dk))
    return emitOpError("query must be [B, S, num_heads * dk]");
  if (!dimIs(out, 2, heads * dv))
    return emitOpError("output must be [B, S, num_heads * dv]");
  if (!k.isDynamicDim(2) && !v.isDynamicDim(2) &&
      k.getDimSize(2) != v.getDimSize(2))
    return emitOpError("key and value must have the same number of rows");
  if (Value lengths = getKvSeqlen()) {
    auto t = cast<ShapedType>(lengths.getType());
    if (t.getRank() != 1 || !t.getElementType().isInteger(64) ||
        !staticDimsAgree({t, q, k, v, out}, 0))
      return emitOpError("kv_seqlen must be [B] int64");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// EqualOp: ins(lhs, rhs), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange EqualOp::getDpsInitsMutable() { return getOutputMutable(); }

void EqualOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// DivOp: ins(lhs, rhs), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange DivOp::getDpsInitsMutable() { return getOutputMutable(); }

void DivOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// AbsOp: ins(x), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange AbsOp::getDpsInitsMutable() { return getYMutable(); }

void AbsOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// NegOp: ins(x), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange NegOp::getDpsInitsMutable() { return getYMutable(); }

void NegOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// IsNaNOp: ins(x), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange IsNaNOp::getDpsInitsMutable() { return getYMutable(); }

void IsNaNOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult IsNaNOp::verify() {
  auto inputType = dyn_cast<ShapedType>(getX().getType());
  auto outputType = dyn_cast<ShapedType>(getY().getType());
  if (!inputType || !outputType || !inputType.hasRank() ||
      !outputType.hasRank())
    return emitOpError("expects ranked input and output");

  Type inputElem = inputType.getElementType();
  if (!inputElem.isF16() && !inputElem.isBF16() && !inputElem.isF32() &&
      !inputElem.isF64())
    return emitOpError("input element type must be f16, bf16, f32, or f64");

  // ONNX bool is i1 in hand-written IR and an 8-bit integer in the
  // ORT/morphizen frontend. Both are one byte per element at runtime.
  Type outputElem = outputType.getElementType();
  if (!outputElem.isInteger(1) && !outputElem.isInteger(8))
    return emitOpError(
        "output element type must be a 1-byte boolean (i1 or i8/ui8)");

  if (inputType.getRank() != outputType.getRank())
    return emitOpError("input and output ranks must match");
  for (int64_t dim : llvm::seq<int64_t>(inputType.getRank())) {
    if (inputType.isDynamicDim(dim) || outputType.isDynamicDim(dim))
      continue;
    if (inputType.getDimSize(dim) != outputType.getDimSize(dim))
      return emitOpError("input and output shapes must match");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// NotOp: ins(x), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange NotOp::getDpsInitsMutable() { return getYMutable(); }

void NotOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// Bitwise ops
//===----------------------------------------------------------------------===//

MutableOperandRange BitwiseAndOp::getDpsInitsMutable() { return getCMutable(); }
MutableOperandRange BitwiseOrOp::getDpsInitsMutable() { return getCMutable(); }
MutableOperandRange BitwiseXorOp::getDpsInitsMutable() { return getCMutable(); }
MutableOperandRange BitwiseNotOp::getDpsInitsMutable() { return getYMutable(); }

void BitwiseAndOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

void BitwiseOrOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

void BitwiseXorOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

void BitwiseNotOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// OrOp: ins(lhs, rhs), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange OrOp::getDpsInitsMutable() { return getOutputMutable(); }

void OrOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// AndOp: ins(lhs, rhs), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange AndOp::getDpsInitsMutable() { return getOutputMutable(); }

void AndOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// CosOp: ins(x), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange CosOp::getDpsInitsMutable() { return getYMutable(); }

void CosOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// ErfOp: ins(x), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange ErfOp::getDpsInitsMutable() { return getYMutable(); }

void ErfOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// SinOp: ins(x), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange SinOp::getDpsInitsMutable() { return getYMutable(); }

void SinOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// CeilOp: ins(x), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange CeilOp::getDpsInitsMutable() { return getYMutable(); }

void CeilOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// RoundOp: ins(x), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange RoundOp::getDpsInitsMutable() { return getYMutable(); }

void RoundOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// AtanOp: ins(x), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange AtanOp::getDpsInitsMutable() { return getYMutable(); }

void AtanOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// FloorOp: ins(x), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange FloorOp::getDpsInitsMutable() { return getYMutable(); }

void FloorOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// ExpOp: ins(x), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange ExpOp::getDpsInitsMutable() { return getYMutable(); }

void ExpOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// LogOp: ins(x), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange LogOp::getDpsInitsMutable() { return getYMutable(); }

void LogOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// CumSumOp: ins(x, axis), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange CumSumOp::getDpsInitsMutable() { return getYMutable(); }

void CumSumOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// PadOp: ins(data, pads, [constant_value], [axes]), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange PadOp::getDpsInitsMutable() { return getOutputMutable(); }

void PadOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// TileOp: ins(input, repeats), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange TileOp::getDpsInitsMutable() { return getOutputMutable(); }

void TileOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// ExpandOp: ins(input, shape), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange ExpandOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void ExpandOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// ReduceProdOp: ins(data, axes), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange ReduceProdOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void ReduceProdOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// LessOp: ins(lhs, rhs), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange LessOp::getDpsInitsMutable() { return getOutputMutable(); }

void LessOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// GatherNDOp: ins(data, indices), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange GatherNDOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void GatherNDOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// SliceOp: ins(data, starts, ends, [axes], [steps]), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange SliceOp::getDpsInitsMutable() { return getOutputMutable(); }

void SliceOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// SignOp: ins(x), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange SignOp::getDpsInitsMutable() { return getYMutable(); }

void SignOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// ModOp: ins(lhs, rhs), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange ModOp::getDpsInitsMutable() { return getOutputMutable(); }

void ModOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// ScatterNDOp: ins(data, indices, updates), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange ScatterNDOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void ScatterNDOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// TensorScatterOp: ins(data, updates, [offsets]), outs(output)
//===----------------------------------------------------------------------===//

MutableOperandRange TensorScatterOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void TensorScatterOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

LogicalResult TensorScatterOp::verify() {
  auto data = cast<ShapedType>(getData().getType());
  auto updates = cast<ShapedType>(getUpdates().getType());
  auto out = cast<ShapedType>(getOutput().getType());
  const int64_t rank = data.getRank();
  const int64_t axis = getAxis();
  if (axis < 1 || axis >= rank)
    return emitOpError("axis must be in [1, rank)");
  if (updates.getRank() != rank || out.getRank() != rank)
    return emitOpError("data, updates and output must have the same rank");
  if (data.getElementType() != updates.getElementType() ||
      data.getElementType() != out.getElementType())
    return emitOpError("data, updates and output must share an element type");
  for (int64_t d = 0; d < rank; ++d) {
    auto compatible = [&](ShapedType t) {
      return t.isDynamicDim(d) || data.isDynamicDim(d) ||
             t.getDimSize(d) == data.getDimSize(d);
    };
    if (!compatible(out) || (d != axis && !compatible(updates)))
      return emitOpError("updates and output must match data outside axis, "
                         "output everywhere");
  }
  if (!updates.isDynamicDim(axis) && !data.isDynamicDim(axis) &&
      updates.getDimSize(axis) > data.getDimSize(axis))
    return emitOpError("updates must have at most as many rows along axis as "
                       "data");
  if (Value offsets = getOffsets()) {
    auto t = cast<ShapedType>(offsets.getType());
    if (t.getRank() != 1 || !t.getElementType().isInteger(64) ||
        (!t.isDynamicDim(0) && !data.isDynamicDim(0) &&
         t.getDimSize(0) != data.getDimSize(0)))
      return emitOpError("offsets must be [B] int64");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// NonZeroOp: ins(x), outs(y, count)
//===----------------------------------------------------------------------===//

// Operand order is (ctx, x, y, count); the two DPS inits (y, count) are the
// trailing contiguous range, as required by DestinationStyleOpInterface.
MutableOperandRange NonZeroOp::getDpsInitsMutable() {
  return MutableOperandRange(*this, /*start=*/2, /*length=*/2);
}

void NonZeroOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

MutableOperandRange NonMaxSuppressionOp::getDpsInitsMutable() {
  return MutableOperandRange(*this, /*start=*/6, /*length=*/2);
}

void NonMaxSuppressionOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// ReadbackDimOp: ins(scalar) -> index
//===----------------------------------------------------------------------===//

// Reads the device `scalar` buffer (a Read effect on the operand) plus a stream
// synchronization. The Read-after-Write against the producing kernel's write
// keeps it correctly ordered (and, with no speculatable trait, un-hoistable).
// The known non-allocating effect also keeps this op valid if a custom pipeline
// enables ownership-based buffer deallocation.
void ReadbackDimOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  // Operand order is (ctx, scalar); attach the Read to the scalar operand.
  if (isa<MemRefType>(getScalar().getType()))
    effects.emplace_back(MemoryEffects::Read::get(),
                         &getOperation()->getOpOperand(1),
                         SideEffects::DefaultResource::get());
}

void ReadbackScalarOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  // Operand order is (ctx, scalar); attach the Read to the scalar operand.
  if (isa<MemRefType>(getScalar().getType()))
    effects.emplace_back(MemoryEffects::Read::get(),
                         &getOperation()->getOpOperand(1),
                         SideEffects::DefaultResource::get());
}

//===----------------------------------------------------------------------===//
// SizeOp: ins(x), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange SizeOp::getDpsInitsMutable() { return getYMutable(); }

void SizeOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// QuantizeLinearOp: ins(x, scale, zero_point), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange QuantizeLinearOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void QuantizeLinearOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

//===----------------------------------------------------------------------===//
// DequantizeLinearOp: ins(x, scale, zero_point), outs(y)
//===----------------------------------------------------------------------===//

MutableOperandRange DequantizeLinearOp::getDpsInitsMutable() {
  return getOutputMutable();
}

void DequantizeLinearOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  emitDpsMemoryEffects(getDpsInputOperands(), getDpsInitsMutable(), effects);
}

#define GET_OP_CLASSES
#include "hip/Dialect/Hip/IR/HipOps.cpp.inc"
