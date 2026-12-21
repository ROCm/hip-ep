/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"
#include "hip/Conversion/HipToLLVM/Passes.h"
#include "hip/Dialect/Hip/IR/RuntimeAccessOpInterface.h"

#include "mlir/Conversion/ConvertToLLVM/ToLLVMInterface.h"
#include "mlir/Dialect/Bufferization/Transforms/BufferViewFlowAnalysis.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"

namespace mlir {
namespace hip {

#define GEN_PASS_DEF_CONVERTHIPTOLLVMPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

//===----------------------------------------------------------------------===//
// ConvertHipToLLVM Pass
//===----------------------------------------------------------------------===//

struct ConvertHipToLLVMPass
    : public impl::ConvertHipToLLVMPassBase<ConvertHipToLLVMPass> {
  using Base::Base;
  explicit ConvertHipToLLVMPass(
      ArrayRef<HipToLLVMPatternPopulator> backendPatterns)
      : backendPatterns(backendPatterns) {}
  void runOnOperation() override;

private:
  /// Lowerings of the compiler backends the pipeline was built with.
  SmallVector<HipToLLVMPatternPopulator> backendPatterns;

  Type getMemRefStructType(OpBuilder &builder, int64_t rank,
                           unsigned addrSpace) {
    MLIRContext *ctx = builder.getContext();
    Type ptrType = LLVM::LLVMPointerType::get(ctx, addrSpace);
    Type i64Type = builder.getI64Type();
    Type sizeArrayType = LLVM::LLVMArrayType::get(i64Type, rank);
    Type strideArrayType = LLVM::LLVMArrayType::get(i64Type, rank);
    return LLVM::LLVMStructType::getLiteral(
        ctx, {ptrType, ptrType, i64Type, sizeArrayType, strideArrayType});
  }

  void unpackMemRefStructWithAddrCast(OpBuilder &builder, Location loc,
                                      Value memrefStruct, int64_t rank,
                                      SmallVectorImpl<Value> &args) {
    Type as0PtrType = LLVM::LLVMPointerType::get(builder.getContext(), 0);

    auto castToAs0 = [&](Value ptr) -> Value {
      auto ptrTy = cast<LLVM::LLVMPointerType>(ptr.getType());
      if (ptrTy.getAddressSpace() == 0)
        return ptr;
      return builder.create<LLVM::AddrSpaceCastOp>(loc, as0PtrType, ptr);
    };

    Value allocPtr = builder.create<LLVM::ExtractValueOp>(
        loc, memrefStruct, ArrayRef<int64_t>{kAllocPtrIdx});
    args.push_back(castToAs0(allocPtr));

    Value alignedPtr = builder.create<LLVM::ExtractValueOp>(
        loc, memrefStruct, ArrayRef<int64_t>{kAlignedPtrIdx});
    args.push_back(castToAs0(alignedPtr));

    args.push_back(builder.create<LLVM::ExtractValueOp>(
        loc, memrefStruct, ArrayRef<int64_t>{kOffsetIdx}));

    for (int64_t dim : llvm::seq<int64_t>(0, rank))
      args.push_back(builder.create<LLVM::ExtractValueOp>(
          loc, memrefStruct, ArrayRef<int64_t>{kSizesIdx, dim}));
    for (int64_t dim : llvm::seq<int64_t>(0, rank))
      args.push_back(builder.create<LLVM::ExtractValueOp>(
          loc, memrefStruct, ArrayRef<int64_t>{kStridesIdx, dim}));
  }

  // Split @main_graph into two functions so the runtime's simple (ctx, inputs)
  // ABI can reach the graph body:
  //
  //   main_graph_internal  the graph body, unchanged. It keeps MLIR's memref
  //     ABI: each memref arg is passed as its 3 + 2*rank scalar fields
  //     {allocatedPtr, alignedPtr, offset, sizes[rank], strides[rank]}, not as
  //     one struct. ("unpacked memref params" means this flat scalar form.)
  //   main_graph  a thin wrapper (called by inference_compute, not the EP
  //     directly) taking (ctx, inputs). Here `inputs` is a C array of pointers
  //     to memref descriptor structs that inference_compute built from the
  //     input tensors -- NOT the span_t the EP passes to inference_compute.
  //     For each input it loads the descriptor and unpacks it back into the
  //     scalar fields
  //     (unpackMemRefStructWithAddrCast, which also casts the two ptrs to
  //     addrspace(0)), then calls main_graph_internal. Outputs are NOT passed
  //     in: the graph allocates them via hip.alloc_output (the EP callback) and
  //     returns them by value, which the wrapper ignores.
  //
  // Example: 1 rank-1 input, 1 in-graph output.
  // Before (input already flattened to 5 = 3 + 2*1 scalars; returns the output
  // descriptor):
  //   llvm.func @main_graph(%ctx, %inAlloc, %inAligned, %inOff, %inSz, %inSt)
  //       -> !llvm.struct<(ptr,ptr,i64,array<1xi64>,array<1xi64>)> { ... }
  // After (wrapper takes only (ctx, inputs); the returned descriptor is
  // ignored, the output reaches the EP via the callback):
  //   llvm.func @main_graph_internal(<same 5 scalars>) -> !llvm.struct<...>
  //   llvm.func @main_graph(%ctx: ptr, %inputs: ptr) -> i32 {
  //     %sp = llvm.load (gep %inputs[0])       ; ptr to the descriptor
  //     %m  = llvm.load %sp                     ; the descriptor struct value
  //     %a  = llvm.extractvalue %m[0]          ; allocatedPtr  \  unpack into
  //     %al = llvm.extractvalue %m[1]          ; alignedPtr     > the 5 scalars
  //     %o  = llvm.extractvalue %m[2]          ; offset        /  the internal
  //     %s0 = llvm.extractvalue %m[3, 0]       ; sizes[0]      \  signature
  //     %t0 = llvm.extractvalue %m[4, 0]       ; strides[0]    /  expects
  //     %_  = llvm.call @main_graph_internal(%ctx, %a, %al, %o, %s0, %t0)
  //     llvm.return %c0_i32
  //   }
  LogicalResult transformMainFunction(ModuleOp module) {
    auto mainFunc = module.lookupSymbol<LLVM::LLVMFuncOp>("main_graph");
    if (!mainFunc)
      return success();

    auto inputCountAttr =
        module->getAttrOfType<IntegerAttr>("hipdnn.input_count");
    auto outputCountAttr =
        module->getAttrOfType<IntegerAttr>("hipdnn.output_count");
    auto inputShapesAttr =
        module->getAttrOfType<ArrayAttr>("hipdnn.input_shapes");
    auto outputShapesAttr =
        module->getAttrOfType<ArrayAttr>("hipdnn.output_shapes");

    if (!inputCountAttr || !outputCountAttr || !inputShapesAttr ||
        !outputShapesAttr) {
      COMPILER_DEBUG_LOG(
          "[HipToLLVM] Warning: No metadata found, skipping @main_graph "
          "transformation\n");
      return success();
    }

    int64_t inputCount = inputCountAttr.getInt();
    int64_t outputCount = outputCountAttr.getInt();

    if ((int64_t)inputShapesAttr.size() != inputCount ||
        (int64_t)outputShapesAttr.size() != outputCount)
      return module.emitError("Metadata mismatch: shapes array size != count");

    // Each memref is 3 + 2*rank scalar params (allocatedPtr, alignedPtr,
    // offset, sizes[rank], strides[rank]). @main_graph has context + inputs
    // only; outputs are returned by value and add no param.
    constexpr unsigned kMemRefPtrs = 2;   // allocatedPtr + alignedPtr
    constexpr unsigned kMemRefOffset = 1; // offset scalar
    unsigned expectedParams = 1;          // context
    for (auto shapeAttr : inputShapesAttr) {
      int64_t rank = cast<DenseI64ArrayAttr>(shapeAttr).size();
      expectedParams += kMemRefPtrs + kMemRefOffset + rank + rank;
    }

    unsigned actualParams = mainFunc.getFunctionType().getNumParams();
    if (actualParams != expectedParams) {
      return module.emitError()
             << "[HipToLLVM] @main_graph parameter count mismatch: expected "
             << expectedParams << ", got " << actualParams;
    }

    OpBuilder builder(module.getContext());
    Location loc = mainFunc.getLoc();

    // Rename the original main_graph so we can add a (ctx, inputs) wrapper that
    // unpacks the input memref structs and forwards the call. No outputs arg.
    mainFunc.setName("main_graph_internal");
    mainFunc.setLinkage(LLVM::Linkage::Private);

    Type ptrType = LLVM::LLVMPointerType::get(builder.getContext(), 0);
    Type i32Type = builder.getI32Type();
    SmallVector<Type> newParamTypes{ptrType, ptrType}; // (ctx, inputs)
    auto newFuncType = LLVM::LLVMFunctionType::get(i32Type, newParamTypes);

    // Create the (ctx, inputs) wrapper.
    builder.setInsertionPoint(mainFunc);
    auto newMainFunc =
        builder.create<LLVM::LLVMFuncOp>(loc, "main_graph", newFuncType);
    newMainFunc.setLinkage(LLVM::Linkage::Private);

    newMainFunc->setAttr(
        "passthrough",
        builder.getArrayAttr({builder.getStringAttr("noinline")}));

    Block *entryBlock = newMainFunc.addEntryBlock(builder);
    builder.setInsertionPointToStart(entryBlock);

    Value ctxArg = entryBlock->getArgument(0);
    Value inputsArg = entryBlock->getArgument(1);

    SmallVector<Value> mainInternalArgs;
    mainInternalArgs.push_back(ctxArg);

    for (int64_t i : llvm::seq<int64_t>(0, inputCount)) {
      int64_t rank = cast<DenseI64ArrayAttr>(inputShapesAttr[i]).size();
      Value inputIdxVal = builder.create<LLVM::ConstantOp>(
          loc, i32Type, builder.getI32IntegerAttr(i));
      Value inputSlotPtr = builder.create<LLVM::GEPOp>(
          loc, ptrType, ptrType, inputsArg, ValueRange{inputIdxVal});
      Value inputStructPtr =
          builder.create<LLVM::LoadOp>(loc, ptrType, inputSlotPtr);
      Type memrefStructType = getMemRefStructType(builder, rank, 1);
      Value inputMemref =
          builder.create<LLVM::LoadOp>(loc, memrefStructType, inputStructPtr);
      unpackMemRefStructWithAddrCast(builder, loc, inputMemref, rank,
                                     mainInternalArgs);
    }

    // Call the internal graph and return 0. Outputs are not out-params: the
    // graph allocates them via hip.alloc_output and returns them by value, so
    // any returned descriptor is ignored (the output reaches the EP through the
    // callback). A zero-output graph returns void, so there is nothing to
    // ignore.
    builder.create<LLVM::CallOp>(loc, mainFunc, mainInternalArgs);
    Value zero = builder.create<LLVM::ConstantOp>(loc, i32Type,
                                                  builder.getI32IntegerAttr(0));
    builder.create<LLVM::ReturnOp>(loc, zero);

    COMPILER_DEBUG_LOG("[HipToLLVM] Transformed @main_graph signature: "
                       << actualParams << " params -> " << newParamTypes.size()
                       << " params\n");
    return success();
  }
};

// Keys for the kv_seqlen operands of hip.gqa_cached and hip.mla_attention.
// Two calls share a key only when they read the same buffer and no op in
// between may write it, so the runtime can reuse the lengths it read on the
// host for the first call. The runtime cannot tell this from the address:
// memory planning may put a later length tensor where an earlier one was.
// Only straight-line code of a function nothing references runs once per
// Compute; calls in loops, other regions and outlined Loop, Scan or If
// bodies get no key, so the runtime reads their lengths every time.
static DenseMap<Operation *, int32_t> collectKvSeqlenKeys(ModuleOp module) {
  auto lengthsOf = [](Operation *op) -> Value {
    if (auto kv = dyn_cast<GqaCachedOp>(op))
      return kv.getKvSeqlen();
    if (auto mla = dyn_cast<MlaAttentionOp>(op))
      return mla.getKvSeqlen();
    return {};
  };
  DenseMap<Operation *, int32_t> keys;
  int32_t next = 0;
  BufferViewFlowAnalysis aliases(module);
  BufferOriginAnalysis origins(module);
  // A lengths buffer read since its last possible write. A memref.view of a
  // hip.get_pool pool stands for one allocation: the pool planner keeps
  // buffers that are live at the same time disjoint, so only values derived
  // from the view share its memory. Other lengths share memory with every
  // value that may come from the same allocation. Writes the analysis cannot
  // attribute to a value (unknown ops, calls, effects on no value) may reach
  // them too, unless they come only from allocations or pool views that no op
  // with unknown effects receives: such an op may keep the buffer for a later
  // one to write. Lengths in the host scratch get no key: every
  // hip.get_host_scratch returns the same buffer.
  struct Live {
    int32_t key;
    Value lengths;
    DenseSet<Value> poolViews;
    bool allocated;
  };
  auto escapes = [](Value value) {
    return llvm::any_of(value.getUsers(), [](Operation *user) {
      return hasUnknownEffects(user);
    });
  };
  auto track = [&](Value lengths) -> std::optional<Live> {
    Live live{0, lengths, {}, true};
    for (Value value = lengths;;) {
      auto viewLike = value.getDefiningOp<ViewLikeOpInterface>();
      if (!viewLike)
        break;
      if (isa<memref::ViewOp>(viewLike.getOperation()) &&
          viewLike.getViewSource().getDefiningOp<GetPoolOp>()) {
        for (Value view : aliases.resolve(value))
          live.poolViews.insert(view);
        live.allocated = !llvm::any_of(live.poolViews, escapes);
        live.key = next++;
        return live;
      }
      value = viewLike.getViewSource();
    }
    for (Value v : aliases.resolveReverse(lengths)) {
      if (!isa<BaseMemRefType>(v.getType()) || !aliases.mayBeTerminalBuffer(v))
        continue;
      Operation *def = v.getDefiningOp();
      if (def && isa<GetHostScratchOp>(def))
        return std::nullopt;
      if (!def || !hasEffect<MemoryEffects::Allocate>(def, v) ||
          llvm::any_of(aliases.resolve(v), escapes))
        live.allocated = false;
    }
    live.key = next++;
    return live;
  };
  auto mayWrite = [&](Operation *op, const Live &live) {
    auto aliasesLengths = [&](Value value) {
      if (!isa<BaseMemRefType>(value.getType()))
        return false;
      if (!live.poolViews.empty())
        return live.poolViews.contains(value);
      return origins.isSameAllocation(value, live.lengths) != false;
    };
    return op
        ->walk([&](Operation *inner) {
          if (hasUnknownEffects(inner)) {
            if (!live.allocated ||
                llvm::any_of(inner->getOperands(), aliasesLengths))
              return WalkResult::interrupt();
            return WalkResult::advance();
          }
          auto effects = dyn_cast<MemoryEffectOpInterface>(inner);
          if (!effects)
            return WalkResult::advance();
          SmallVector<MemoryEffects::EffectInstance> instances;
          effects.getEffects(instances);
          for (const auto &instance : instances) {
            if (!isa<MemoryEffects::Write>(instance.getEffect()))
              continue;
            Value value = instance.getValue();
            if (value ? aliasesLengths(value) : !live.allocated)
              return WalkResult::interrupt();
          }
          return WalkResult::advance();
        })
        .wasInterrupted();
  };
  module.walk([&](FunctionOpInterface func) {
    Region &body = func.getFunctionBody();
    if (!body.hasOneBlock() ||
        !SymbolTable::symbolKnownUseEmpty(func.getOperation(), module))
      return;
    llvm::MapVector<Value, Live> live;
    for (Operation &op : body.front()) {
      if (Value lengths = lengthsOf(&op)) {
        auto it = live.find(lengths);
        if (it == live.end()) {
          if (std::optional<Live> tracked = track(lengths))
            it = live.insert({lengths, std::move(*tracked)}).first;
        }
        if (it != live.end())
          keys[&op] = it->second.key;
      }
      live.remove_if(
          [&](const auto &entry) { return mayWrite(&op, entry.second); });
    }
  });
  return keys;
}

static void
populateLoweringPatterns(LLVMTypeConverter &typeConverter,
                         RewritePatternSet &patterns,
                         const DenseMap<Operation *, Value> &hostScalars,
                         const DenseMap<Operation *, int32_t> &kvSeqlenKeys) {
  // HIP dialect-specific lowerings
  populateMemoryLoweringPatterns(typeConverter, patterns);
  populateConvLoweringPatterns(typeConverter, patterns);
  populateConvTransposeLoweringPatterns(typeConverter, patterns);
  populateMatmulLoweringPatterns(typeConverter, patterns);
  populateRocMlirLoweringPatterns(typeConverter, patterns);
  populateWinogradConvLoweringPatterns(typeConverter, patterns);
  populateElementwiseLoweringPatterns(typeConverter, patterns);
  populatePowerLoweringPatterns(typeConverter, patterns);
  populateActivationLoweringPatterns(typeConverter, patterns);
  populateBiasGeluLoweringPatterns(typeConverter, patterns);
  populateFastGeluLoweringPatterns(typeConverter, patterns);
  populateTriluLoweringPatterns(typeConverter, patterns);
  populateNormLoweringPatterns(typeConverter, patterns);
  populateGatherLoweringPatterns(typeConverter, patterns);
  populateGatherElementsLoweringPatterns(typeConverter, patterns);
  populateTopKLoweringPatterns(typeConverter, patterns);
  populateRandomNormalLikeLoweringPatterns(typeConverter, patterns);
  populateArgMaxLoweringPatterns(typeConverter, patterns);
  populateScatterElementsLoweringPatterns(typeConverter, patterns);
  populateCompressLoweringPatterns(typeConverter, patterns);
  populateOneHotLoweringPatterns(typeConverter, patterns);
  populateRangeLoweringPatterns(typeConverter, patterns);
  populateCastLoweringPatterns(typeConverter, patterns);
  populateReduceLoweringPatterns(typeConverter, patterns);
  populateTransposeLoweringPatterns(typeConverter, patterns);
  populateCopyOpsLoweringPatterns(typeConverter, patterns);
  populateRopeLoweringPatterns(typeConverter, patterns);
  populateGqaLoweringPatterns(typeConverter, patterns, hostScalars);
  populateMlaAttentionLoweringPatterns(typeConverter, patterns, kvSeqlenKeys);
  populateGqaCachedLoweringPatterns(typeConverter, patterns, kvSeqlenKeys);
  populateMultiHeadAttentionLoweringPatterns(typeConverter, patterns);
  populatePagedAttentionLoweringPatterns(typeConverter, patterns);
  populateMatMulNBitsLoweringPatterns(typeConverter, patterns);
  populateDequantBnb4LoweringPatterns(typeConverter, patterns);
  populateQMoELoweringPatterns(typeConverter, patterns);
  populateQMoEAmdLoweringPatterns(typeConverter, patterns);
  populateGatherBlockQuantizedLoweringPatterns(typeConverter, patterns);
  populateQdqLoweringPatterns(typeConverter, patterns);
  populateGemmLoweringPatterns(typeConverter, patterns);
  populateLinearAttentionLoweringPatterns(typeConverter, patterns);
  populateGatedDeltaNetLoweringPatterns(typeConverter, patterns);
#ifdef HIPDNN_EP_BUILD_GGML
  populateKQuantLoweringPatterns(typeConverter, patterns);
#endif
  populateDynamicSparseAttentionLoweringPatterns(typeConverter, patterns);
  populateSparseAttentionIndexerLoweringPatterns(typeConverter, patterns);
  populatePackedSparseAttentionIndexerLoweringPatterns(typeConverter, patterns);
  populateSparsePagedAttentionLoweringPatterns(typeConverter, patterns);
  populateGraphLoweringPatterns(typeConverter, patterns);
  populateLoopLoweringPatterns(typeConverter, patterns);
  populateScanLoweringPatterns(typeConverter, patterns);
  populateIfLoweringPatterns(typeConverter, patterns);
  populateCausalConvWithStateLoweringPatterns(typeConverter, patterns);
  populateNGramHashMappingLoweringPatterns(typeConverter, patterns);
  populateWhereLoweringPatterns(typeConverter, patterns);
  populateBitwiseLoweringPatterns(typeConverter, patterns);
  populateEqualLoweringPatterns(typeConverter, patterns);
  populateOrLoweringPatterns(typeConverter, patterns);
  populateAndLoweringPatterns(typeConverter, patterns);
  populateDivLoweringPatterns(typeConverter, patterns);
  populateUnaryElementwiseLoweringPatterns(typeConverter, patterns);
  populateCumSumLoweringPatterns(typeConverter, patterns);
  populatePadLoweringPatterns(typeConverter, patterns);
  populateTileLoweringPatterns(typeConverter, patterns);
  populateExpandLoweringPatterns(typeConverter, patterns);
  populateLessLoweringPatterns(typeConverter, patterns);
  populateGatherNDLoweringPatterns(typeConverter, patterns);
  populateModLoweringPatterns(typeConverter, patterns);
  populateSliceLoweringPatterns(typeConverter, patterns);
  populateScatterNDLoweringPatterns(typeConverter, patterns);
  populateTensorScatterLoweringPatterns(typeConverter, patterns);
  populateNonZeroLoweringPatterns(typeConverter, patterns);
  populateNonMaxSuppressionLoweringPatterns(typeConverter, patterns);
  populateReadbackDimLoweringPatterns(typeConverter, patterns, hostScalars);
  populateReadbackScalarLoweringPatterns(typeConverter, patterns, hostScalars);
  populateSizeLoweringPatterns(typeConverter, patterns);
  populatePoolLoweringPatterns(typeConverter, patterns);
  populateResizeLoweringPatterns(typeConverter, patterns);
  populateGridSampleLoweringPatterns(typeConverter, patterns);
  populateRoiAlignLoweringPatterns(typeConverter, patterns);
  populateGlobalPoolLoweringPatterns(typeConverter, patterns);
  populateQElementwiseLoweringPatterns(typeConverter, patterns);
  populateReduceProductLoweringPatterns(typeConverter, patterns);
  populateQMatMulLoweringPatterns(typeConverter, patterns);
  populateQGemmLoweringPatterns(typeConverter, patterns);
  populateQConvLoweringPatterns(typeConverter, patterns);
  populateQLinearConvLoweringPatterns(typeConverter, patterns);
  populateQLinearMatMulLoweringPatterns(typeConverter, patterns);
  populateQLpNormalizationLoweringPatterns(typeConverter, patterns);
  populateQSigmoidLoweringPatterns(typeConverter, patterns);

  // Standard dialect lowerings
  // Bundle func/memref/arith/cf lowering with HIP lowering to minimize
  // unrealized casts at the memref/LLVM boundary. Running them as separate
  // stages would require a reconcile-unrealized-casts cleanup pass.
  populateFuncToLLVMConversionPatterns(typeConverter, patterns);
  populateFinalizeMemRefToLLVMConversionPatterns(typeConverter, patterns);
  // ArithToLLVM has no direct lowering for arith.{ceil,floor}div{s,u}i; these
  // must first be expanded into primitive arith ops (cmp/sub/add/div/select),
  // so the expand patterns and the ToLLVM patterns form a pair that must be
  // populated together. Upstream's -convert-arith-to-llvm pass does exactly
  // this; because we hand-roll the pattern set, we replicate the pairing.
  // Omitting the expand patterns lets a stray ceildivsi (e.g. from
  // dynamic-shape index arithmetic) survive applyPartialConversion and abort
  // MLIR->LLVM translation with "missing LLVMTranslationDialectInterface".
  arith::populateCeilFloorDivExpandOpsPatterns(patterns);
  arith::populateArithToLLVMConversionPatterns(typeConverter, patterns);
  cf::populateControlFlowToLLVMConversionPatterns(typeConverter, patterns);
}

// A promised interface is not necessarily registered. The standard dialect
// patterns above handle those cases without querying an unresolved promise.
static void populateDialectLowerings(Dialect *dialect,
                                     LLVMTypeConverter &typeConverter,
                                     RewritePatternSet &patterns,
                                     LLVMConversionTarget &target) {
  if (!dialect || dialect->hasPromisedInterface(
                      dialect->getTypeID(),
                      ConvertToLLVMPatternInterface::getInterfaceID()))
    return;
  if (auto *iface = dyn_cast<ConvertToLLVMPatternInterface>(dialect))
    iface->populateConvertToLLVMConversionPatterns(target, typeConverter,
                                                   patterns);
}

void ConvertHipToLLVMPass::runOnOperation() {
  ModuleOp module = getOperation();
  MLIRContext *ctx = module.getContext();
  LLVMTypeConverter typeConverter(ctx);
  // Scratch placement and the runtime memref ABI both use 64-bit indices.
  if (typeConverter.getIndexTypeBitwidth() != 64) {
    module.emitError("HIP runtime requires 64-bit indices");
    return signalPassFailure();
  }
  // Establish native type/legality rules before plugins extend them.
  typeConverter.addConversion([ctx](ContextType) -> Type {
    return LLVM::LLVMPointerType::get(ctx, 0);
  });
  RewritePatternSet patterns(ctx), alternatives(ctx);
  LLVMConversionTarget target(*ctx);
  target.addLegalDialect<LLVM::LLVMDialect>();
  target.addIllegalDialect<HipDialect>();
  target.addIllegalOp<memref::AllocOp, memref::DeallocOp>();
  target.addLegalOp<ModuleOp>();
  DenseSet<Dialect *> seenDialects;
  SmallVector<Operation *> mappedInputOps;
  SmallVector<Value> scratches;
  bool badWinogradInput = false;
  module.walk([&](Operation *op) {
    // Checked on the unconverted IR: the pattern cannot see the producer of
    // its input once that has been lowered.
    if (auto conv = dyn_cast<WinogradConvOp>(op))
      badWinogradInput |= failed(verifyWinogradConvInputGuard(conv));
    Dialect *dialect = op->getDialect();
    if (seenDialects.insert(dialect).second)
      populateDialectLowerings(dialect, typeConverter, alternatives, target);
    if (auto scratch = dyn_cast<GetHostScratchOp>(op))
      scratches.push_back(scratch.getResult());
    if (auto access = dyn_cast<RuntimeAccessOpInterface>(op))
      if (access.supportsHostMappedInputs())
        mappedInputOps.push_back(op);
  });
  if (badWinogradInput)
    return signalPassFailure();

  RuntimeAccessOverrides overrides(alternatives);
  llvm::erase_if(mappedInputOps, [&](Operation *op) {
    return !overrides.contains(op->getName());
  });
  // Placement may have relied on mapped-input support before a plugin was
  // loaded. Check consumers of scratch-derived views, not unrelated ops.
  if (!scratches.empty() && !mappedInputOps.empty()) {
    BufferViewFlowAnalysis aliases(module);
    DenseSet<Value> scratchAliases;
    for (Value scratch : scratches)
      for (Value alias : aliases.resolve(scratch))
        scratchAliases.insert(alias);
    for (Operation *op : mappedInputOps)
      if (llvm::any_of(op->getOperands(), [&](Value operand) {
            return scratchAliases.contains(operand);
          })) {
        op->emitError("alternative lowering has no host-mapped input contract");
        return signalPassFailure();
      }
  }

  const auto hostScalars = collectHostScalarValues(
      module, overrides, typeConverter.getIndexTypeBitwidth(),
      reportHostScalars);
  const auto kvSeqlenKeys = collectKvSeqlenKeys(module);
  populateLoweringPatterns(typeConverter, patterns, hostScalars, kvSeqlenKeys);
  for (HipToLLVMPatternPopulator populate : backendPatterns)
    populate(typeConverter, patterns);
  // Preserve native-before-plugin order for equal-benefit patterns.
  for (auto &pattern : alternatives.getNativePatterns())
    patterns.add(std::move(pattern));
  patterns.add(std::move(alternatives.getPDLPatterns()));
  if (failed(applyPartialConversion(module, target, std::move(patterns))))
    return signalPassFailure();

  // A ui8 If condition is compared as signless i8. Lowering the readback
  // inserts the reverse cast, and that round trip is not executable LLVM.
  // Drop casts whose chain returns to the original type.
  SmallVector<UnrealizedConversionCastOp> casts;
  module.walk(
      [&](UnrealizedConversionCastOp castOp) { casts.push_back(castOp); });
  reconcileUnrealizedCasts(casts);

  if (failed(transformMainFunction(module)))
    signalPassFailure();
}

} // namespace

std::unique_ptr<Pass> createConvertHipToLLVMPass() {
  return std::make_unique<ConvertHipToLLVMPass>();
}

std::unique_ptr<Pass> createConvertHipToLLVMPass(
    ArrayRef<HipToLLVMPatternPopulator> backendPatterns) {
  return std::make_unique<ConvertHipToLLVMPass>(backendPatterns);
}

} // namespace hip
} // namespace mlir
