/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Dialect/Hip/Transforms/Pipelines.h"
#include "hip/Compiler/PluginRegistry.h"
#include "hip/Conversion/HipToLLVM/Passes.h"
#include "hip/Conversion/OnnxToHip/Passes.h"
#ifdef HIPDNN_EP_BUILD_GGML
#include "hip/Conversion/GgmlToHip/Passes.h"
#endif
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "hip/debug_log.h"

#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/BufferizationToMemRef/BufferizationToMemRef.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/Passes.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

#include "compilation_options_generated.h"

using namespace mlir;

//===----------------------------------------------------------------------===//
// Compiler backends. The only place the HIP pipeline reaches a backend built
// into hip-ep: Loom with HIP_EP_ENABLE_LOOM (docs/design/
// packed-matmul-loom-backend.md). Without one, every hook is empty.
//===----------------------------------------------------------------------===//

#ifdef HIP_EP_ENABLE_LOOM
#include "hip/Loom/Loom.h"

namespace compiler_backends {
namespace {
namespace loom = mlir::hip::loom;

/// Block encodings whose hip.matmul_packed Loom compiles.
std::vector<std::string> packedMatmulEncodings() {
  return loom::getAcceptedEncodings();
}

/// Identity of everything that can change Loom's output.
std::string identity() { return "loom:" + loom::getPackageIdentity(); }

/// convert-hip-to-llvm lowers Loom's compiled hip.matmul_packed.
SmallVector<mlir::hip::HipToLLVMPatternPopulator> loweringPatterns() {
  return {loom::populatePackedMatmulLoweringPatterns};
}

/// Compiles each hip.matmul_packed ahead of time, after bufferization and
/// before op-state slots are assigned.
void addCompilePasses(OpPassManager &pm) {
  pm.addPass(loom::createCompilePackedMatmulPass());
}

void registerPasses() {
  registerPass([] { return loom::createCompilePackedMatmulPass(); });
}

} // namespace
} // namespace compiler_backends
#else
namespace compiler_backends {
namespace {
std::vector<std::string> packedMatmulEncodings() { return {}; }
std::string identity() { return {}; }
SmallVector<mlir::hip::HipToLLVMPatternPopulator> loweringPatterns() {
  return {};
}
void addCompilePasses(OpPassManager &) {}
void registerPasses() {}
} // namespace
} // namespace compiler_backends
#endif

namespace {

/// Append every plugin pass requested for `slot` to `pm`, resolving each by
/// name through MLIR's pass registry (the same path `--pass=foo` takes), so a
/// typo in a plugin's requestPipelineSlot surfaces as a warning, not a silent
/// miss. No-op (one vector lookup) when no plugin requested this slot.
//
// Name-lookup caveat: this TU has `using namespace mlir;` AND includes
// PluginRegistry.h, so both `mlir::hip` (the dialect) and `::hip` (plugin
// infra) are visible -- an unqualified `hip::` is AMBIGUOUS here. Spell dialect
// passes `mlir::hip::create...Pass()` and registry calls
// `::hip::compiler::...`. (A bare `hip::` compiles on main, where
// PluginRegistry.h is absent, but not here.)
void addPluginPassesForSlot(OpPassManager &pm,
                            ::hip::compiler::PipelineSlot slot) {
  auto passNames = ::hip::compiler::pluginPassesForSlot(slot);
  if (passNames.empty())
    return;
  for (llvm::StringRef passName : passNames) {
    // Resolve into this (module-level) pass manager, exactly like
    // --pass-pipeline; warn rather than silently skip on failure (causes
    // below).
    if (failed(parsePassPipeline(passName, pm))) {
      llvm::errs()
          << "[plugin] WARNING: could not add pass pipeline '" << passName
          << "' requested for pipeline slot " << static_cast<int>(slot)
          << ". Check that the pass was registered (registerPass<>()) and the "
             "plugin is statically linked into this host, and that the string "
             "carries the right anchor nesting (e.g. func.func(<arg>) for a "
             "FuncOp pass).\n";
    }
  }
}

/// Add shape normalizations used only to improve hip-pool-allocs:
///   - resolve-memref-dims folds `memref.dim` through view chains to the root
///     buffer.
///   - CSE removes repeated size queries exposed by late allocation rewrites.
///   - canonicalize folds identities exposed by CSE, such as select(c, d, d).
///   - hoist-alloc-size-arith moves pure size computations before the earliest
///     allocation their dependencies allow.
/// Omitting these steps preserves correctness but may split allocations into
/// more dominance domains and increase peak memory. Run these after view
/// creation and immediately before pooling.
void addPoolAllocsShapePreconditionPasses(OpPassManager &pm) {
  pm.addNestedPass<func::FuncOp>(mlir::hip::createResolveMemRefDimsPass());
  pm.addNestedPass<func::FuncOp>(mlir::createCSEPass());
  pm.addNestedPass<func::FuncOp>(mlir::createCanonicalizerPass());
  pm.addNestedPass<func::FuncOp>(mlir::hip::createHoistAllocSizeArithPass());
}

struct VerifyNoConstantCarriersPass
    : PassWrapper<VerifyNoConstantCarriersPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifyNoConstantCarriersPass)

  void runOnOperation() override {
    bool found = false;
    getOperation().walk([&](mlir::hip::ConstantOp op) {
      op.emitError("hip.constant survived past hip-externalize-constants; "
                   "plugins must emit carriers at AfterConvertOnnxToHip, not "
                   "at BeforeBufferization");
      found = true;
    });
    if (found)
      signalPassFailure();
  }
};

std::unique_ptr<Pass> createVerifyNoConstantCarriersPass() {
  return std::make_unique<VerifyNoConstantCarriersPass>();
}

} // namespace

/// Common tail of the ONNX-to-HIP pipeline after the OnnxToHip pass.
///
/// Graph outputs use the output-allocator ABI: `hip-use-output-allocator` runs
/// at slot 4.5, rewriting each returned `memref.alloc` into `hip.alloc_output`
/// (allocated in-graph at runtime via the EP's output-allocator callback).
/// It must run before pool-allocs (slot 6); the reason is at that slot. See
/// docs/design/output-allocator-design.md.
void mlir::hip::buildOnnxToHipPipelineTail(
    OpPassManager &pm, const mlir::hip::OnnxToHipPipelineOptions &options,
    morphizen::FileSystem *fs) {
  // Fold a Relu, hip.max(norm, +0), into the norm that feeds it. First in the
  // tail because on the rocMLIR path the tail follows the fusion: the norm's
  // ReLU gives +0 for a NaN, as the hip.max that is still a HIP op does, where
  // a hip.max the fusion outlined returns the NaN.
  pm.addNestedPass<func::FuncOp>(createFoldNormEpiloguePass());

  // hip.conv_transpose only has a rank-4 MIOpen lowering. Decompose supported
  // rank-3 transposed convolutions while they are still tensor ops so the
  // regular HIP-to-LLVM pipeline can lower their rank-4 hip.conv residues.
  // The rocMLIR path runs the same pass in its separate pre-fusion head.
  pm.addNestedPass<func::FuncOp>(mlir::hip::createDecomposeConvTransposePass());

  // 1a*. Resolve constant-index `tensor.extract` of assembled constant
  //      vectors (ONNX shape vectors) to the scalar they read, so 1b sees
  //      them as constants and no host readback is left for them. Reads
  //      inline `hip.constant` payloads, so it must precede
  //      `hip-externalize-constants`.
  pm.addNestedPass<func::FuncOp>(mlir::hip::createFoldConstantExtractsPass());

  // 1b. Refine `?` (kDynamic) dims on HIP DPS op result types using each
  //     op's `ReifyRankedShapedTypeOpInterface` impl. Placed here so the
  //     refinements propagate through bufferize and into pool / alloc
  //     sizing computations downstream, and run BEFORE the unrefined
  //     `?` dims would otherwise materialise as `memref.dim` ops on the
  //     pool buffer at the top of the function.
  //
  //     Idempotent and a no-op on functions whose ops either don't carry
  //     the interface or expose no further refinable dims — safe to run
  //     unconditionally regardless of how many HIP ops currently
  //     implement the interface. See `docs/design/hip-shape-inference.md`
  //     for the design and `test/lit/Dialect/hip-infer-shapes.mlir` for
  //     the reference cases.
  pm.addPass(mlir::hip::createInferShapesPass());

  // 1b*. HIP-to-HIP pattern rewriting, Such as Q/DQ fusion
  pm.addPass(mlir::hip::createHipFusionTransformPass());

  // 1b**. Sibling fp16 hip.matmul projections of one activation with exclusive
  //      constant weights become one wider matmul plus slices, so a single-row
  //      decode step reads the activation once and launches one GEMV. Runs
  //      after hip-fusion-transform so matmul-matching patterns see the
  //      unsliced ops, and before externalization, which hides weights behind
  //      carriers this pass cannot read.
  {
    mlir::hip::MergeSiblingMatmulsPassOptions mergeOptions;
    mergeOptions.requireKernelReaders = false;
    mergeOptions.decodeGemvOnly = true;
    pm.addNestedPass<func::FuncOp>(
        mlir::hip::createMergeSiblingMatmulsPass(mergeOptions));
  }

  // Fold the hip.batch_norm ops that hip-fusion-transform recovered from
  // elementwise chains. It must precede externalization, which turns the
  // inline and file-backed parameters it reads into memory-backed ones.
  pm.addNestedPass<func::FuncOp>(mlir::hip::createFoldBatchNormPass());

  // Apply constant storage policy only after HIP shape inference has consumed
  // every inspectable dense carrier payload. This keeps compile-time shape
  // values visible through conversion and reification while still replacing
  // every carrier before canonicalization, CSE, and bufferization.
  if (fs) {
    pm.addPass(mlir::hip::createExternalizeConstantsPass(
        fs, options.externalizeMinNumElements, options.skipConstantData,
        options.qmoeExpertOffload));
  } else {
    mlir::hip::ExternalizeConstantsPassOptions externalizeOptions;
    externalizeOptions.externalizeOutputDir = options.externalizeOutputDir;
    externalizeOptions.externalizeMinNumElements =
        options.externalizeMinNumElements;
    externalizeOptions.skipConstantData = options.skipConstantData;
    externalizeOptions.qmoeExpertOffload = options.qmoeExpertOffload;
    pm.addPass(mlir::hip::createExternalizeConstantsPass(
        std::move(externalizeOptions)));
  }

  // 1b'. Canonicalize + CSE immediately after shape inference and constant
  //      externalization. The dynamic-shape op conversions (e.g. pool /
  //      reduce) size each dynamic result dim by emitting `tensor.dim` of a
  //      (statically-typed) producer plus a little index arithmetic, then build
  //      the `tensor.empty` init from those values. InferShapes above has just
  //      tightened many of those producers to static dims, so canonicalization
  //      now folds `tensor.dim` of a static dim to a constant, collapses the
  //      dependent arithmetic, and DCEs the dead shape computations; CSE
  //      dedups the identical per-dim recomputations the per-op conversions
  //      emit independently. Both run before bufferize so
  //      `--hip-pool-allocs` sees folded constant dims instead of fragmented
  //      `memref.dim` chains (un-folded chains split the pool and pessimize
  //      buffer reuse).
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  // 1b''. Repair the one unsafe consequence of the CSE above: when it merges
  //       the seed `tensor.empty`s of two init operands of the SAME op, the
  //       tied results bufferize into one buffer and an op that reads back its
  //       own outputs (e.g. `hip.gqa` present_key/present_value) miscompiles.
  //       This re-points each such duplicate at a fresh, non-aliasing
  //       `bufferization.alloc_tensor`. It MUST run after the CSE that creates
  //       the duplication and before `one-shot-bufferize` locks in the shared
  //       buffer; it is the surgical alternative to a blanket
  //       `empty-tensor-to-alloc-tensor` (which would also undo the benign
  //       merges the CSE above is here to make). See
  //       SplitDuplicateDpsInits.cpp.
  pm.addNestedPass<func::FuncOp>(mlir::hip::createSplitDuplicateDpsInitsPass());

  // 1c. Fold `tensor.dim` queries on `tensor.expand_shape` /
  //     `tensor.collapse_shape` chains into arithmetic on the chain
  //     root's dims, in the tensor domain, before one-shot-bufferize.
  //     The reshape ops' shape SSA (`output_shape` and reassociation
  //     maps) is opaque to the post-bufferize `memref.dim` patterns,
  //     so this is the last useful position.  Without it, downstream
  //     `--hip-pool-allocs` sees one scattered dim query per reshape
  //     site and fragments them into many single-alloc dominance
  //     domains -- a pooling-efficiency cost (one tiny pool each), not
  //     a failure -- on graphs with per-layer same-rank dynamic
  //     `onnx.Reshape` (typical: norm / projection chains).  See
  //     `ResolveTensorDims.cpp`.
  pm.addNestedPass<func::FuncOp>(mlir::hip::createResolveTensorDimsPass());

  // Plugin slot: BeforeBufferization. Vendors often want to lower or
  // canonicalize hip.* ops before bufferization fixes the type system
  // to memrefs.
  addPluginPassesForSlot(pm,
                         ::hip::compiler::PipelineSlot::BeforeBufferization);

  // A BeforeBufferization plugin runs after the supported constant-producer
  // boundary. Diagnose any carrier it introduced before One-Shot Bufferize
  // reports the much less actionable "op was not bufferized".
  pm.addPass(createVerifyNoConstantCarriersPass());

  // 2. Bufferize tensor IR to memref IR
  //
  // Use IdentityLayoutMap for function boundaries: all EP inputs/outputs come
  // from the ORT runtime as contiguous (row-major) tensors, and
  // GenerateInterface::buildMemrefDescriptor always constructs memref
  // descriptors with contiguous strides (stride[i] = product of sizes[i+1..]).
  // The default InferLayoutMap falls back to FullyDynamicLayoutMap for ops like
  // collapse_shape/expand_shape, producing strided<[?, ?, ?], offset: ?>
  // memrefs that cannot be lowered to LLVM.
  bufferization::OneShotBufferizePassOptions bufferizeOpts;
  bufferizeOpts.bufferizeFunctionBoundaries = true;
  bufferizeOpts.functionBoundaryTypeConversion =
      bufferization::LayoutMapOption::IdentityLayoutMap;
  // onnx.Loop scan outputs lower to scf.while and yield a new tensor each
  // iteration (concat along the iteration axis). One-Shot otherwise requires
  // every scf.condition / scf.yield tensor to be the same buffer as the
  // matching iter arg, and it pairs those operands by index with the *before*
  // block. After canonicalization the before block still carries the i1 trip
  // condition while the after block does not, so that pairing does not hold.
  // No scf.for exists yet at this point (linalg-to-loops runs later).
  bufferizeOpts.allowReturnAllocsFromLoops = true;
  // Opt-in: skip One-Shot's RaW-conflict analysis (super-linear in op count;
  // the sole hotspot on very large single-function graphs) by copying before
  // every write instead of proving in-place safety. Gated because those extra
  // copies cost runtime performance, so default OFF keeps the optimal in-place
  // path; set HIPDNN_EP_BUFFERIZE_COPY_BEFORE_WRITE=1 to trade that for compile
  // time on huge models.
  // TODO: revisit the known upstream super-linear scaling in One-Shot's
  // RaW/alias analysis for a real fix -- e.g. memoize the aliasing
  // read/write-set construction -- so large models keep the in-place path
  // without this fallback.
  if (!hip_get_env("HIPDNN_EP_BUFFERIZE_COPY_BEFORE_WRITE").empty())
    bufferizeOpts.copyBeforeWrite = true;
  pm.addPass(bufferization::createOneShotBufferizePass(bufferizeOpts));

  // 3. Promote outlined `*_loop_body_*` helpers to the out-param ABI
  //    LoopLowering expects. @main_graph keeps its returned memrefs here and
  //    defers output handling to slot 4.5 (hip-use-output-allocator). This pass
  //    is scoped to the private loop bodies (modifyPublicFunctions = false) and
  //    must run before the pool/lowering passes that consume the out-param ABI.
  pm.addPass(mlir::hip::createLoopBodyToOutParamsPass());

  // 4. Ownership-based buffer deallocation is intentionally NOT run. One-Shot
  //    Bufferize emits a `memref.alloc` per transient, but this pipeline never
  //    frees them individually: `hip-pool-allocs` (slot 6) rewrites each into a
  //    `memref.view` over one of the session-owned pools (`hip.get_pool`),
  //    reusing slots across disjoint lifetimes and freeing the pools once at
  //    session cleanup; graph outputs become runtime-owned `hip.alloc_output`
  //    (slot 4.5). So no individually allocated buffer survives -- there is
  //    nothing to deallocate. Running the pass is also a compile-time hazard:
  //    buffer-deallocation-simplification's O(n^2) pairwise `isSameAllocation`
  //    scan over the one giant `bufferization.dealloc` it emits per block hangs
  //    large single-block functions. (Dropping the bundle also omits
  //    expand-realloc, fine here: the pipeline emits no `memref.realloc`.)

  // 4.5. hip-use-output-allocator (FuncOp) rewrites each returned
  //      `memref.alloc` into `hip.alloc_output` (EP-owned, allocated in-graph
  //      at runtime via the output-allocator callback). Leaves the function
  //      signature + `return` intact. Must run BEFORE pool-allocs (slot 6) so
  //      the EP-owned output never enters the GPU pool, which only absorbs
  //      `memref.alloc` (`hip.alloc_output` carries a Write but no Allocate
  //      effect).
  pm.addNestedPass<func::FuncOp>(mlir::hip::createUseOutputAllocatorPass());

  // 4.6. Rewrite frozen Concat-accumulator offsets in outlined hip.loop bodies
  //      to iter-driven offsets (the loop trampoline aliases v_in/v_out onto
  //      one descriptor, freezing `memref.dim %v_in` so a growing accumulator
  //      keeps only its last chunk). Placement is load-bearing: AFTER
  //      out-param promotion (slot 3, which is what creates the in-place-writer
  //      alias) and BEFORE the pool/hoist passes (so the synthesized readback +
  //      index_cast flow through them). No-op on non-loop-body funcs. See
  //      FixLoopAccumulatorOffset.cpp.
  pm.addNestedPass<func::FuncOp>(
      mlir::hip::createFixLoopAccumulatorOffsetPass());

  // 5. Normalize size arithmetic before buffer reuse compares dynamic extents.
  // Lower affine products so canonicalization can fold identities such as
  // (s * 16) / 16 -> s. Pool planning cannot recover reuse decisions made with
  // distinct size SSA values by OptimizeMemRefs.
  pm.addPass(createLowerAffinePass());
  pm.addPass(createCSEPass());
  pm.addPass(createCanonicalizerPass());

  // 5a. Convert any memref-level `linalg.*` (today only the rank-0
  //     `linalg.fill` that `ConstantOfShapeAsScalar` emits for a
  //     `ConstantOfShape -> Where` fill-value buffer) to `scf` loops +
  //     `memref.store`.  ConvertHipToLLVM has no linalg patterns, so a
  //     surviving `linalg.fill` would leave an unrealized cast and abort
  //     translation.
  //
  //     Placement is load-bearing: it MUST run BEFORE MaterializeHostScalars
  //     (5b).  The rank-0 fill bufferizes to `memref.alloc + linalg.fill`;
  //     only AFTER this pass does it become `memref.alloc + memref.store`,
  //     which is the shape MaterializeHostScalars recognises as a tiny
  //     host-fed scalar and redirects to host-mapped scratch.  If this ran
  //     after MaterializeHostScalars, the alloc would still carry a
  //     `linalg.fill` user (not a `memref.store`), the candidate scan would
  //     skip it, and the rank-0 buffer would land in the GPU pool with a
  //     host store on it -- a device fault on targets whose pool is real
  //     device memory.  No-op on graphs that emit no linalg ops.
  pm.addNestedPass<func::FuncOp>(createConvertLinalgToLoopsPass());

  // 5b. Assign host-accessible storage before buffer reuse. Otherwise, reuse
  // can merge a tiny host-written shape buffer into a larger allocation that
  // exceeds the host-scalar pass's size limit. Pooling would then place the
  // host store in device memory. Later layout promotion creates copy-only
  // temporaries; it does not introduce host loads or stores. Module-level:
  // every function shares the one scratch buffer, so slots are laid out
  // across the module.
  pm.addPass(mlir::hip::createMaterializeHostScalarsPass());

  // 5c. Drop the memref.copy that bufferized concat inserts for a packed
  //     slot. The producer and every other reader of that buffer are
  //     retargeted at an identity hip.packed_view of the slot, so a skip
  //     connection reads the concat buffer. Chained concats become a prefix
  //     view of the outer buffer, and a dense block shares one buffer. Runs
  //     after host-scalar placement, which cannot see a host store through a
  //     packed view, and before hip-optimize-memrefs so the private alloc is
  //     erased instead of being pooled.
  pm.addNestedPass<func::FuncOp>(mlir::hip::createForwardConcatSlotsPass());

  // 6. Reuse compatible buffers after host-scalar placement.
  pm.addNestedPass<func::FuncOp>(mlir::hip::createOptimizeMemRefsPass());

  // The remaining pre-pooling passes have two distinct roles:
  //   - Correctness/ABI preparation before pooling (6a).
  //   - Shape preconditions used only to improve pool quality (grouped in 6c).

  // 6a. Correctness/ABI: materialize identity-layout temporaries for
  //     non-identity-layout DPS-input memrefs. The interface-based selection
  //     covers plugin ops whose bare-pointer runtime ABI carries no descriptor
  //     offset or strides. Runs after linalg cleanup and OptimizeMemRefs, and
  //     before pooling so the temporaries become pool views rather than
  //     per-inference allocations.
  pm.addNestedPass<func::FuncOp>(
      mlir::hip::createPromoteStridedHipOperandsPass());

  // 6b. Correctness: the Winograd kernel reads a few bytes around its input,
  //     which is only safe inside a runtime pool (allocated with slack at
  //     both ends). Copy any other input into a fresh alloc, which
  //     hip-pool-allocs then pools. After promote-strided, whose copies are
  //     already pooled allocs.
  pm.addNestedPass<func::FuncOp>(mlir::hip::createWinogradGuardInputsPass());

  // 6c. Pool quality: normalize dynamic allocation sizes after all view and
  //     allocation rewrites, immediately before hip-pool-allocs.
  addPoolAllocsShapePreconditionPasses(pm);

  pm.addNestedPass<func::FuncOp>(mlir::hip::createPoolAllocsPass());

  // hip-pool-allocs records each function's pool summary on that function (a
  // function pass may not write the module that sibling threads share). Copy
  // @main_graph's summary onto the module, where hip-generate-interface reads
  // it.
  pm.addPass(mlir::hip::createCollectPoolMetadataPass());

  // Plugin slot: AfterPoolAllocs. Useful for vendor passes that
  // analyze or transform memref allocations after pooling
  // (e.g., custom allocator tagging).
  addPluginPassesForSlot(pm, ::hip::compiler::PipelineSlot::AfterPoolAllocs);

  // 7. Lower remaining bufferization ops to memref
  pm.addPass(createConvertBufferizationToMemRefPass());

  pm.addPass(createCSEPass());
  pm.addPass(createCanonicalizerPass());

  // 8. Replace memref.alloc with hip.alloc/hip.free
  pm.addNestedPass<func::FuncOp>(mlir::hip::createLowerAllocsPass());

  // 9. Resolve extern constants → memref.view into constants blob argument
  pm.addPass(mlir::hip::createResolveExternConstantsPass());

  // 10. Final cleanup: LowerAllocs and ResolveExternConstants both introduce
  //     new constants and ops that benefit from deduplication and hoisting.
  pm.addPass(createCSEPass());
  pm.addPass(createCanonicalizerPass());
}

std::vector<std::string> mlir::hip::getPackedMatmulEncodings() {
  return compiler_backends::packedMatmulEncodings();
}

std::string mlir::hip::getCompilerBackendIdentity() {
  return compiler_backends::identity();
}

#ifdef HIPDNN_EP_BUILD_GGML
void mlir::hip::buildGgmlToHipPipeline(OpPassManager &pm,
                                       const OnnxToHipPipelineOptions &options,
                                       morphizen::FileSystem *fs) {
  pm.addPass(createHipAddContextArgPass());
  ConvertGgmlToHipPassOptions ggmlOptions;
  llvm::append_range(ggmlOptions.packedEncodings, getPackedMatmulEncodings());
  pm.addPass(createConvertGgmlToHipPass(ggmlOptions));
  buildOnnxToHipPipelineTail(pm, options, fs);
}
#endif

void mlir::hip::buildOnnxToHipPipelineHead(OpPassManager &pm) {
  // Pre-lowering ONNX-dialect simplifications (currently: CastLike -> Cast
  // + drop dead type-donor function arguments). Pure ONNX dialect; runs
  // BEFORE hip-add-context-arg so it operates in the original ONNX
  // function index space and has no HIP-dialect dependency.
  pm.addPass(createSimplifyOnnxPass());

  // Plugin slot: AfterSimplifyOnnx. Vendor passes here see canonical
  // ONNX dialect IR with no HIP context arg yet.
  addPluginPassesForSlot(pm, ::hip::compiler::PipelineSlot::AfterSimplifyOnnx);

  pm.addPass(createHipAddContextArgPass());

  // Outline onnx.Loop bodies into separate func.func ops before the main
  // onnx-to-hip conversion runs. That way each outlined body's onnx.* ops
  // get the same treatment as ops in main_graph (constant lowering, op
  // mapping, etc.) -- the conversion pass already iterates all func.func
  // ops in the module.
  //
  // General ONNX-side shape refinement is intentionally NOT done here. The
  // importer is responsible for emitting `tensor<*xT>` (unranked) for values
  // whose shape it does not know, and `tensor<>` (rank-0) only for genuine
  // scalars. The narrow pre-conversion pass below establishes rank where
  // outlined-loop conversion requires it; post-conversion
  // `--hip-infer-shapes` only narrows `?` dims on ranked HIP results. See
  // `docs/design/unranked-tensor-handling.md` for the full contract.
  //
  // TODO(unranked-import-contract): the unranked-import contract on
  // the importer side ships in MorphiZen PR #228
  // (https://github.com/ROCm/MorphiZen/pull/228). Until that PR is
  // merged AND the `morphizen` subtree here is updated past the
  // merge, the importer still emits `tensor<>` (rank-0) for
  // values it has no shape for, which `--convert-onnx-to-hip` will
  // misinterpret as a genuine scalar on Loop-heavy models (any
  // `onnx.Concat` / `onnx.Add` etc. inside an outlined body whose
  // operand was unranked at import will fail rank-aware conversion).
  // When this submodule is bumped: re-run the LIT suite here and
  // every Python perf test under `test/python/` on a Loop-heavy
  // model end-to-end, then delete this TODO.
  pm.addPass(createOnnxLoopOutlinePass());
  pm.addPass(createOnnxScanOutlinePass());
  pm.addPass(createOnnxIfOutlinePass());

  // Rank-establish unranked tensors inside outlined loop bodies (e.g. a
  // loop-carried `onnx.Concat` output the importer left as `tensor<*xT>`)
  // BEFORE conversion: `convert-onnx-to-hip` converters require ranked
  // results and otherwise leave the op unconverted, breaking the body
  // func signature and later bufferization.
  pm.addPass(createInferLoopBodyShapesPass());

  // Plugin slot: AfterOnnxLoopOutline. Operate on outlined ONNX control-flow
  // bodies before the main lowering runs.
  addPluginPassesForSlot(pm,
                         ::hip::compiler::PipelineSlot::AfterOnnxLoopOutline);

  pm.addPass(createConvertOnnxToHipPass());
  // Turn a nearest upsample written as reshapes, broadcasts and transposes
  // into one hip.resize, before either flow fuses around its parts.
  pm.addNestedPass<func::FuncOp>(createRecognizeNearestUpsamplePass());

  // Fold constant-parameter BatchNorm into the producing convolutions while
  // the conv -> add -> batch_norm chain is still as converted: this head is
  // shared with the rocMLIR flow, so it runs before any conv rewrite or kernel
  // outlining there.
  pm.addNestedPass<func::FuncOp>(createFoldBatchNormPass());
  // Run a pointwise op on the input of a nearest upsample instead of on its
  // larger result, before either flow fuses around the upsample. Broadcasts
  // stay in front of their readers here: a rocMLIR kernel reads one as a
  // view. The default flow takes them behind this head.
  HoistPointwiseOverUpsamplePassOptions hoistOptions;
  hoistOptions.hoistOverBroadcasts = false;
  pm.addNestedPass<func::FuncOp>(
      createHoistPointwiseOverUpsamplePass(hoistOptions));
  // A slice of a convolution result restricts the convolution itself, after
  // the batch norms are in the filters. A spatial step stays a slice here:
  // the default flow's library convolutions are not faster at every larger
  // stride. The rocMLIR flow folds it after this head.
  FoldSliceIntoConvPassOptions sliceOptions;
  sliceOptions.foldSteps = false;
  pm.addNestedPass<func::FuncOp>(createFoldSliceIntoConvPass(sliceOptions));
  // After the batch norms are in the filters, a 1x1 convolution next to
  // another convolution with nothing left between them merges into it.
  pm.addNestedPass<func::FuncOp>(createFoldPointwiseConvPairPass());
  // Fold primitive LayerNorm chains here too: in the tail, the rocMLIR flow
  // has already outlined their elementwise ops into kernels.
  pm.addNestedPass<func::FuncOp>(createFoldLayerNormPass());
  // What is left of a product read only by a sum or a mean becomes one
  // kernel. Behind the layer norm fold, which takes its squares first.
  pm.addNestedPass<func::FuncOp>(createFuseReduceOfProductPass());
  // Read a slice of an assembled tensor (a Slice or Split of a Concat operand)
  // from the part it reads, before either flow fuses around the concatenation.
  pm.addNestedPass<func::FuncOp>(createFoldExtractSlicesPass());

  // Fold a residual add of a dynamic type into the norm that feeds it, once
  // its extents are proven equal. Here for the same reason: the rocMLIR flow
  // outlines the add into an elementwise kernel. Not a Relu, which the tail
  // folds after that flow has outlined the ones it takes.
  FoldNormEpiloguePassOptions foldEpilogueOptions;
  foldEpilogueOptions.relu = false;
  pm.addNestedPass<func::FuncOp>(
      createFoldNormEpiloguePass(foldEpilogueOptions));

  // Concat lowering builds a channel stack with insert_slice. A transpose that
  // reads such a stack composes with a view of its source. Runs in the same
  // head, before any rocMLIR fusion sees the transpose.
  pm.addNestedPass<func::FuncOp>(createFoldSliceStackTransposePass());

  // Plugin slot: AfterConvertOnnxToHip. The most common slot for
  // vendor lowerings of `onnx.Custom` ops or vendor-specific hip.*
  // canonicalisations. This is the supported plugin boundary for emitting
  // hip.constant carriers.
  addPluginPassesForSlot(pm,
                         ::hip::compiler::PipelineSlot::AfterConvertOnnxToHip);

  // Replace slices, reshapes, transposes and concatenations of one tensor
  // that only permute its elements by one transpose, before either flow plans
  // kernels around them.
  pm.addNestedPass<func::FuncOp>(createRecognizePermutationPass());
  // Fold a space-to-depth into the convolution that reads it, in the shared
  // head so that the rocMLIR flow sees the convolution of the original tensor.
  pm.addNestedPass<func::FuncOp>(createFoldSpaceToDepthIntoConvPass());
}

void mlir::hip::buildOnnxToHipPipeline(OpPassManager &pm,
                                       const OnnxToHipPipelineOptions &options,
                                       morphizen::FileSystem *fs) {
  buildOnnxToHipPipelineHead(pm);
  // Without rocMLIR kernels a broadcast is a copy, so a pointwise op runs in
  // front of it.
  pm.addNestedPass<func::FuncOp>(createHoistPointwiseOverUpsamplePass());
  buildOnnxToHipPipelineTail(pm, options, fs);
}

void mlir::hip::buildHipToLLVMPipeline(
    OpPassManager &pm, const HipToLLVMPipelineOptions &options) {
  // Rewrite multi-dyn-per-group memref.expand_shape ops into
  // memref.reinterpret_cast BEFORE expand-strided-metadata.  Upstream
  // expand-strided-metadata asserts at most one dynamic size per
  // reassociation group, but our IR legitimately produces 2-dyn groups
  // (e.g. ONNX `Range -> Reshape([bs, ss])` for 2-D position_ids).  This
  // local pass also folds constant output_shape operands of dynamic dims
  // into the result type, which upstream would otherwise turn into a
  // stride/type mismatch.  Everything else passes through untouched.  See
  // RelaxMultiDynExpandShape.cpp header for the IR snippets and the
  // retirement path.
  pm.addNestedPass<func::FuncOp>(
      mlir::hip::createRelaxMultiDynExpandShapePass());

  // Plugin slot: BeforeConvertHipToLLVM. Last chance to operate on
  // hip.* / memref IR before the lowering to LLVM dialect erases it.
  addPluginPassesForSlot(pm,
                         ::hip::compiler::PipelineSlot::BeforeConvertHipToLLVM);

  // Decompose memref.collapse_shape / memref.expand_shape into
  // memref.reinterpret_cast + arithmetic.
  // populateFinalizeMemRefToLLVMConversionPatterns (used by ConvertHipToLLVM)
  // does not include patterns for these ops; expand-strided-metadata rewrites
  // them into ops that it can lower.
  pm.addPass(memref::createExpandStridedMetadataPass());

  // ExpandStridedMetadata can emit affine.apply for collapse-shape stride
  // products (e.g. flattening an MoE expert-major 3D memref to 2D). The
  // ConvertHipToLLVM lowering does not include affine→arith patterns, so any
  // surviving affine.apply leaves builtin.unrealized_conversion_cast in the
  // final LLVM IR and "Failed to translate MLIR to LLVM IR" aborts compile.
  pm.addPass(createLowerAffinePass());

  // Op-state slots (docs/design/op-state-slots-design.md). Assign one slot per
  // stateful op instance, then emit @hipdnn_ep_op_states_init_fn while the HIP
  // ops (and their OpStateOpInterface impls) still exist. Both run BEFORE the
  // lowering below: assign so the slot is available to the wrap_* lowering and
  // to generate-op-state-init; generate-op-state-init because generate-
  // interface (after lowering) only calls the function this builds. Both are
  // no-ops on modules with no stateful ops.
  // Compile backend operations (Loom: each hip.matmul_packed) ahead of time;
  // they then lower to runtime calls. Runs before op-state slots are assigned.
  compiler_backends::addCompilePasses(pm);
  pm.addPass(createAssignOpStateSlotsPass());
  pm.addPass(createGenerateOpStateInitPass());

  // Lower `scf.for` / `scf.if` introduced by convert-linalg-to-loops (5a) to
  // unstructured control flow, then reconcile any leftover unrealized casts.
  // ConvertHipToLLVM has no SCF patterns, so a surviving scf.for would fail
  // translation. No-op on graphs whose linalg ops all folded to rank-0
  // stores (no loop emitted); kept for any future linalg lowering that does
  // emit real loops.
  pm.addPass(createSCFToControlFlowPass());
  pm.addPass(createReconcileUnrealizedCastsPass());

  pm.addPass(createConvertHipToLLVMWithBackendsPass());

  mlir::hip::CompilationOptionsT compOpts;
  compOpts.constants_file = options.constantsFile;
  // convert-hip-to-llvm (above) rewrites @main_graph to the 2-arg
  // (ctx, inputs) form; generate-interface emits the matching 2-arg
  // inference_compute. Outputs are allocated inside the graph via
  // hip.alloc_output. This is the only ABI.
  pm.addPass(createGenerateInterfacePass(compOpts));

  // Plugin slot: AfterGenerateInterface. The C interface (inference_init,
  // inference_compute, ...) is in place; vendor passes can stamp metadata
  // attributes or add LLVM-dialect ops alongside it.
  addPluginPassesForSlot(pm,
                         ::hip::compiler::PipelineSlot::AfterGenerateInterface);
}

void mlir::hip::buildHipdnnPipeline(OpPassManager &pm,
                                    const HipdnnPipelineOptions &options) {
  OnnxToHipPipelineOptions onnxOpts;
  onnxOpts.externalizeOutputDir = options.constantsDir;
  onnxOpts.externalizeMinNumElements = options.externalizeMinNumElements;
  buildOnnxToHipPipeline(pm, onnxOpts);

  HipToLLVMPipelineOptions llvmOpts;
  llvmOpts.constantsFile = options.constantsFile;
  buildHipToLLVMPipeline(pm, llvmOpts);
}

void mlir::hip::buildRocMlirPipeline(
    OpPassManager &pm, const mlir::hip::RocMlirPipelineOptions &options) {
  // rocMLIR has no transposed-convolution anchor, so split conv_transpose into
  // plain convolutions before anything tries to outline a kernel around it.
  // The pipeline is registered on builtin.module and these passes are anchored
  // on func.func. Nest them here, as addRocMlirFusionPasses nests its passes:
  // hip-mlir-opt's implicit nesting would paper over addPass, but the default
  // PassManager rejects that anchor mismatch.
  pm.addNestedPass<func::FuncOp>(mlir::hip::createDecomposeConvTransposePass());
  addRocMlirFusionPasses(pm, FuseRocMlirAnchorPassOptions());
  pm.addNestedPass<func::FuncOp>(mlir::hip::createConvertHipToTosaPass());
  pm.addPass(mlir::createCanonicalizerPass());
}

void mlir::hip::addRocMlirFusionPasses(
    OpPassManager &pm, const FuseRocMlirAnchorPassOptions &fuseOptions,
    llvm::StringRef reportPath, bool winograd,
    const FuseRocMlirAttentionPassOptions &attentionOptions,
    const RocMlirChannelsLastPassOptions &channelsLast,
    const RocMlirFusionExtraOptions &extra) {
  addRocMlirFusionAnchorPasses(pm, fuseOptions, reportPath, winograd,
                               attentionOptions, extra);
  // Before duplicates merge, while every kernel still has one caller.
  if (channelsLast.minSpatial > 0)
    pm.addPass(createRocMlirChannelsLastPass(channelsLast));
  addRocMlirFusionFinishPasses(pm);
  addRocMlirFusionReportPass(pm, reportPath);
}

void mlir::hip::addRocMlirFusionAnchorPasses(
    OpPassManager &pm, const FuseRocMlirAnchorPassOptions &fuseOptions,
    llvm::StringRef reportPath, bool winograd,
    const FuseRocMlirAttentionPassOptions &attentionOptions,
    const RocMlirFusionExtraOptions &extra) {
  // First, on the ops as the importer left them: an attention that arrives
  // as separate ops becomes one region before any pass regroups its ops. The
  // pass chooses the attention anchors, which every pass below reads from
  // the IR.
  if (fuseOptions.attention) {
    FuseRocMlirAttentionPassOptions options = attentionOptions;
    options.report = reportPath.str();
    pm.addNestedPass<func::FuncOp>(createFuseRocMlirAttentionPass(options));
  }
  // The conv rewrites around an add and a channel concat (ConvFusion.h), in
  // a fixed order, each once. The add merge first: it takes convs of the
  // model, not the slices of a merged sibling group.
  if (extra.convFusion) {
    MergeConvAddPassOptions addOptions;
    addOptions.verbose = extra.verbose;
    pm.addNestedPass<func::FuncOp>(createMergeConvAddPass(addOptions));
  }
  // Before the quantize preparation, which splits hip.matmul_nbits into the
  // chain the anchor fusion outlines: the merged op is split the same way.
  // Before Winograd too, so a merged sibling conv group stays one rocMLIR conv.
  MergeSiblingMatmulsPassOptions siblingOptions;
  if (extra.convFusion) {
    siblingOptions.sharedReaders = true;
    siblingOptions.verbose = extra.verbose;
  }
  // The split pass below then leaves a merged conv alone and removes the
  // mark.
  siblingOptions.markDerived = extra.concatSplit || extra.convFusion;
  pm.addNestedPass<func::FuncOp>(createMergeSiblingMatmulsPass(siblingOptions));
  // After the sibling merge, so the two convs of a split are not merged with
  // other readers of their inputs into a sliced group; before Winograd, whose
  // gate then sees each half. It leaves the convs of the add merge alone
  // (the derived mark) and, as the last pass of the set, removes the marks.
  if (extra.concatSplit || extra.convFusion) {
    SplitConvOverConcatPassOptions splitOptions;
    splitOptions.split = extra.concatSplit;
    splitOptions.stripDerived = true;
    splitOptions.winograd = winograd;
    splitOptions.layoutParams = extra.layoutParams;
    splitOptions.channelsLastGate = extra.winogradChannelsLastGate;
    splitOptions.viewRead = extra.winogradViewRead;
    splitOptions.viewMinSpatial = extra.winogradViewMinSpatial;
    splitOptions.verbose = extra.verbose;
    pm.addNestedPass<func::FuncOp>(createSplitConvOverConcatPass(splitOptions));
  }
  if (winograd) {
    WinogradConvPassOptions winogradOptions;
    winogradOptions.viewRead = extra.winogradViewRead;
    winogradOptions.viewMinSpatial = extra.winogradViewMinSpatial;
    winogradOptions.layoutParams = extra.layoutParams;
    winogradOptions.channelsLastGate = extra.winogradChannelsLastGate;
    pm.addNestedPass<func::FuncOp>(createWinogradConvPass(winogradOptions));
  }
  pm.addNestedPass<func::FuncOp>(createRocMlirMaxPoolAsViewsPass());
  pm.addNestedPass<func::FuncOp>(createHoistPointwiseOverViewsPass());
  pm.addNestedPass<func::FuncOp>(createRocMlirPrepareQuantPass());
  pm.addNestedPass<func::FuncOp>(createFuseRocMlirElementwisePass());
  pm.addNestedPass<func::FuncOp>(createRocMlirPreFusionPass());
  pm.addNestedPass<func::FuncOp>(createFuseRocMlirAnchorPass(fuseOptions));
}

void mlir::hip::addRocMlirFusionFinishPasses(OpPassManager &pm) {
  pm.addPass(func::createDuplicateFunctionEliminationPass());
}

void mlir::hip::addRocMlirFusionReportPass(OpPassManager &pm,
                                           llvm::StringRef reportPath) {
  if (reportPath.empty())
    return;
  FuseROCMlirReportPassOptions reportOptions;
  reportOptions.output = reportPath.str();
  pm.addPass(createFuseROCMlirReportPass(reportOptions));
}

mlir::hip::RocMlirChannelsLastSetting
mlir::hip::parseRocMlirChannelsLastSetting(llvm::StringRef value) {
  value = value.trim();
  RocMlirChannelsLastSetting setting;
  auto minSpatialOf = [](llvm::StringRef text) {
    int64_t minSpatial = 0;
    if (text.trim().getAsInteger(10, minSpatial) || minSpatial <= 0)
      return int64_t(0);
    return minSpatial;
  };
  if (value.empty() || value == "0" || value.equals_insensitive("off") ||
      value.equals_insensitive("false") || value.equals_insensitive("no"))
    return setting;
  if (value == "auto" || value == "auto-model") {
    setting.minSpatial = kRocMlirChannelsLastGatedMinSpatial;
    setting.gated = true;
    setting.perEdge = value != "auto-model";
    return setting;
  }
  const bool perModel = value.consume_front("auto-model:");
  if (perModel || value.consume_front("auto:")) {
    setting.minSpatial = minSpatialOf(value);
    setting.gated = setting.minSpatial > 0;
    setting.perEdge = setting.gated && !perModel;
    return setting;
  }
  if (value == "1" || value.equals_insensitive("on") || value == "force") {
    setting.minSpatial = kRocMlirChannelsLastGatedMinSpatial;
    return setting;
  }
  value.consume_front("force:");
  setting.minSpatial = minSpatialOf(value);
  return setting;
}

void mlir::hip::buildRocMlirFusionPipeline(
    OpPassManager &pm, const RocMlirFusionPipelineOptions &options) {
  FuseRocMlirAnchorPassOptions fuseOptions;
  fuseOptions.arch = options.arch;
  fuseOptions.gemmGemmAccelTypes.assign(options.gemmGemmAccelTypes.begin(),
                                        options.gemmGemmAccelTypes.end());
  fuseOptions.standaloneElementwise = options.standaloneElementwise;
  fuseOptions.int4Weights = options.int4Weights;
  fuseOptions.attention = options.attention;
  FuseRocMlirAttentionPassOptions attentionOptions;
  attentionOptions.force = options.forceAttention;
  attentionOptions.numCU = options.numCU;
  attentionOptions.cacheBytes = options.cacheBytes;
  RocMlirChannelsLastPassOptions channelsLast;
  channelsLast.minSpatial = options.channelsLastMinSpatial;
  channelsLast.kyxc = options.channelsLastKyxc;
  channelsLast.winogradStore = options.channelsLastWinogradStore;
  channelsLast.padCarrier = options.channelsLastPadCarrier;
  channelsLast.layoutParams = options.channelsLastLayoutParams;
  channelsLast.winogradLoad = options.channelsLastWinogradLoad;
  channelsLast.winogradViewLoad = options.channelsLastWinogradViewLoad;
  channelsLast.resizeCarrier = options.channelsLastResizeCarrier;
  channelsLast.poolCarrier = options.channelsLastPoolCarrier;
  channelsLast.commuteViews = options.channelsLastCommuteViews;
  channelsLast.accelTypes.assign(options.channelsLastAccelTypes.begin(),
                                 options.channelsLastAccelTypes.end());
  addRocMlirFusionPasses(pm, fuseOptions, options.report, /*winograd=*/false,
                         attentionOptions, channelsLast);
}

std::unique_ptr<Pass> mlir::hip::createConvertHipToLLVMWithBackendsPass() {
  return createConvertHipToLLVMPass(compiler_backends::loweringPatterns());
}

void mlir::hip::registerHipPipelines() {
#ifdef HIPDNN_EP_BUILD_GGML
  PassPipelineRegistration<OnnxToHipPipelineOptions>(
      "ggml-to-hip-pipeline",
      "Lower a ggml-dialect module to bufferized, pooled HIP memref IR",
      [](OpPassManager &pm, const OnnxToHipPipelineOptions &opts) {
        buildGgmlToHipPipeline(pm, opts);
      });
#endif

  PassPipelineRegistration<OnnxToHipPipelineOptions>(
      "onnx-to-hip-pipeline",
      "Lower ONNX IR to bufferized HIP memref IR with optional constant "
      "externalization",
      [](OpPassManager &pm, const OnnxToHipPipelineOptions &opts) {
        buildOnnxToHipPipeline(pm, opts);
      });

  PassPipelineRegistration<HipToLLVMPipelineOptions>(
      "hip-to-llvm-pipeline",
      "Lower HIP memref IR to LLVM dialect and generate C interface",
      buildHipToLLVMPipeline);

  PassPipelineRegistration<HipdnnPipelineOptions>(
      "hipdnn-pipeline", "Complete HIPDNN ONNX→HIP→LLVM→Interface pipeline",
      buildHipdnnPipeline);

  PassPipelineRegistration<RocMlirPipelineOptions>(
      "rocmlir-pipeline", "RocMLIR pipeline", buildRocMlirPipeline);

  PassPipelineRegistration<RocMlirFusionPipelineOptions>(
      "hip-rocmlir-fusion",
      "Fuse main_graph into rocMLIR kernels and merge duplicate kernels",
      buildRocMlirFusionPipeline);

  compiler_backends::registerPasses();
}
