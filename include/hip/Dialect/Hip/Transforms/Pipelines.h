/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_DIALECT_TRANSFORMS_PIPELINES_H
#define HIP_DIALECT_TRANSFORMS_PIPELINES_H

#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassOptions.h"

#include <string>
#include <vector>

namespace morphizen {
class FileSystem;
} // namespace morphizen

namespace mlir {
namespace hip {

/// Default minimum number of tensor elements for constant externalization.
/// Set to 1 means all tensor constants are written to constants.bin
/// rather than inlined in the DLL, because inlining element tensors that
/// flow into a kernel as device operands turns a device buffer into a host
/// `arith.constant` — the GPU then dereferences a host pointer and faults
/// (historically surfaced as launch error 719; also reproduces as a GPU
/// "Memory access fault").
///
/// NOTE: a pure SIZE threshold cannot safely inline shape metadata. Raising
/// this to 16 (to keep tiny `Reshape`/`Range` shape scalars inline for
/// post-conversion shape inference) was tried and reintroduced the fault: a
/// sub-threshold attention scale scalar (a `mul` by a `[1,1,1,1]` operand) is
/// also a small constant, got inlined as host data, and the consuming kernel
/// page-faulted dereferencing the host pointer. Distinguishing a shape scalar
/// (safe to inline) from a data scalar (must stay externalized) requires a
/// USE-based decision, not a size one. Keep this at 1; any dynamic shape dim
/// that an externalized scalar would have carried is recovered post-conversion
/// by the dialect-level `--hip-infer-shapes` pass + canonicalize/cse, and the
/// residual runtime reads go through a synchronized D2H readback
/// (`hip.readback_dim`, using hipMemcpyDefault so it works whether the source
/// scalar lives in device or host-accessible memory).
constexpr int64_t kDefaultExternalizeMinNumElements = 1;

/// Pipeline options forwarded to ExternalizeConstantsPass. ConvertOnnxToHipPass
/// only emits hip.constant carriers. These mirror the externalizer options
/// so the pipeline flag surface is:
///   --onnx-to-hip-pipeline='externalize-min-num-elements=256
///                                externalize-output-dir=/tmp'
struct OnnxToHipPipelineOptions
    : public PassPipelineOptions<OnnxToHipPipelineOptions> {
  Option<std::string> externalizeOutputDir{
      *this, "externalize-output-dir",
      llvm::cl::desc("Directory for constants-file .constants.bin/.json files "
                     "(empty = cwd)"),
      llvm::cl::init("")};
  Option<int64_t> externalizeMinNumElements{
      *this, "externalize-min-num-elements",
      llvm::cl::desc(
          "Minimum number of tensor elements to externalize (0 = disabled)"),
      llvm::cl::init(0)};
  Option<bool> skipConstantData{
      *this, "skip-constant-data",
      llvm::cl::desc("Skip writing constant data to constants.bin (metadata "
                     "only). Used for ORT EP live-compile path."),
      llvm::cl::init(false)};
  Option<bool> qmoeExpertOffload{
      *this, "qmoe-expert-offload",
      llvm::cl::desc("With skip-constant-data, serve eligible hip.qmoe expert "
                     "tables from disk through the runtime expert cache"),
      llvm::cl::init(true)};
  Option<bool> demoteF64{
      *this, "demote-f64",
      llvm::cl::desc(
          "Demote f64 tensors to f32 inside functions with no f64 boundary "
          "(default: true)"),
      llvm::cl::init(true)};
};

/// Pipeline options for the HIP-to-LLVM lowering pipeline.
/// Controls the GenerateInterface pass at the end of the pipeline.
struct HipToLLVMPipelineOptions
    : public PassPipelineOptions<HipToLLVMPipelineOptions> {
  Option<std::string> constantsFile{
      *this, "constants-file",
      llvm::cl::desc(
          "Constants filename embedded in metadata (default: constants.bin)"),
      llvm::cl::init("constants.bin")};
};

/// Build the common tail of the ONNX-to-HIP pipeline: everything after the
/// OnnxToHip conversion (shape inference, HIP-to-HIP pattern rewriting,
/// constant externalization, bufferization, output-allocator rewrite, pooling,
/// extern-constant resolution) up to -- but not including -- the HIP-to-LLVM
/// lowering. Exposed
/// so tools that build a custom head (e.g. hip-rocmlir-compiler, which inserts
/// the rocMLIR fusion + a rocMLIR compile/embed step) can run the standard tail
/// without duplicating its load-bearing pass ordering.
void buildOnnxToHipPipelineTail(OpPassManager &pm,
                                const OnnxToHipPipelineOptions &options,
                                morphizen::FileSystem *fs = nullptr);

/// Block encodings (GGUF names) the compiler lowers through
/// `hip.matmul_packed`: those an enabled compiler backend compiles ahead of
/// time. Empty when no such backend is built.
std::vector<std::string> getPackedMatmulEncodings();

/// Identity of the compiled-in compiler backends (for example the Loom
/// package hash). Part of the compiler identity used by compiled-graph
/// caches; empty when no backend is built.
std::string getCompilerBackendIdentity();

#ifdef HIPDNN_EP_BUILD_GGML
/// ggml graphs (HIPDNN_EP_BUILD_GGML): a module of the ggml dialect, as a
/// ggml backend's split is captured (docs/design/ggml-backend.md), converted
/// to tensor-form HIP IR and taken to bufferized HIP IR by the tail ONNX runs.
void buildGgmlToHipPipeline(OpPassManager &pm,
                            const OnnxToHipPipelineOptions &options,
                            morphizen::FileSystem *fs = nullptr);
#endif

/// Build the head of the ONNX-to-HIP pipeline: everything up to and including
/// the OnnxToHip conversion. Split out from the tail so a caller can insert
/// work between the two -- the rocMLIR path outlines kernels and compiles them
/// there, which has to happen on tensor-level HIP IR before the tail
/// bufferizes.
void buildOnnxToHipPipelineHead(OpPassManager &pm, bool demoteF64 = true);

/// Build the ONNX-to-HIP compilation pipeline.
///
/// Converts ONNX-level tensor IR into fully bufferized HIP memref IR with
/// pooled allocations and resolved extern constants.
///
/// \p fs -- when non-null, externalized constants are written through this
///   FileSystem (EPContext archive). When null, a DiskFileSystem is used.
void buildOnnxToHipPipeline(OpPassManager &pm,
                            const OnnxToHipPipelineOptions &options,
                            morphizen::FileSystem *fs = nullptr);

/// Build the HIP-to-LLVM lowering pipeline. This is a separate pipeline
/// (not part of buildOnnxToHipPipeline) because the LLVM lowering is only
/// needed when producing executables via hip-compiler, not when inspecting
/// intermediate HIP memref IR via hip-mlir-opt.
///
/// The pipeline lowers HIP dialect ops to LLVM IR and appends a
/// GenerateInterface pass that creates four C-ABI wrapper functions
/// (inference_init, inference_compute, inference_cleanup,
/// inference_get_metadata_json).
void buildHipToLLVMPipeline(OpPassManager &pm,
                            const HipToLLVMPipelineOptions &options);

/// Combined pipeline options for the full ONNX→HIP→LLVM→Interface flow.
/// Used by hip-mlir-opt --hipdnn-pipeline and the compiler driver.
struct HipdnnPipelineOptions
    : public PassPipelineOptions<HipdnnPipelineOptions> {
  Option<std::string> constantsFile{
      *this, "constants-file",
      llvm::cl::desc("Filename for constants data embedded in module metadata "
                     "(default: constants.bin)"),
      llvm::cl::init("constants.bin")};
  Option<std::string> constantsDir{
      *this, "constants-dir",
      llvm::cl::desc("Directory to write constants file into (default: cwd)"),
      llvm::cl::init("")};
  Option<int64_t> externalizeMinNumElements{
      *this, "externalize-min-num-elements",
      llvm::cl::desc(
          "Minimum number of tensor elements to externalize (0 = disabled)"),
      llvm::cl::init(0)};
  Option<bool> demoteF64{
      *this, "demote-f64",
      llvm::cl::desc(
          "Demote f64 tensors to f32 inside functions with no f64 boundary "
          "(default: true)"),
      llvm::cl::init(true)};
};

/// Build the complete HIPDNN pipeline: ONNX→HIP→LLVM→Interface.
/// Chains buildOnnxToHipPipeline and buildHipToLLVMPipeline.
void buildHipdnnPipeline(OpPassManager &pm,
                         const HipdnnPipelineOptions &options);

/// Add the rocMLIR kernel fusion to a module pass manager: the merge of sibling
/// matmuls, gemms and convolutions that read one activation, the quantize
/// preparation, the grouping of the pointwise ops of main_graph into
/// hip.rocmlir_elementwise modules, the outline of each anchor with its
/// modules into a rock.kernel function, then the merge of duplicate kernels.
/// A non-empty reportPath
/// appends the --hip-rocmlir-fusion-report records to that file, and the
/// decision records of hip-fuse-rocmlir-attention before them. With
/// fuseOptions.attention, hip-fuse-rocmlir-attention runs first and chooses
/// the attention anchors under attentionOptions (the target facts and
/// `force`; its `report` is set from reportPath). Every caller
/// builds the fusion through this function so that the pass order and the
/// options stay the same across tools. With `winograd`, hip-winograd-conv runs
/// after the sibling merge and takes the convs that the shape rule gates in
/// before the anchor fusion.
/// A positive `channelsLast.minSpatial` adds hip-rocmlir-channels-last after
/// the anchor fusion, before the merge of duplicate kernels; the default (0)
/// builds the module without it.
/// Options of the fusion passes that are off by default and have no slot in
/// the pass options above.
struct RocMlirFusionExtraOptions {
  /// hip-winograd-conv's view-read: the kinds of conv inputs a Winograd
  /// kernel reads in place from the source of a view. Empty: none.
  std::string winogradViewRead;
  /// hip-winograd-conv's view-min-spatial: the channels-last layout's
  /// smallest height x width, for a d2s source.
  int64_t winogradViewMinSpatial = 0;
  /// hip-split-conv-over-concat splits (the pass's own conditions decide
  /// where).
  bool concatSplit = false;
  /// hip-winograd-conv's and hip-split-conv-over-concat's layout-params: the
  /// parameter set of the Winograd gate (ConvLayoutParams.h).
  std::string layoutParams = "none";
  /// Their channels-last-gate: the channels-last layout is on, so the gate
  /// reads the set's lists for that layout.
  bool winogradChannelsLastGate = false;
  /// The structural conv merges of ConvFusion.h: hip-merge-conv-add, and
  /// the shared-reader members of hip-merge-sibling-matmuls.
  /// hip-split-conv-over-concat then runs last whatever `concatSplit` says,
  /// to remove the derived marks.
  bool convFusion = false;
  /// The passes that can report what they did print it.
  bool verbose = false;
};

void addRocMlirFusionPasses(
    OpPassManager &pm, const FuseRocMlirAnchorPassOptions &fuseOptions,
    llvm::StringRef reportPath = "", bool winograd = false,
    const FuseRocMlirAttentionPassOptions &attentionOptions = {},
    const RocMlirChannelsLastPassOptions &channelsLast = {},
    const RocMlirFusionExtraOptions &extra = {});

/// addRocMlirFusionPasses in three parts, for a caller that decides on
/// hip-rocmlir-channels-last after seeing what it changed: the passes up to
/// and including the anchor fusion, then (after the optional channels-last
/// pass) the merge of duplicate kernels, then the report. Run in that order
/// they build the same module as addRocMlirFusionPasses.
void addRocMlirFusionAnchorPasses(
    OpPassManager &pm, const FuseRocMlirAnchorPassOptions &fuseOptions,
    llvm::StringRef reportPath = "", bool winograd = false,
    const FuseRocMlirAttentionPassOptions &attentionOptions = {},
    const RocMlirFusionExtraOptions &extra = {});
void addRocMlirFusionFinishPasses(OpPassManager &pm);
void addRocMlirFusionReportPass(OpPassManager &pm, llvm::StringRef reportPath);

/// The default min-spatial of the channels-last layout. The pass's rules, and
/// with "auto" the row gate, decide which tensors go NHWC, not a size floor.
constexpr int64_t kRocMlirChannelsLastGatedMinSpatial = 2;

/// HIPDNN_EP_ROCMLIR_CHANNELS_LAST as the provider reads it. The provider
/// takes "1" when the variable is unset and the arch's parameter set has
/// layoutDefaultOn (ConvLayoutParams.h), else "0". Empty, "0" and "off" keep
/// NCHW: the module is the one built without the pass. "1" and
/// "on" turn the layout on: every tensor the pass's rules qualify is stored
/// NHWC, and a kernel without a tuned row is searched at session creation
/// like any other ("force" is the same; "force:<n>" / "<n>", n >= 2, also set
/// the smallest height x width). "auto" adds the row gate: a tensor between
/// two convolution kernels is stored NHWC only when its producer and its
/// readers then have tuned problem-cache rows, per edge ("auto:<n>" sets the
/// smallest height x width). "auto-model" / "auto-model:<n>" gate the whole
/// model instead: NHWC only when every kernel the pass changes has a row.
struct RocMlirChannelsLastSetting {
  int64_t minSpatial = 0;
  bool gated = false;
  bool perEdge = false;
};
RocMlirChannelsLastSetting
parseRocMlirChannelsLastSetting(llvm::StringRef value);

struct RocMlirFusionPipelineOptions
    : PassPipelineOptions<RocMlirFusionPipelineOptions> {
  Option<std::string> arch{
      *this, "arch",
      llvm::cl::desc("Target GPU architecture stamped as rock.arch"),
      llvm::cl::init("")};
  ListOption<std::string> gemmGemmAccelTypes{
      *this, "gemm-gemm-accel-types",
      llvm::cl::desc("Gemm element types with matrix acceleration")};
  Option<bool> standaloneElementwise{
      *this, "standalone-elementwise",
      llvm::cl::desc("Outline unclaimed elementwise modules as rocMLIR "
                     "kernels of their own"),
      llvm::cl::init(true)};
  Option<bool> int4Weights{
      *this, "int4-weights",
      llvm::cl::desc("Take packed-int4 weight dequantizes into the kernel"),
      llvm::cl::init(false)};
  Option<bool> attention{
      *this, "attention",
      llvm::cl::desc("Outline hip.multi_head_attention as a rocMLIR kernel"),
      llvm::cl::init(true)};
  Option<bool> forceAttention{
      *this, "force-attention",
      llvm::cl::desc("Take every attention in pieces a rocMLIR kernel can "
                     "take, also where the kernel does not pay"),
      llvm::cl::init(false)};
  Option<int64_t> numCU{
      *this, "num-cu",
      llvm::cl::desc("Compute units of the target device, for the choice of "
                     "the attention kernels; 0 when not known"),
      llvm::cl::init(0)};
  Option<int64_t> cacheBytes{
      *this, "cache-bytes",
      llvm::cl::desc("Bytes of the last-level cache of the target GPU, for "
                     "the choice of the attention kernels; 0 when not known"),
      llvm::cl::init(0)};
  Option<std::string> report{
      *this, "report",
      llvm::cl::desc("Append the fusion report records to this file"),
      llvm::cl::init("")};
  Option<int64_t> channelsLastMinSpatial{
      *this, "channels-last-min-spatial",
      llvm::cl::desc("Run hip-rocmlir-channels-last (ungated) with this "
                     "min-spatial on channels-last-accel-types; 0 is off"),
      llvm::cl::init(0)};
  ListOption<std::string> channelsLastAccelTypes{
      *this, "channels-last-accel-types",
      llvm::cl::desc("Element types hip-rocmlir-channels-last stores "
                     "channels-last (the types the arch runs on matrix "
                     "cores)")};
  Option<bool> channelsLastWinogradStore{
      *this, "channels-last-winograd-store",
      llvm::cl::desc("With channels-last, shape-class Winograd convs store "
                     "channels-last"),
      llvm::cl::init(false)};
  Option<std::string> channelsLastLayoutParams{
      *this, "channels-last-layout-params",
      llvm::cl::desc("The parameter set channels-last-winograd-load=params "
                     "reads (an arch name or a key of ConvLayoutParams.cpp)"),
      llvm::cl::init("none")};
  Option<std::string> channelsLastWinogradLoad{
      *this, "channels-last-winograd-load",
      llvm::cl::desc("With channels-last, the shape-class Winograd convs "
                     "that load channels-last inputs: off, params, or "
                     "<channels>[:all] (hip-rocmlir-channels-last's "
                     "winograd-load)"),
      llvm::cl::init("off")};
  Option<bool> channelsLastWinogradViewLoad{
      *this, "channels-last-winograd-view-load",
      llvm::cl::desc("With channels-last, a Winograd conv that reads a "
                     "DepthToSpace source in place takes it channels-last"),
      llvm::cl::init(false)};
  Option<bool> channelsLastPadCarrier{
      *this, "channels-last-pad-carrier",
      llvm::cl::desc("With channels-last, pads with compile-time pads carry "
                     "channels-last tensors"),
      llvm::cl::init(false)};
  Option<bool> channelsLastPoolCarrier{
      *this, "channels-last-pool-carrier",
      llvm::cl::desc("With channels-last, K x K stride-K average and max "
                     "pools without padding carry channels-last tensors"),
      llvm::cl::init(false)};
  Option<bool> channelsLastResizeCarrier{
      *this, "channels-last-resize-carrier",
      llvm::cl::desc("With channels-last, static resizes of H and W carry "
                     "channels-last tensors"),
      llvm::cl::init(false)};
  Option<bool> channelsLastCommuteViews{
      *this, "channels-last-commute-views",
      llvm::cl::desc("With channels-last, absorbed nearest-upsample views "
                     "are read channels-last"),
      llvm::cl::init(false)};
  Option<bool> channelsLastKyxc{
      *this, "channels-last-kyxc",
      llvm::cl::desc("With channels-last, pass constant filters KYXC"),
      llvm::cl::init(false)};
};

/// The rocMLIR fusion as one pipeline, for LIT and hip-mlir-opt.
void buildRocMlirFusionPipeline(OpPassManager &pm,
                                const RocMlirFusionPipelineOptions &options);

struct RocMlirPipelineOptions : PassPipelineOptions<RocMlirPipelineOptions> {};

/// Build rocmlirTriton pipeline
void buildRocMlirPipeline(OpPassManager &pm,
                          const RocMlirPipelineOptions &options);

/// Register all pipelines with MLIR's global pass registry so they appear
/// in hip-mlir-opt --help and are usable as single-flag invocations.
/// Follows the torch-mlir PassPipelineRegistration pattern.
void registerHipPipelines();

} // namespace hip
} // namespace mlir

#endif // HIP_DIALECT_TRANSFORMS_PIPELINES_H
