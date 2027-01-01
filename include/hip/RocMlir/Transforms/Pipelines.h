/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_ROCMLIR_TRANSFORMS_PIPELINES_H
#define HIP_ROCMLIR_TRANSFORMS_PIPELINES_H

#include "hip/RocMlir/Transforms/Passes.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassOptions.h"

#include <string>

namespace mlir {
namespace hip {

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
  /// the shared-reader members of hip-rocmlir-merge-sibling-anchors.
  /// hip-split-conv-over-concat then runs last whatever `concatSplit` says,
  /// to remove the derived marks.
  bool convFusion = false;
  /// The passes that can report what they did print it.
  bool verbose = false;
};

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
void addRocMlirFusionPasses(
    OpPassManager &pm, const FuseRocMlirAnchorPassOptions &fuseOptions,
    llvm::StringRef reportPath = "", bool winograd = false,
    const FuseRocMlirAttentionPassOptions &attentionOptions = {},
    const RocMlirChannelsLastPassOptions &channelsLast = {},
    const RocMlirFusionExtraOptions &extra = {});

/// The default min-spatial of the channels-last layout. The pass's rules
/// decide which tensors go NHWC, not a size floor.
constexpr int64_t kRocMlirChannelsLastMinSpatial = 2;

/// HIPDNN_EP_ROCMLIR_CHANNELS_LAST as the provider reads it. The provider
/// takes "1" when the variable is unset and the arch's parameter set has
/// layoutDefaultOn (ConvLayoutParams.h), else "0". The value follows the on /
/// off rule of every switch (hip_value_is_on): empty, "0", "false", "off"
/// and "no" (any case) keep NCHW, and the module is the one built without
/// the pass; anything else turns the layout on. On, every tensor the pass's
/// rules qualify is stored NHWC, and a kernel without a tuned row is searched
/// at session creation like any other. "<n>" and "force:<n>", n >= 2, also
/// set the smallest height x width.
struct RocMlirChannelsLastSetting {
  int64_t minSpatial = 0;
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
  Option<int64_t> maxF32HeadDim{
      *this, "max-f32-head-dim",
      llvm::cl::desc("Widest head of an f32 attention in pieces whose kernel "
                     "pays on the target GPU; 0 is no limit"),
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

/// Register the rocMLIR pipelines with MLIR's global pass registry, next to
/// registerHipPipelines.
void registerHipRocMlirPipelines();

} // namespace hip
} // namespace mlir

#endif // HIP_ROCMLIR_TRANSFORMS_PIPELINES_H
