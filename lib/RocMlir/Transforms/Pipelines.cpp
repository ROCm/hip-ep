/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/RocMlir/Transforms/Pipelines.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "hip/RocMlir/Transforms/Passes.h"
#include "hip/debug_log.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/Passes.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"

using namespace mlir;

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
  RocMlirMergeSiblingAnchorsPassOptions siblingOptions;
  if (extra.convFusion) {
    siblingOptions.sharedReaders = true;
    siblingOptions.verbose = extra.verbose;
  }
  // The split pass below then leaves a merged conv alone and removes the
  // mark.
  siblingOptions.markDerived = extra.concatSplit || extra.convFusion;
  pm.addNestedPass<func::FuncOp>(
      createRocMlirMergeSiblingAnchorsPass(siblingOptions));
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
  if (winograd || extra.winogradF32) {
    WinogradConvPassOptions winogradOptions;
    winogradOptions.f16 = winograd;
    winogradOptions.viewRead = extra.winogradViewRead;
    winogradOptions.viewMinSpatial = extra.winogradViewMinSpatial;
    winogradOptions.layoutParams = extra.layoutParams;
    winogradOptions.channelsLastGate = extra.winogradChannelsLastGate;
    winogradOptions.f32 = extra.winogradF32;
    winogradOptions.verbose = extra.verbose;
    pm.addNestedPass<func::FuncOp>(createWinogradConvPass(winogradOptions));
  }
  pm.addNestedPass<func::FuncOp>(createRocMlirMaxPoolAsViewsPass());
  pm.addNestedPass<func::FuncOp>(createHoistPointwiseOverViewsPass());
  pm.addNestedPass<func::FuncOp>(createRocMlirPrepareQuantPass());
  pm.addNestedPass<func::FuncOp>(createFuseRocMlirElementwisePass());
  pm.addNestedPass<func::FuncOp>(createRocMlirPreFusionPass());
  pm.addNestedPass<func::FuncOp>(createFuseRocMlirAnchorPass(fuseOptions));
  // Before duplicates merge, while every kernel still has one caller.
  if (channelsLast.minSpatial > 0)
    pm.addPass(createRocMlirChannelsLastPass(channelsLast));
  pm.addPass(func::createDuplicateFunctionEliminationPass());
  if (!reportPath.empty()) {
    FuseROCMlirReportPassOptions reportOptions;
    reportOptions.output = reportPath.str();
    pm.addPass(createFuseROCMlirReportPass(reportOptions));
  }
}

mlir::hip::RocMlirChannelsLastSetting
mlir::hip::parseRocMlirChannelsLastSetting(llvm::StringRef value) {
  value = value.trim();
  RocMlirChannelsLastSetting setting;
  // The on / off rule of every switch (hip_value_is_on): empty, 0, false,
  // off and no are off, anything else is on.
  if (!hip_value_is_on(value.str()))
    return setting;
  // On. Only a number, alone or after "force:", sets the smallest size.
  setting.minSpatial = kRocMlirChannelsLastMinSpatial;
  value.consume_front("force:");
  int64_t minSpatial = 0;
  if (!value.getAsInteger(10, minSpatial) && minSpatial > 1)
    setting.minSpatial = minSpatial;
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

void mlir::hip::registerHipRocMlirPipelines() {
  PassPipelineRegistration<RocMlirPipelineOptions>(
      "rocmlir-pipeline", "RocMLIR pipeline", buildRocMlirPipeline);

  PassPipelineRegistration<RocMlirFusionPipelineOptions>(
      "hip-rocmlir-fusion",
      "Fuse main_graph into rocMLIR kernels and merge duplicate kernels",
      buildRocMlirFusionPipeline);
}
