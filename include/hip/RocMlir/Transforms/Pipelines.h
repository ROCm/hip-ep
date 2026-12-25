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
void addRocMlirFusionPasses(
    OpPassManager &pm, const FuseRocMlirAnchorPassOptions &fuseOptions,
    llvm::StringRef reportPath = "", bool winograd = false,
    const FuseRocMlirAttentionPassOptions &attentionOptions = {});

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
