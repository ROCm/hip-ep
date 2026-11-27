/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// The front end of the pass registry: pipelines by name, for hip-mlir-opt and
// for HIPDNN_EP_PIPELINE. The pipeline builders themselves (Pipelines.cpp)
// read no environment; whatever configures them comes in as options.

#include "hip/Dialect/Transforms/Pipelines.h"
#include "hip/debug_log.h"

#include "mlir/Pass/PassRegistry.h"

using namespace mlir;

namespace {

/// A registry-built pipeline has no driver in front of it to translate the
/// environment, so its options read HIPDNN_EP_BUFFERIZE_COPY_BEFORE_WRITE
/// themselves, as the builder did before it became environment-free: any
/// non-empty value, "0" included. An explicit pipeline option wins, so the
/// variable only fills in the default.
bool copyBeforeWriteFromEnvironment(bool explicitOption) {
  return explicitOption ||
         !hip_get_env("HIPDNN_EP_BUFFERIZE_COPY_BEFORE_WRITE").empty();
}

void buildOnnxToHipFromRegistry(OpPassManager &pm,
                                const hip::OnnxToHipPipelineOptions &opts) {
  hip::OnnxToHipPipelineOptions effective;
  effective.externalizeOutputDir = opts.externalizeOutputDir;
  effective.externalizeMinNumElements = opts.externalizeMinNumElements;
  effective.skipConstantData = opts.skipConstantData;
  effective.bufferizeCopyBeforeWrite =
      copyBeforeWriteFromEnvironment(opts.bufferizeCopyBeforeWrite);
  hip::buildOnnxToHipPipeline(pm, effective);
}

void buildHipdnnFromRegistry(OpPassManager &pm,
                             const hip::HipdnnPipelineOptions &opts) {
  hip::HipdnnPipelineOptions effective;
  effective.constantsFile = opts.constantsFile;
  effective.constantsDir = opts.constantsDir;
  effective.externalizeMinNumElements = opts.externalizeMinNumElements;
  effective.bufferizeCopyBeforeWrite =
      copyBeforeWriteFromEnvironment(opts.bufferizeCopyBeforeWrite);
  hip::buildHipdnnPipeline(pm, effective);
}

} // namespace

void mlir::hip::registerHipPipelines() {
  PassPipelineRegistration<OnnxToHipPipelineOptions>(
      "onnx-to-hip-pipeline",
      "Lower ONNX IR to bufferized HIP memref IR with optional constant "
      "externalization",
      buildOnnxToHipFromRegistry);

  PassPipelineRegistration<HipToLLVMPipelineOptions>(
      "hip-to-llvm-pipeline",
      "Lower HIP memref IR to LLVM dialect and generate C interface",
      buildHipToLLVMPipeline);

  PassPipelineRegistration<HipdnnPipelineOptions>(
      "hipdnn-pipeline", "Complete HIPDNN ONNX→HIP→LLVM→Interface pipeline",
      buildHipdnnFromRegistry);

  PassPipelineRegistration<RocMlirPipelineOptions>(
      "rocmlir-pipeline", "RocMLIR pipeline", buildRocMlirPipeline);

  PassPipelineRegistration<RocMlirFusionPipelineOptions>(
      "hip-rocmlir-fusion",
      "Fuse main_graph into rocMLIR kernels and merge duplicate kernels",
      buildRocMlirFusionPipeline);
}
