##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# ============================================================================
# PDLL Pattern Compilation
# ============================================================================
# hip-fusion-transform matches and rewrites HIP ops through PDLL patterns
# compiled into this library as a byte array. See cmake/HipPdllPatterns.cmake
# for the toolchain discovery and the no-mlir-pdll fallback, and
# HipFusionTransform.cpp for the accessors it declares.
include(${CMAKE_SOURCE_DIR}/cmake/HipPdllPatterns.cmake)

hip_add_pdll_patterns(
  NAME HipFusionTransformPdll
  ENTRY HipFusionTransformPatterns.pdll
  SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/fusion_pattern
  SYMBOL hip_pdl_fusion_transform
  OUT_VAR HIP_FUSION_TRANSFORM_PDL_CPP
)

add_library(HipDialectTransforms STATIC
  ${HIP_FUSION_TRANSFORM_PDL_CPP}
  # Native C++ rewrites driven by hip-fusion-transform alongside the PDLL
  # ones. Each is a .hpp/.cpp pair so that HipFusionTransform.cpp, which
  # instantiates the driver, only ever sees their populate declarations.
  fusion_pattern/linear_attention_group_fold.cpp
  fusion_pattern/matmul_nbits_group.cpp
  fusion_pattern/mla_attention_fusion.cpp
  fusion_pattern/pad_pad_fusion.cpp
  fusion_pattern/patch_embed_conv_to_gemm.cpp
  fusion_pattern/batch_norm_fusion.cpp
  fusion_pattern/geglu_fusion.cpp
  fusion_pattern/gelu_fusion.cpp
  fusion_pattern/hyper_connection_up_pre_mix.cpp
  fusion_pattern/reduce_chain_fusion.cpp
  fusion_pattern/runtime_shape.cpp
  fusion_pattern/swiglu_fusion.cpp
  fusion_pattern/scaled_masked_softmax_fusion.cpp
  fusion_pattern/decomposed_attention_fusion.cpp
  fusion_pattern/transpose_removal/transpose_removal.cpp
  fusion_pattern/vision_attention_fusion.cpp
  fusion_pattern/hc_pre_mix_gemm_fusion.cpp
  AddHipContextArg.cpp
  AssignOpStateSlots.cpp
  BufferUtils.cpp
  CollectPoolMetadata.cpp
  DecomposeConvTranspose.cpp
  DecomposeMatMulNBits.cpp
  ExternalizeConstants.cpp
  FixLoopAccumulatorOffset.cpp
  FoldBatchNorm.cpp
  FoldSliceStackTranspose.cpp
  FoldLayerNorm.cpp
  FuseReduceOfProduct.cpp
  FoldSliceIntoConv.cpp
  FoldPointwiseConvPair.cpp
  FoldSpaceToDepthIntoConv.cpp
  FoldNormEpilogue.cpp
  FoldConstantExtracts.cpp
  FoldExtractSlices.cpp
  ForwardConcatSlots.cpp
  FuseRocMlirAnchor.cpp
  FuseRocMlirAttention.cpp
  RocMlirAttentionProfit.cpp
  FuseROCMlirReport.cpp
  FuseRocMlirElementwise.cpp
  GemmGemm.cpp
  GenerateInterface.cpp
  GenerateOpStateInit.cpp
  HipFusionTransform.cpp
  HoistAllocSizeArith.cpp
  InferLoopBodyShapesPass.cpp
  InferShapesPass.cpp
  KernelOutline.cpp
  LoopBodyToOutParams.cpp
  LowerAllocs.cpp
  HoistPointwiseOverUpsample.cpp
  MergeSiblingMatmuls.cpp
  HoistPointwiseOverViews.cpp
  WinogradConv.cpp
  WinogradGuardInputs.cpp
  # hip.winograd_conv configuration, shared by the rocMLIR flow and the
  # default flow. The kernels themselves are compiled ahead of time into
  # custom_kernels_<arch> (lib/Runtime/Kernels/hip/winograd).
  WinogradKernel.cpp
  MaterializeHostScalars.cpp
  OptimizeMemRefs.cpp
  Pipelines.cpp
  PoolAllocs.cpp
  PoolLifetimeAnalysis.cpp
  PromoteStridedHipOperands.cpp
  QLinearPlan.cpp
  QuantizedEpilogue.cpp
  RebiasUnsignedQuantize.cpp
  RecognizeNearestUpsample.cpp
  RelaxMultiDynExpandShape.cpp
  RocMlirMaxPoolAsViews.cpp
  RocMlirPreFusion.cpp
  RocMlirPrepareQuant.cpp
  ResolveExternConstants.cpp
  ResolveMemRefDims.cpp
  ResolvePoolDomainConflicts.cpp
  ResolveTensorDims.cpp
  RecognizePermutation.cpp
  SinkQuantize.cpp
  SplitDuplicateDpsInits.cpp
  UseOutputAllocator.cpp
)

add_dependencies(HipDialectTransforms
  HipDialectIncGen
  HipTypesIncGen
  HipOpsIncGen
  HipPassesIncGen
  HipSchemas
)

# Only defined when mlir-pdll was found; the fallback writes the byte array at
# configure time and needs no build-time step.
if(TARGET HipFusionTransformPdll)
  add_dependencies(HipDialectTransforms HipFusionTransformPdll)
endif()

target_link_libraries(HipDialectTransforms PUBLIC
  HipDialectIR
  HipConstantsIO
  HipToLLVM
  HipToTosa
  OnnxToHip
  HipSchemasLib
  MLIRPass
  MLIRTransforms
  MLIRCallInterfaces
  MLIRFuncDialect
  MLIRMemRefDialect
  MLIRArithDialect
  MLIRSCFDialect
  MLIRAffineDialect
  MLIRLLVMDialect
  MLIRBufferizationDialect
  MLIRBufferizationTransforms
  MLIRBufferizationPipelines
  MLIRBufferizationToMemRef
  MLIRAffineToStandard
  MLIRArithToLLVM
  MLIRMemRefToLLVM
  MLIRFuncToLLVM
  MLIRReconcileUnrealizedCasts
  MLIRLinalgDialect
  MLIRLinalgTransforms
  MLIRSCFToControlFlow
  MLIRInferTypeOpInterface
  MLIRTensorDialect
  MLIRPDLDialect
  MLIRPDLInterpDialect
  MLIRParser
  flatbuffers::flatbuffers
)

# The ggml-to-hip pipeline (HIPDNN_EP_BUILD_GGML).
if(HIPDNN_EP_BUILD_GGML)
  target_link_libraries(HipDialectTransforms PUBLIC GgmlToHip)
endif()
# The one place the pipeline reaches the Loom backend (Pipelines.cpp).
if(HIP_EP_ENABLE_LOOM)
  target_compile_definitions(HipDialectTransforms PRIVATE HIP_EP_ENABLE_LOOM)
  target_link_libraries(HipDialectTransforms PUBLIC HipLoom)
endif()
