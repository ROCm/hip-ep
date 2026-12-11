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
  fusion_pattern/patch_embed_conv_to_gemm.cpp
  fusion_pattern/batch_norm_fusion.cpp
  fusion_pattern/geglu_fusion.cpp
  fusion_pattern/gelu_fusion.cpp
  fusion_pattern/runtime_shape.cpp
  fusion_pattern/swiglu_fusion.cpp
  fusion_pattern/scaled_masked_softmax_fusion.cpp
  fusion_pattern/transpose_removal/transpose_removal.cpp
  AddHipContextArg.cpp
  AssignOpStateSlots.cpp
  BufferUtils.cpp
  ConvertConvToWinograd.cpp
  DecomposeConvTranspose.cpp
  DecomposeMatMulNBits.cpp
  ExternalizeConstants.cpp
  FixLoopAccumulatorOffset.cpp
  FoldBatchNorm.cpp
  FoldSliceStackTranspose.cpp
  FoldLayerNorm.cpp
  FoldConstantExtracts.cpp
  ForwardConcatSlots.cpp
  FuseRocMlirAnchor.cpp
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
  HoistPointwiseOverViews.cpp
  MaterializeHostScalars.cpp
  OptimizeMemRefs.cpp
  Pipelines.cpp
  PoolAllocs.cpp
  PromoteStridedHipOperands.cpp
  QLinearPlan.cpp
  QuantizedEpilogue.cpp
  RebiasUnsignedQuantize.cpp
  RelaxMultiDynExpandShape.cpp
  RocMlirPreFusion.cpp
  RocMlirPrepareQuant.cpp
  ResolveExternConstants.cpp
  ResolveMemRefDims.cpp
  ResolveTensorDims.cpp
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
  OnnxToHipDNN
  HipSchemasLib
  MLIRPass
  MLIRTransforms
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

# hip-convert-conv-to-winograd selects its kernels through AMDMLSS, which it
# loads at run time: it compiles against the AMDMLSS headers and records where
# libamdmlss.so and the SDK's HIP are, but links neither. It reads each code
# object's ELF header to check its processor.
if(HIPDNN_EP_ENABLE_AMDMLSS)
  target_compile_definitions(HipDialectTransforms PRIVATE
    HIPDNN_EP_ENABLE_AMDMLSS
    HIPDNN_EP_AMDMLSS_LIBRARY="$<TARGET_FILE:amdmlss::amdmlss>"
    HIPDNN_EP_AMDMLSS_HIP_LIBRARY="$<TARGET_FILE:hip::amdhip64>"
    HIPDNN_EP_AMDMLSS_HIP_SONAME="$<TARGET_SONAME_FILE_NAME:hip::amdhip64>")
  target_include_directories(HipDialectTransforms PRIVATE
    $<TARGET_PROPERTY:amdmlss::amdmlss,INTERFACE_INCLUDE_DIRECTORIES>)
  target_link_libraries(HipDialectTransforms PRIVATE LLVMObject
    ${CMAKE_DL_LIBS})
endif()
