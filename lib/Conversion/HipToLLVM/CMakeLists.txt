##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

add_library(HipToLLVM STATIC
  HipToLLVM.cpp
  HostScalarAnalysis.cpp
  RuntimeAccessInterface.cpp
  MemoryLowering.cpp
  CopyOpsLowering.cpp
  ConvLowering.cpp
  ConvTransposeLowering.cpp
  MatmulLowering.cpp
  RocMlirLowering.cpp
  WinogradConvLowering.cpp
  ElementwiseLowering.cpp
  PowerLowering.cpp
  ActivationLowering.cpp
  BiasGeluLowering.cpp
  FastGeluLowering.cpp
  TriluLowering.cpp
  NormLowering.cpp
  GatherLowering.cpp
  GatherElementsLowering.cpp
  TopKLowering.cpp
  RandomNormalLikeLowering.cpp
  ArgMaxLowering.cpp
  ScatterElementsLowering.cpp
  CompressLowering.cpp
  OneHotLowering.cpp
  RangeLowering.cpp
  CastLowering.cpp
  ReduceLowering.cpp
  TransposeLowering.cpp
  RopeLowering.cpp
  GqaLowering.cpp
  MlaAttentionLowering.cpp
  GqaCachedLowering.cpp
  MultiHeadAttentionLowering.cpp
  PagedAttentionLowering.cpp
  MatMulNBitsLowering.cpp
  DequantBnb4Lowering.cpp
  QMoELowering.cpp
  QMoEAmdLowering.cpp
  GatherBlockQuantizedLowering.cpp
  QdqLowering.cpp
  GraphLowering.cpp
  CausalConvWithStateLowering.cpp
  NGramHashMappingLowering.cpp
  GemmLowering.cpp
  WhereLowering.cpp
  BitwiseLowering.cpp
  EqualLowering.cpp
  OrLowering.cpp
  AndLowering.cpp
  DivLowering.cpp
  LinearAttentionLowering.cpp
  GatedDeltaNetLowering.cpp
  DynamicSparseAttentionLowering.cpp
  SparseAttentionIndexerLowering.cpp
  PackedSparseAttentionIndexerLowering.cpp
  SparsePagedAttentionLowering.cpp
  UnaryElementwiseLowering.cpp
  CumSumLowering.cpp
  PadLowering.cpp
  TileLowering.cpp
  ExpandLowering.cpp
  LessLowering.cpp
  GatherNDLowering.cpp
  ModLowering.cpp
  SliceLowering.cpp
  ScatterNDLowering.cpp
  TensorScatterLowering.cpp
  NonZeroLowering.cpp
  NonMaxSuppressionLowering.cpp
  ReadbackDimLowering.cpp
  ReadbackScalarLowering.cpp
  CheckExtentLowering.cpp
  SizeLowering.cpp
  LoopLowering.cpp
  ScanLowering.cpp
  IfLowering.cpp
  PoolLowering.cpp
  ResizeLowering.cpp
  GridSampleLowering.cpp
  RoiAlignLowering.cpp
  GlobalPoolLowering.cpp
  QElementwiseLowering.cpp
  ReduceProductLowering.cpp
  SinkhornNormLowering.cpp
  QMatMulLowering.cpp
  QGemmLowering.cpp
  QConvLowering.cpp
  QLinearConvLowering.cpp
  QLinearMatMulLowering.cpp
  QLpNormalizationLowering.cpp
  QSigmoidLowering.cpp
)
# The K-quant and token-major GQA lowering, whose runtime wrappers only llama.cpp's
# ggml path builds (HIPDNN_EP_BUILD_GGML).
if(HIPDNN_EP_BUILD_GGML)
  target_sources(HipToLLVM PRIVATE KQuantLowering.cpp)
endif()

add_dependencies(HipToLLVM
  HipDialectIncGen
  HipTypesIncGen
  HipOpsIncGen
  HipPassesIncGen
)

target_link_libraries(HipToLLVM PUBLIC
  HipDialectIR
  MLIRPass
  MLIRLLVMDialect
  MLIRLLVMCommonConversion
  MLIRMemRefDialect
  MLIRBufferizationTransforms
  MLIRTransforms
  MLIRArithTransforms
  # convert-hip-to-llvm populates the standard dialect->LLVM lowering patterns
  # (func/memref/arith/cf) directly in HipToLLVM.cpp. Link them here so every
  # consumer inherits them transitively in the correct order instead of each
  # executable re-listing them (and getting the link order right by luck).
  MLIRFuncToLLVM
  MLIRMemRefToLLVM
  MLIRArithToLLVM
  MLIRControlFlowToLLVM
  # ConvertToLLVMPatternInterface: convert-hip-to-llvm walks the module and
  # collects HIP->LLVM lowerings from out-of-tree (plugin) dialects that
  # implement this interface. See the guarded walk in HipToLLVM.cpp.
  MLIRConvertToLLVMInterface
)

# Guard dtype before the unchanged runtime ABI reduces it to byte width.
if(HIP_EP_RING_ENABLED)
    target_compile_definitions(HipToLLVM PRIVATE HIP_EP_RING_ENABLED=${HIP_EP_RING_ENABLED})
endif()
