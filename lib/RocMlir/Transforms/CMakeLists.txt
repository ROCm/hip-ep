##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# The passes and pipelines that only the rocMLIR flow creates. They use the
# generic HIP transforms, never the other way round. No rocMLIR header is
# needed, so the library is part of every build.
add_library(HipRocMlirTransforms STATIC
  ConvLayoutParams.cpp
  DecomposeMatMulNBits.cpp
  FuseRocMlirAnchor.cpp
  FuseRocMlirAttention.cpp
  FuseRocMlirElementwise.cpp
  FuseROCMlirReport.cpp
  GemmGemm.cpp
  HoistPointwiseOverViews.cpp
  KernelOutline.cpp
  MergeConvAdd.cpp
  Pipelines.cpp
  QLinearPlan.cpp
  QuantizedEpilogue.cpp
  RebiasUnsignedQuantize.cpp
  RocMlirAttentionProfit.cpp
  RocMlirChannelsLast.cpp
  RocMlirMaxPoolAsViews.cpp
  RocMlirMergeSiblingAnchors.cpp
  RocMlirPreFusion.cpp
  RocMlirPrepareQuant.cpp
  SinkQuantize.cpp
  SplitConvOverConcat.cpp
  WinogradConv.cpp
)

add_dependencies(HipRocMlirTransforms
  HipDialectIncGen
  HipTypesIncGen
  HipOpsIncGen
  HipPassesIncGen
  HipRocMlirPassesIncGen
)

target_link_libraries(HipRocMlirTransforms PUBLIC
  HipDialectTransforms
  HipDialectIR
  HipToTosa
  MLIRAnalysis
  MLIRArithDialect
  MLIRFuncDialect
  MLIRFuncTransforms
  MLIRIR
  MLIRPass
  MLIRTensorDialect
  MLIRTransformUtils
  MLIRTransforms
  MLIRUBDialect
)
