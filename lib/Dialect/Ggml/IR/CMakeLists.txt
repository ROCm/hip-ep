##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

add_library(GgmlDialectIR STATIC
  GgmlDialect.cpp
  GgmlMetadata.cpp
  GgmlOps.cpp
  ops/AddId.cpp
  ops/Arange.cpp
  ops/Argsort.cpp
  ops/Concat.cpp
  ops/Cont.cpp
  ops/Cpy.cpp
  ops/Elementwise.cpp
  ops/Fill.cpp
  ops/FlashAttentionExt.cpp
  ops/GatedDeltaNet.cpp
  ops/GetRows.cpp
  ops/Glu.cpp
  ops/HyperConnection.cpp
  ops/MulMat.cpp
  ops/Math.cpp
  ops/MulMatId.cpp
  ops/Pad.cpp
  ops/Permute.cpp
  ops/Conv2dDw.cpp
  ops/Pool1d.cpp
  ops/Pool2d.cpp
  ops/Repeat.cpp
  ops/Reshape.cpp
  ops/Rope.cpp
  ops/SetRows.cpp
  ops/SoftMax.cpp
  ops/SparseAttention.cpp
  ops/SsmConv.cpp
  ops/SsmScan.cpp
  ops/Store.cpp
  ops/SparseAttention.cpp
  ops/SumRows.cpp
  ops/TopK.cpp
  ops/Unary.cpp
  ops/View.cpp)
add_dependencies(GgmlDialectIR
  GgmlAttrsIncGen
  GgmlDialectIncGen
  GgmlEnumsIncGen
  GgmlOpsIncGen
  GgmlShapeExprIncGen
  GgmlShapeRuleIncGen)
target_link_libraries(GgmlDialectIR PUBLIC
  MLIRIR
  MLIRSupport
  MLIRDestinationStyleOpInterface
  MLIRSideEffectInterfaces
  MLIRViewLikeInterface)
set_target_properties(GgmlDialectIR PROPERTIES
  FOLDER "mlir/Dialect"
  POSITION_INDEPENDENT_CODE ON)
