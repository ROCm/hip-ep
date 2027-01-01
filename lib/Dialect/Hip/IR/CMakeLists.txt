##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

add_library(HipDialectIR STATIC
  AttentionDesc.cpp
  AttentionRegionDesc.cpp
  HipAddCanonicalize.cpp
  HipCastCanonicalize.cpp
  HipCausalConvCanonicalize.cpp
  HipGatherCanonicalize.cpp
  HipConstantData.cpp
  HipQdqIo.cpp
  HipDialect.cpp
  HipDpsOpInterface.cpp
  HipMulCanonicalize.cpp
  HipElementMoveInterface.cpp
  HipKQuantOps.cpp
  HipPReluCanonicalize.cpp
  HipOpStateInterface.cpp
  HipOutlinedCallOpInterface.cpp
  HipPadCanonicalize.cpp
  HipPackedMatmul.cpp
  HipPoolCanonicalize.cpp
  RuntimeAccessOpInterface.cpp
  HipReadbackCanonicalize.cpp
  HipReduceCanonicalize.cpp
  HipReifyResultShapesImpl.cpp
  HipResizeCanonicalize.cpp
  HipRopeCanonicalize.cpp
  HipShapeUtils.cpp
  HipShapeUtilsEinsum.cpp
  HipShapeUtilsGather.cpp
  HipGatherElementsCanonicalize.cpp
  HipShapeUtilsMatmulGemm.cpp
  HipMatmulTransposeFold.cpp
  HipShapeUtilsReduction.cpp
  HipSqrtCanonicalize.cpp
  HipShapeUtilsShapeOps.cpp
  HipTileExpandCanonicalize.cpp
  HipTransposeCanonicalize.cpp
  HipTransposeUnitDimCanonicalize.cpp
  HipTransposeReshapeCanonicalize.cpp
  HipTransposeUtils.cpp
)

add_dependencies(HipDialectIR
  HipDialectIncGen
  HipTypesIncGen
  HipDpsOpInterfaceIncGen
  HipOpStateInterfaceIncGen
  HipOutlinedCallOpInterfaceIncGen
  RuntimeAccessOpInterfaceIncGen
  HipElementMoveInterfaceIncGen
  HipOpsIncGen
)

# HipDialect.cpp pulls in the TableGen-generated op definitions for every Hip op
# (each now carrying the DPS/reify/infer interface bodies). On top of the
# shape-inference cascade the single translation unit exceeds MSVC's default
# COFF section limit (fatal error C1128). /bigobj raises it. No-op on non-MSVC.
if(MSVC)
  target_compile_options(HipDialectIR PRIVATE /bigobj)
endif()

target_link_libraries(HipDialectIR PUBLIC
  MLIRArithDialect
  MLIRIR
  MLIRSupport
  MLIRDestinationStyleOpInterface
  MLIRFuncDialect
  MLIRInferTypeOpInterface
  MLIRTensorDialect
  MLIRMemRefDialect
  # OpStateOpInterface's emitOpStateConstruct helper emits LLVM-dialect calls
  # (the per-op state constructor calls woven into the op-state init function).
  MLIRLLVMDialect
)
