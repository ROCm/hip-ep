##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

add_executable(hip-mlir-opt hip-mlir-opt.cpp)

add_dependencies(hip-mlir-opt
  HipDialectIncGen
  HipTypesIncGen
  HipOpsIncGen
  HipPassesIncGen
  HipRocMlirPassesIncGen
)
target_link_libraries(hip-mlir-opt PRIVATE
  HipSupport
  LibHipCompiler
  HipDialectIR
  HipRocMlirTransforms
  HipDialectTransforms
  HipToLLVM
  OnnxToHip
  MLIROptLib
  MLIRSupport
  MLIRIR
  MLIRParser
  MLIRPass
  MLIRTransforms
  MLIRAnalysis
  MLIRAffineDialect
  MLIRArithDialect
  MLIRControlFlowDialect
  MLIRFuncDialect
  MLIRMemRefDialect
  MLIRMemRefTransforms
  MLIRSCFDialect
  MLIRTensorDialect
  MLIRTensorInferTypeOpInterfaceImpl
  MLIRDestinationStyleOpInterface
  MLIRBufferizationDialect
  MLIRBufferizationTransforms
  MLIRBufferizationPipelines
  MLIRBufferizationToMemRef
  MLIRArithTransforms
  MLIRSCFTransforms
  MLIRTensorTransforms
  MLIRFuncTransforms
  MLIRLLVMDialect
  MLIRLLVMCommonConversion
  MLIRArithToLLVM
  MLIRMemRefToLLVM
  MLIRFuncToLLVM
  MLIRIndexToLLVM
  MLIRSCFToControlFlow
  MLIRControlFlowToLLVM
  MLIRConvertToLLVMPass
  MLIRReconcileUnrealizedCasts
  MLIRTransformUtils
  ${llvm_libs}
)

if(BUILD_HIP_UNIT_TESTS)
  target_compile_definitions(hip-mlir-opt PRIVATE
    HIPDNN_EP_INCLUDE_TEST_PASSES=1
  )
  target_link_libraries(hip-mlir-opt PRIVATE HipTestPasses)
endif()
if(HIPDNN_EP_BUILD_PYTORCH)
  # The Torch dialect and convert-torch-to-hip, for the PyTorch lit tests.
  target_compile_definitions(hip-mlir-opt PRIVATE HIPDNN_EP_BUILD_PYTORCH=1)
  target_link_libraries(hip-mlir-opt PRIVATE HipTorchToHip)
endif()
# After the other libraries so the GNU ld rescan group is the last link item.
hip_link_rocmlir_closure(hip-mlir-opt)

# Install target
install(TARGETS hip-mlir-opt
  RUNTIME DESTINATION bin
)
