##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

message(STATUS "Building Conversion Libraries")

# Frontend-neutral helpers shared by conversions targeting the HIP dialect.
add_library(HipConversionUtils STATIC
  HipConversionUtils.cpp
)

add_dependencies(HipConversionUtils
  HipDialectIncGen
  HipTypesIncGen
  HipOpsIncGen
)

target_link_libraries(HipConversionUtils PUBLIC
  HipDialectIR
  MLIRArithUtils
  MLIRFuncDialect
  MLIRTensorDialect
  MLIRIR
  MLIRSupport
)

set_target_properties(HipConversionUtils PROPERTIES FOLDER "mlir/Conversion")

add_subdirectory(OnnxToHip)
add_subdirectory(OnnxToHipsr)
add_subdirectory(OnnxToHipDNN)
add_subdirectory(HipToLLVM)
add_subdirectory(HipToTosa)

option(HIPDNN_EP_ENABLE_XIR "Build the experimental HIP-to-XIR conversion" OFF)
if(HIPDNN_EP_ENABLE_XIR)
  add_subdirectory(HipToXIR)
endif()

# Umbrella conversion library
add_library(HipConversion STATIC
  Passes.cpp
)

# Passes.cpp includes hip/Conversion/Passes.h -> Passes.h.inc.
add_dependencies(HipConversion HipsrConversionPassIncGen)

target_link_libraries(HipConversion PUBLIC
  OnnxToHip
  OnnxToHipsr
  OnnxToHipDNN
  HipToLLVM
  HipToTosa
  MLIRIR
  MLIRPass
)

set_target_properties(HipConversion PROPERTIES FOLDER "mlir/Conversion")
if(HIPDNN_EP_BUILD_GGML)
  add_subdirectory(GgmlToHip)
endif()
