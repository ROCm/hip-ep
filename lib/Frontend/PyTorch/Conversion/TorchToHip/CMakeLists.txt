##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

add_library(HipTorchToHip STATIC
  Passes.cpp
  SourceDialects.cpp
  TargetDialects.cpp
)
add_dependencies(HipTorchToHip HipDialectIR)
target_compile_features(HipTorchToHip PRIVATE cxx_std_17)
target_include_directories(HipTorchToHip PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(HipTorchToHip PRIVATE
  HipDialectIR
  MLIRArithDialect
  MLIRFuncDialect
  MLIRFuncTransforms
  MLIRPass
  MLIRTensorDialect
  MLIRTransformUtils
  TorchMLIRTorchDialect
  TorchMLIRTorchUtils
)
set_target_properties(HipTorchToHip PROPERTIES POSITION_INDEPENDENT_CODE ON)
