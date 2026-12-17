##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

add_library(HipTorchToHip STATIC
  Passes.cpp
  Patterns/Activations.cpp
  Patterns/Arithmetic.cpp
  Patterns/Constants.cpp
  Patterns/Copy.cpp
  Patterns/Elementwise.cpp
  Patterns/Indexing.cpp
  Patterns/Layout.cpp
  Patterns/Reductions.cpp
  Patterns/StaticScalar.cpp
  Patterns/Creation.cpp
  Patterns/Tensor.cpp
  SourceDialects.cpp
  TargetDialects.cpp
)
add_dependencies(HipTorchToHip HipDialectIR HipConversionUtils)
target_compile_features(HipTorchToHip PRIVATE cxx_std_17)
# Consumers include "Conversion/TorchToHip/<header>.h", so the headers' generic
# names (Passes.h, Patterns.h) never collide with other targets' headers.
target_include_directories(HipTorchToHip PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/../..")
target_link_libraries(HipTorchToHip PRIVATE
  HipConversionUtils
  HipDialectIR
  MLIRArithDialect
  MLIRFuncDialect
  MLIRFuncTransforms
  MLIRPass
  MLIRTensorDialect
  MLIRTransformUtils
  HipTorchMLIR
)
set_target_properties(HipTorchToHip PROPERTIES POSITION_INDEPENDENT_CODE ON)
