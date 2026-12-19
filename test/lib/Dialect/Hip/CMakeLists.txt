##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

add_library(HipTestPasses STATIC
  TestHipPasses.cpp
)

target_include_directories(HipTestPasses PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/../..
)

target_link_libraries(HipTestPasses PUBLIC
  HipDialectIR
  MLIRIR
  MLIRPass
  MLIRSupport
  MLIRTransformUtils
)

# test-hip-rocmlir-channels-last-gate drives the compiler's channels-last gate,
# which lowers kernels to rock. LibHipCompiler also carries the
# ENABLE_ROCMLIRTRITON define the pass is compiled under.
if(ENABLE_ROCMLIRTRITON)
  target_include_directories(HipTestPasses PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_BINARY_DIR}/include
  )
  add_dependencies(HipTestPasses HipPassesIncGen)
  target_link_libraries(HipTestPasses PUBLIC LibHipCompiler)
endif()
