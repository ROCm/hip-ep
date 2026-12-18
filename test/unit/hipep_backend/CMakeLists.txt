##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# libhipep_backend without a device: descriptions of graphs built as ggml
# builds them, the sizes their operations make one, dynamic signatures and
# fits.
add_executable(hipep-backend-test test_hipep_backend.cpp)
target_link_libraries(hipep-backend-test PRIVATE hipep_backend_graph)
add_test(NAME HipepBackendUnitTest COMMAND hipep-backend-test)

# The real split compiler routes packed weights to the wrapper the compiler
# lowers them for (packed_routing.py). With a supported GPU and a compiler
# backend, the lowered encodings call wrap_packed_matmul.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
# With Loom, the test fails when the current GPU is one Loom targets but
# nothing was lowered, and is skipped only when it is not.
set(_routing_backend "")
if(HIP_EP_ENABLE_LOOM)
  get_property(_routing_processors GLOBAL PROPERTY HIP_LOOM_PROCESSORS)
  list(JOIN _routing_processors "," _routing_processors)
  set(_routing_backend "--expect-backend=${_routing_processors}")
endif()
add_test(NAME HipepBackend.PackedMatmulRouting
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/packed_routing.py"
          $<TARGET_FILE:hipep-backend-test> "${CLANG_EXECUTABLE}"
          ${_routing_backend})
set_tests_properties(HipepBackend.PackedMatmulRouting PROPERTIES
  SKIP_RETURN_CODE 77)
