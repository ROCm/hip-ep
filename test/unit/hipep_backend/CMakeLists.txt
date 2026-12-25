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
if(TARGET hip-loom-test-runtime)
  # Loom reads the GPU through TheRock's HIP runtime (test/unit).
  add_dependencies(hipep-backend-test hip-loom-test-runtime)
endif()
set_tests_properties(HipepBackend.PackedMatmulRouting PROPERTIES
  SKIP_RETURN_CODE 77)

# One ggml graph through libhipep_backend on the GPU: a chain of products by
# Q4_K, Q4_0 and Q8_0 weights compiled once, its dynamic-shape code reused at
# another row count and loaded from the cache by a new context, then compiled
# by two contexts on one empty cache at the same time. It needs the
# Loom compiler backend for Q4_0 and Q8_0, so it is built only with Loom. It
# skips without a GPU or on a GPU Loom does not target, and fails when a GPU
# Loom targets rejects one of the encodings.
# (lib/HipepBackend is added after the tests; the link resolves at generate time.)
if(NOT BUILD_MOCK_RUNTIME)
  find_package(hip CONFIG REQUIRED)
  add_executable(test-hipep-backend-gpu test_hipep_backend_gpu.cpp
    "${PROJECT_SOURCE_DIR}/lib/Frontend/Ggml/GgmlTensor.cpp")
  target_include_directories(test-hipep-backend-gpu PRIVATE
    "${PROJECT_SOURCE_DIR}/lib/HipepBackend/include"
    "${PROJECT_SOURCE_DIR}/include"
    ${LLVM_INCLUDE_DIRS})
  target_link_libraries(test-hipep-backend-gpu PRIVATE hipep_backend hip::host)
  if(HIPDNN_EP_DISABLE_VENDOR_BLAS)
    target_compile_definitions(test-hipep-backend-gpu PRIVATE HIPDNN_EP_DISABLE_VENDOR_BLAS)
  endif()
  if(TARGET hip-loom-test-runtime)
    add_dependencies(test-hipep-backend-gpu hip-loom-test-runtime)
  endif()
  # The JIT loads libcustom_kernels_<arch> from libhipep_backend's directory,
  # as the installed package lays them out; link them there in the build tree
  # (copy on Windows, where symlinks need extra privileges).
  if(WIN32)
    set(_kernel_link copy_if_different)
  else()
    set(_kernel_link create_symlink)
  endif()
  foreach(_arch IN LISTS HIP_ARCHITECTURES)
    if(TARGET custom_kernels_${_arch})
      add_dependencies(test-hipep-backend-gpu custom_kernels_${_arch})
      add_custom_command(TARGET test-hipep-backend-gpu POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E ${_kernel_link}
                $<TARGET_FILE:custom_kernels_${_arch}>
                $<TARGET_FILE_DIR:hipep_backend>/$<TARGET_FILE_NAME:custom_kernels_${_arch}>
        VERBATIM)
    endif()
  endforeach()
  add_test(NAME HipepBackend.GpuRuntime
    COMMAND test-hipep-backend-gpu "${CMAKE_CURRENT_BINARY_DIR}/gpu-runtime-cache"
            --runtime)
  set_tests_properties(HipepBackend.GpuRuntime PROPERTIES
    LABELS "gpu" SKIP_RETURN_CODE 77)
endif()
if(NOT BUILD_MOCK_RUNTIME AND HIP_EP_ENABLE_LOOM)
  get_property(_gpu_graph_processors GLOBAL PROPERTY HIP_LOOM_PROCESSORS)
  list(JOIN _gpu_graph_processors "," _gpu_graph_processors)
  add_test(NAME HipepBackend.GpuGraph
    COMMAND test-hipep-backend-gpu "${CMAKE_CURRENT_BINARY_DIR}/gpu-graph-cache"
            "${_gpu_graph_processors}")
  set_tests_properties(HipepBackend.GpuGraph PROPERTIES
    LABELS "gpu" SKIP_RETURN_CODE 77)
endif()
