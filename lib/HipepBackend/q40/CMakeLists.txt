##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##
cmake_minimum_required(VERSION 3.18)
get_filename_component(_q40_root "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(hipep_q40_cache LANGUAGES CXX)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
  set(HIP_ARCHITECTURES gfx11-generic CACHE STRING "Q4_0 target slice")
  include("${_q40_root}/lib/Runtime/Kernels/cmake/hip_utils.cmake")
  set(HIPEP_Q40_SDK_ROOT "" CACHE PATH "Matching installed HIP-EP SDK")
  if(NOT HIPEP_Q40_SDK_ROOT)
    message(FATAL_ERROR "HIPEP_Q40_SDK_ROOT must select an existing SDK")
  endif()
  add_library(custom_kernels_gfx11-generic SHARED IMPORTED)
  if(WIN32)
    set_target_properties(custom_kernels_gfx11-generic PROPERTIES
      IMPORTED_LOCATION "${HIPEP_Q40_SDK_ROOT}/bin/custom_kernels_gfx11-generic.dll"
      IMPORTED_IMPLIB "${HIPEP_Q40_SDK_ROOT}/lib/custom_kernels_gfx11-generic.lib")
  else()
    set_target_properties(custom_kernels_gfx11-generic PROPERTIES
      IMPORTED_LOCATION "${HIPEP_Q40_SDK_ROOT}/lib/libcustom_kernels_gfx11-generic.so")
  endif()
endif()
if(NOT TARGET custom_kernels_gfx11-generic)
  message(FATAL_ERROR "Q4_0 preparation requires the gfx11-generic kernel target")
endif()
# GGML Q4_0/Q8_0/Q4_K converters and the Q4_K per-call affine term.
hip_add_library(hipep_q40_prepack STATIC
  "${_q40_root}/lib/Runtime/Kernels/hip/matmul_nbits_prepack_kernel.hip"
  "${_q40_root}/lib/Runtime/Kernels/hip/matmul_nbits_affine_kernel.hip"
  INCLUDE_DIRECTORIES "${_q40_root}/lib/Runtime/Kernels/include"
    "${_q40_root}/lib/Runtime/Kernels/hip"
  COMPILE_OPTIONS -DHIP_KERNEL_API=
  OFFLOAD_ARCHS gfx11-generic)
set_target_properties(hipep_q40_prepack PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(hipep_q40_prepack PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O2>)
if(TARGET hipep_backend)
  target_sources(hipep_backend PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../Q40Cache.cpp")
  target_include_directories(hipep_backend PRIVATE
    "${_q40_root}/lib/Runtime/Kernels/include")
  target_compile_features(hipep_backend PRIVATE cxx_std_17)
  target_compile_definitions(hipep_backend PRIVATE HIPDNN_EP_GGML_Q40_SEPARATED)
  target_link_libraries(hipep_backend PRIVATE
    hipep_q40_prepack custom_kernels_gfx11-generic)
else()
  add_library(hipep_q40_cache STATIC "${CMAKE_CURRENT_LIST_DIR}/../Q40Cache.cpp")
  target_include_directories(hipep_q40_cache PUBLIC
    "${_q40_root}/include" "${CMAKE_CURRENT_LIST_DIR}/.."
    PRIVATE "${_q40_root}/lib/Runtime/Kernels/include")
  target_compile_features(hipep_q40_cache PRIVATE cxx_std_17)
  target_link_libraries(hipep_q40_cache PUBLIC
    hipep_q40_prepack custom_kernels_gfx11-generic hip::host)
endif()
