##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##
cmake_minimum_required(VERSION 3.18)
get_filename_component(_q40_root "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(hipep_q40 LANGUAGES CXX)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
  set(HIP_ARCHITECTURES gfx11-generic CACHE STRING "Q4_0 target slice")
  include("${_q40_root}/lib/Runtime/Kernels/cmake/hip_utils.cmake")
  set(HIPEP_Q40_SDK_ROOT "" CACHE PATH "Existing installed HIP-EP SDK")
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
  message(FATAL_ERROR "Separated Q4_0 requires the gfx11-generic kernel target")
endif()
if(TARGET hipep_backend)
  hip_add_library(hipep_q40_prepack STATIC
    "${_q40_root}/lib/Runtime/Kernels/hip/matmul_nbits_prepack_kernel.hip"
    INCLUDE_DIRECTORIES "${_q40_root}/lib/Runtime/Kernels/include"
    COMPILE_OPTIONS -DHIP_KERNEL_API=
    OFFLOAD_ARCHS gfx11-generic)
  set_target_properties(hipep_q40_prepack PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_compile_options(hipep_q40_prepack PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O2>)
  target_sources(hipep_backend PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../Q40Binding.cpp")
  target_include_directories(hipep_backend PRIVATE
    "${_q40_root}/lib/Runtime/Kernels/include")
  target_compile_features(hipep_backend PRIVATE cxx_std_17)
  target_compile_definitions(hipep_backend PRIVATE HIPEP_Q40_BUILD)
  target_link_libraries(hipep_backend PRIVATE hipep_q40_prepack custom_kernels_gfx11-generic)
  return()
endif()

hip_add_library(hipep_q40 SHARED
  "${_q40_root}/lib/Runtime/Kernels/hip/matmul_nbits_prepack_kernel.hip"
  INCLUDE_DIRECTORIES "${_q40_root}/lib/Runtime/Kernels/include"
  COMPILE_OPTIONS -DHIP_KERNEL_API=
  OFFLOAD_ARCHS gfx11-generic)
target_compile_options(hipep_q40 PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O2>)
target_sources(hipep_q40 PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../Q40Binding.cpp")
target_include_directories(hipep_q40 PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/../include"
  "${_q40_root}/lib/Runtime/Kernels/include")
target_compile_features(hipep_q40 PRIVATE cxx_std_17)
target_compile_definitions(hipep_q40 PRIVATE HIPEP_Q40_BUILD)
target_link_libraries(hipep_q40 PRIVATE custom_kernels_gfx11-generic hip::host)
set_target_properties(hipep_q40 PROPERTIES CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON INSTALL_RPATH "$ORIGIN")
if(NOT WIN32)
  target_link_options(hipep_q40 PRIVATE
    "LINKER:--version-script=${CMAKE_CURRENT_LIST_DIR}/exports.map")
  set_property(TARGET hipep_q40 APPEND PROPERTY LINK_DEPENDS
    "${CMAKE_CURRENT_LIST_DIR}/exports.map")
endif()
install(TARGETS hipep_q40 RUNTIME DESTINATION bin LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib)
install(FILES "${CMAKE_CURRENT_LIST_DIR}/../include/hipep_backend.h"
  DESTINATION include)
install(FILES hipep_q40Config.cmake DESTINATION lib/cmake/hipep_q40)
