##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##
cmake_minimum_required(VERSION 3.18)
project(hipep_q40_ggml_test LANGUAGES CXX)
find_package(hip REQUIRED)
find_package(hipep_backend CONFIG REQUIRED)
find_package(hipep_q40 CONFIG QUIET)
find_package(ggml CONFIG REQUIRED)
if(NOT hipep_backend_Q40_SEPARATED AND NOT TARGET hipep_q40::hipep_q40)
  message(FATAL_ERROR "The selected SDK does not provide Q4_0 preparation")
endif()
set(HIPEP_Q40_LLAMA_SOURCE "" CACHE PATH "Matching llama.cpp checkout")
get_filename_component(_q40_root "${CMAKE_CURRENT_LIST_DIR}/../../../.." ABSOLUTE)
if(NOT HIPEP_Q40_LLAMA_SOURCE)
  message(FATAL_ERROR "HIPEP_Q40_LLAMA_SOURCE must match the installed GGML build")
endif()
add_executable(test-hipep-q40 ggml_binding_test.cpp)
target_compile_features(test-hipep-q40 PRIVATE cxx_std_17)
target_include_directories(test-hipep-q40 PRIVATE
  "${HIPEP_Q40_LLAMA_SOURCE}/ggml/include"
  "${HIPEP_Q40_LLAMA_SOURCE}/ggml/src"
  "${HIPEP_Q40_LLAMA_SOURCE}/ggml/src/ggml-cuda/hipep"
  "${_q40_root}/lib/Runtime/Kernels/unit_test/common")
target_link_libraries(test-hipep-q40 PRIVATE hipep_backend::hipep_backend
  ggml::ggml ggml::ggml-hip hip::host)
if(TARGET hipep_q40::hipep_q40)
  target_link_libraries(test-hipep-q40 PRIVATE hipep_q40::hipep_q40)
endif()
