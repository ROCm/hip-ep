##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##
cmake_minimum_required(VERSION 3.18)
project(hipep_q40_tests LANGUAGES CXX)
get_filename_component(_root "${CMAKE_CURRENT_LIST_DIR}/../../../.." ABSOLUTE)
option(HIPEP_Q40_HOST_TESTS_ONLY "Build without a HIP device or SDK" OFF)
if(HIPEP_Q40_HOST_TESTS_ONLY)
  find_package(Threads REQUIRED)
  enable_testing()
  add_executable(test-q40-cache cpu_cache_test.cpp ../../Q40Cache.cpp)
  target_compile_features(test-q40-cache PRIVATE cxx_std_17)
  target_include_directories(test-q40-cache PRIVATE
    mock ../.. "${_root}/include" "${_root}/lib/Runtime/Kernels/include")
  target_link_libraries(test-q40-cache PRIVATE Threads::Threads)
  # This executable uses assert checks even in a Release build.
  if(MSVC)
    target_compile_options(test-q40-cache PRIVATE /UNDEBUG)
  else()
    target_compile_options(test-q40-cache PRIVATE -UNDEBUG)
  endif()
  add_test(NAME Q40CacheState COMMAND test-q40-cache)

  # Q8_0 / Q4_K block code (matmul_nbits_ggml_formats.h) under an emulation of
  # the converters' and the affine consumer's indexing, against the GGML
  # equations. Point HIPEP_GGML_REFERENCE_DIR at a llama.cpp checkout to also
  # link its ggml-quants.c dequantizers; otherwise a transcription is used.
  set(HIPEP_GGML_REFERENCE_DIR "" CACHE PATH "llama.cpp source root (optional)")
  add_executable(test-prepared-format-reference
    prepared_format_reference_test.cpp)
  target_compile_features(test-prepared-format-reference PRIVATE cxx_std_17)
  target_include_directories(test-prepared-format-reference PRIVATE
    "${_root}/lib/Runtime/Kernels/hip")
  target_link_libraries(test-prepared-format-reference PRIVATE Threads::Threads)
  if(HIPEP_GGML_REFERENCE_DIR)
    enable_language(C)
    add_library(hipep_ggml_reference STATIC
      "${HIPEP_GGML_REFERENCE_DIR}/ggml/src/ggml-quants.c")
    target_include_directories(hipep_ggml_reference PRIVATE
      "${HIPEP_GGML_REFERENCE_DIR}/ggml/include"
      "${HIPEP_GGML_REFERENCE_DIR}/ggml/src")
    target_link_libraries(test-prepared-format-reference PRIVATE
      hipep_ggml_reference)
    target_compile_definitions(test-prepared-format-reference PRIVATE
      HIPEP_HAVE_GGML_REFERENCE)
    if(NOT MSVC)
      target_link_libraries(test-prepared-format-reference PRIVATE m)
    endif()
  endif()
  add_test(NAME PreparedFormatReference
    COMMAND test-prepared-format-reference)
else()
  find_package(hip CONFIG REQUIRED)
  find_package(hipep_backend CONFIG REQUIRED)
  add_executable(test-hipep-q40 backend_q40_test.cpp)
  target_compile_features(test-hipep-q40 PRIVATE cxx_std_17)
  target_include_directories(test-hipep-q40 PRIVATE
    "${_root}/lib/Runtime/Kernels/unit_test/common")
  target_link_libraries(test-hipep-q40 PRIVATE
    hipep_backend::hipep_backend hip::host)
  add_executable(test-hipep-prepared-formats backend_prepared_formats_test.cpp)
  target_compile_features(test-hipep-prepared-formats PRIVATE cxx_std_17)
  target_include_directories(test-hipep-prepared-formats PRIVATE
    "${_root}/lib/Runtime/Kernels/unit_test/common")
  target_link_libraries(test-hipep-prepared-formats PRIVATE
    hipep_backend::hipep_backend hip::host)
endif()
