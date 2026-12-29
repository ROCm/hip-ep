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
else()
  find_package(hip CONFIG REQUIRED)
  find_package(hipep_backend CONFIG REQUIRED)
  add_executable(test-hipep-q40 backend_q40_test.cpp)
  target_compile_features(test-hipep-q40 PRIVATE cxx_std_17)
  target_include_directories(test-hipep-q40 PRIVATE
    "${_root}/lib/Runtime/Kernels/unit_test/common")
  target_link_libraries(test-hipep-q40 PRIVATE
    hipep_backend::hipep_backend hip::host)
endif()
