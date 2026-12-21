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

# Cache ownership and ordering are checked without a HIP device.
set(_q40_tests "${PROJECT_SOURCE_DIR}/lib/HipepBackend/q40/tests")
find_package(Threads REQUIRED)
add_executable(test-q40-cache
  "${_q40_tests}/cpu_cache_test.cpp"
  "${PROJECT_SOURCE_DIR}/lib/HipepBackend/Q40Cache.cpp")
target_compile_features(test-q40-cache PRIVATE cxx_std_17)
target_include_directories(test-q40-cache PRIVATE
  "${_q40_tests}/mock"
  "${PROJECT_SOURCE_DIR}/lib/HipepBackend"
  "${PROJECT_SOURCE_DIR}/include"
  "${PROJECT_SOURCE_DIR}/lib/Runtime/Kernels/include")
target_link_libraries(test-q40-cache PRIVATE Threads::Threads)
if(MSVC)
  target_compile_options(test-q40-cache PRIVATE /UNDEBUG)
else()
  target_compile_options(test-q40-cache PRIVATE -UNDEBUG)
endif()
add_test(NAME Q40CacheState COMMAND test-q40-cache)
