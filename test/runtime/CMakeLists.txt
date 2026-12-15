##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

#=============================================================================
# Runtime unit tests (GPU-free)
#=============================================================================
# Compiles individual runtime translation units natively against the MOCK
# runtime types and exercises them without a GPU. Registered with CTest.

message(STATUS "Configuring runtime unit tests")

# Native execution of the production runtime bitcode with targeted HIP fault
# injection. Linux interposition is deliberate; this opt-in test needs a GPU.
if(BUILD_HIP_KERNEL_UNIT_TESTS AND NOT BUILD_MOCK_RUNTIME
   AND NOT HIPDNN_EP_DISABLE_VENDOR_BLAS AND UNIX AND NOT APPLE)
  find_package(hipblaslt REQUIRED)
  if(TARGET clang)
    set(_runtime_error_clang $<TARGET_FILE:clang>)
  else()
    find_program(_runtime_error_clang NAMES clang
      HINTS ${LLVM_TOOLS_BINARY_DIR} REQUIRED)
  endif()
  set(_runtime_error_object ${CMAKE_CURRENT_BINARY_DIR}/runtime_errors.o)
  set(_runtime_error_bitcode ${CMAKE_BINARY_DIR}/lib/Runtime/runtime.bc)
  add_custom_command(
    OUTPUT ${_runtime_error_object}
    COMMAND ${_runtime_error_clang} -c -O1 -ffunction-sections -fdata-sections
            ${_runtime_error_bitcode} -o ${_runtime_error_object}
    DEPENDS HipRuntime ${_runtime_error_bitcode}
    VERBATIM)
  set_source_files_properties(${_runtime_error_object}
    PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  add_executable(test-runtime-errors test_runtime_errors.cpp ${_runtime_error_object})
  target_compile_features(test-runtime-errors PRIVATE cxx_std_17)
  target_compile_definitions(test-runtime-errors PRIVATE
    HIPDNN_EP_RT_NO_EXPORT)
  target_include_directories(test-runtime-errors PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/lib/Runtime
    ${CMAKE_SOURCE_DIR}/lib/Runtime/real)
  target_link_libraries(test-runtime-errors PRIVATE
    hip::host roc::hipblaslt hipdnn-ep-tls ${CMAKE_DL_LIBS})
  list(GET HIP_ARCHITECTURES 0 _runtime_error_arch)
  target_link_libraries(test-runtime-errors PRIVATE custom_kernels_${_runtime_error_arch})
  target_link_options(test-runtime-errors PRIVATE -Wl,--gc-sections)
  add_test(NAME RuntimeErrorPropagation COMMAND test-runtime-errors)
  set_tests_properties(RuntimeErrorPropagation PROPERTIES
    LABELS "gpu" TIMEOUT 60
    ENVIRONMENT "HIPDNN_EP_MATMUL_DP4A=0;HIPDNN_EP_AUTOTUNE=0;HIPDNN_EP_PERF=0")
endif()

# Compiles output_allocator.cpp natively (the same source that also becomes
# runtime bitcode) so the allocator contract is tested directly.
add_executable(test-output-allocator
    test_output_allocator.cpp
    ${CMAKE_SOURCE_DIR}/lib/Runtime/output_allocator.cpp
)

target_compile_features(test-output-allocator PRIVATE cxx_std_17)

# lib/Runtime  -> hipdnn_ep_runtime.h, runtime_state_internal.h, hipdnn_ep_errors.h
# lib/Runtime/mock -> runtime_types.h resolves to the GPU-free mock typedefs
#   (void* handles), so nothing here needs the HIP/hipBLASLt SDK.
target_include_directories(test-output-allocator PRIVATE
    ${CMAKE_SOURCE_DIR}/lib/Runtime
    ${CMAKE_SOURCE_DIR}/lib/Runtime/mock
)

# Drop __declspec(dllexport) on the setter for this native build: the test does
# not need to export it, and the exported decl/def is only required for the
# bitcode path. Without this, MSVC errors C2375 on the decl/def linkage mismatch.
target_compile_definitions(test-output-allocator PRIVATE HIPDNN_EP_RT_NO_EXPORT)

add_test(NAME OutputAllocatorUnitTest COMMAND test-output-allocator)

set_target_properties(test-output-allocator PROPERTIES FOLDER "runtime-tests")

# Header-only offset allocator behind the session transient arena.
add_executable(test-transient-arena test_transient_arena.cpp)
target_compile_features(test-transient-arena PRIVATE cxx_std_17)
target_include_directories(test-transient-arena PRIVATE
    ${CMAKE_SOURCE_DIR}/lib/Runtime
)
add_test(NAME TransientArenaUnitTest COMMAND test-transient-arena)
set_target_properties(test-transient-arena PROPERTIES FOLDER "runtime-tests")
add_executable(test-device-scratch
    test_device_scratch.cpp
    ${CMAKE_SOURCE_DIR}/lib/Runtime/device_scratch.cpp
)
target_compile_features(test-device-scratch PRIVATE cxx_std_17)
target_compile_definitions(test-device-scratch PRIVATE
    HIPDNN_EP_RT_NO_EXPORT
    HIPDNN_EP_REAL_RUNTIME
)
target_include_directories(test-device-scratch PRIVATE
    ${CMAKE_SOURCE_DIR}/lib/Runtime
    ${CMAKE_SOURCE_DIR}/lib/Runtime/mock
    ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/include
)
add_test(NAME DeviceScratchUnitTest COMMAND test-device-scratch)
set_target_properties(test-device-scratch PROPERTIES FOLDER "runtime-tests")

# GQA offline autotune tests are GPU-free: they link the real embedded table
# (lut/gfx1151.fb) and drive the same resolver that ships in
# custom_kernels_<arch>, through the exported extern "C" shims. The resolver's
# GPU-free build reads the arch from HIPDNN_EP_GQA_ARCH (set on the test), so no
# device is needed. The linkable kGqaLutBlobs[] registry is generated from the .fb with
# pure CMake (file(READ ... HEX)), mirroring how custom_kernels embeds it -- no
# Python, no committed generated source.
set(_gqa_test_lut_fb
    ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/hip/autotune/gqa/lut/gfx1151.fb)
set(_gqa_test_lut_cpp ${CMAKE_CURRENT_BINARY_DIR}/gqa_lut_data_test.cpp)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_gqa_test_lut_fb})
file(READ ${_gqa_test_lut_fb} _gqa_test_hex HEX)
string(LENGTH "${_gqa_test_hex}" _gqa_test_len)
math(EXPR _gqa_test_n "${_gqa_test_len} / 2")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _gqa_test_body "${_gqa_test_hex}")
file(WRITE ${_gqa_test_lut_cpp}
"// Auto-generated from gfx1151.fb by test/runtime/CMakeLists.txt; do not edit, do not commit.\n"
"#include <cstddef>\n"
"static const unsigned char _blob[] = {${_gqa_test_body}};\n"
"extern \"C\" const unsigned char* const kGqaLutBlobs[] = { _blob };\n"
"extern \"C\" const size_t kGqaLutBlobSizes[] = { ${_gqa_test_n} };\n"
"extern \"C\" const size_t kGqaLutBlobCount = 1;\n")

add_executable(test-gqa-autotune
    test_gqa_autotune.cpp
    ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/hip/autotune/gqa/gqa_autotune.cpp
    ${_gqa_test_lut_cpp}
)

target_compile_features(test-gqa-autotune PRIVATE cxx_std_17)
target_compile_definitions(test-gqa-autotune PRIVATE
    HIPDNN_EP_GQA_AUTOTUNE_GPU_FREE=1
)
target_include_directories(test-gqa-autotune PRIVATE
    ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/hip/autotune/gqa
)
target_link_libraries(test-gqa-autotune PRIVATE HipSchemasLib)

add_test(NAME GqaAutotuneUnitTest COMMAND test-gqa-autotune)
set_tests_properties(GqaAutotuneUnitTest PROPERTIES
    ENVIRONMENT "HIPDNN_EP_GQA_ARCH=gfx1151")
set_target_properties(test-gqa-autotune PROPERTIES FOLDER "runtime-tests")

# ELF-only. Require DF_1_NODELETE and the two plugin entry points.
# See test_hipgpu_elf_contract.cpp.
if(UNIX AND NOT APPLE AND TARGET ${morphizen_CORE_DYNAMIC_UNIQUE_ID})
  add_executable(test-hipgpu-elf-contract test_hipgpu_elf_contract.cpp)
  target_compile_features(test-hipgpu-elf-contract PRIVATE cxx_std_17)
  target_link_libraries(test-hipgpu-elf-contract PRIVATE ${CMAKE_DL_LIBS})
  add_test(NAME HipGpuElfContract
    COMMAND test-hipgpu-elf-contract $<TARGET_FILE:${morphizen_CORE_DYNAMIC_UNIQUE_ID}>)
  set_tests_properties(HipGpuElfContract PROPERTIES TIMEOUT 60)
  set_target_properties(test-hipgpu-elf-contract PROPERTIES FOLDER "runtime-tests")
endif()

# MatMulNBits LUT row-stride invariants on the real embedded table
# (lut/gfx1151.fb, embedded as above), resolver built GPU-free: the arch comes
# from HIPDNN_EP_MATMUL_NBITS_ARCH instead of the device.
set(_mn_test_lut_fb
    ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/hip/autotune/matmul_nbits/lut/gfx1151.fb)
set(_mn_test_lut_cpp ${CMAKE_CURRENT_BINARY_DIR}/matmul_nbits_lut_data_test.cpp)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_mn_test_lut_fb})
file(READ ${_mn_test_lut_fb} _mn_test_hex HEX)
string(LENGTH "${_mn_test_hex}" _mn_test_len)
math(EXPR _mn_test_n "${_mn_test_len} / 2")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _mn_test_body "${_mn_test_hex}")
file(WRITE ${_mn_test_lut_cpp}
"// Auto-generated from gfx1151.fb by test/runtime/CMakeLists.txt; do not edit, do not commit.\n"
"#include <cstddef>\n"
"static const unsigned char _blob[] = {${_mn_test_body}};\n"
"extern \"C\" const unsigned char* const kMatmulNbitsLutBlobs[] = { _blob };\n"
"extern \"C\" const size_t kMatmulNbitsLutBlobSizes[] = { ${_mn_test_n} };\n"
"extern \"C\" const size_t kMatmulNbitsLutBlobCount = 1;\n")

add_executable(test-matmul-nbits-autotune
    test_matmul_nbits_autotune.cpp
    ${_mn_test_lut_cpp}
)
target_compile_features(test-matmul-nbits-autotune PRIVATE cxx_std_17)
target_compile_definitions(test-matmul-nbits-autotune PRIVATE
    HIPDNN_EP_MATMUL_NBITS_AUTOTUNE_GPU_FREE=1
)
target_include_directories(test-matmul-nbits-autotune PRIVATE
    ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/hip/autotune/matmul_nbits
    ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/include
)
target_link_libraries(test-matmul-nbits-autotune PRIVATE HipSchemasLib)
add_test(NAME MatMulNBitsAutotuneUnitTest COMMAND test-matmul-nbits-autotune)
set_tests_properties(MatMulNBitsAutotuneUnitTest PROPERTIES
    ENVIRONMENT "HIPDNN_EP_MATMUL_NBITS_ARCH=gfx1151")
set_target_properties(test-matmul-nbits-autotune PROPERTIES FOLDER "runtime-tests")

# Host-only tests link real wrappers against counted native/HIP boundaries.
# They test validation and routing, not GPU arithmetic or model execution.
foreach(_op IN ITEMS paged_attention)
  string(REPLACE "_" "-" _target "${_op}")
  add_executable(test-${_target}-runtime
      test_${_op}_runtime.cpp
      ${CMAKE_SOURCE_DIR}/lib/Runtime/real/${_op}.cpp)
  target_compile_features(test-${_target}-runtime PRIVATE cxx_std_17)
  target_compile_definitions(test-${_target}-runtime PRIVATE HIPDNN_EP_RT_NO_EXPORT)
  target_include_directories(test-${_target}-runtime BEFORE PRIVATE
      ${CMAKE_SOURCE_DIR}/lib/Runtime/mock
      ${CMAKE_SOURCE_DIR}/lib/Runtime
      ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/include
      ${CMAKE_SOURCE_DIR}/include)
  set_target_properties(test-${_target}-runtime PROPERTIES FOLDER "runtime-tests")
endforeach()
add_test(NAME PagedAttentionRuntimeUnitTest COMMAND test-paged-attention-runtime)

# The K-quant, Q8_1 and token-major GQA custom kernels, on a GPU.
if(HIPDNN_EP_BUILD_GGML AND NOT BUILD_MOCK_RUNTIME)
  add_subdirectory(custom_kernels)
endif()
