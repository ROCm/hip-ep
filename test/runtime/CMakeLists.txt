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

add_executable(test-qmoe-lcnu test_qmoe_lcnu.cpp)
target_compile_features(test-qmoe-lcnu PRIVATE cxx_std_17)
target_include_directories(test-qmoe-lcnu PRIVATE ${CMAKE_SOURCE_DIR}/lib/Runtime/real)
add_test(NAME QMoELcnuUnitTest COMMAND test-qmoe-lcnu)
set_target_properties(test-qmoe-lcnu PROPERTIES FOLDER "runtime-tests")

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

# Live-GPU test for the batched state-window slot promotion launcher. Unlike
# the package kernel-unit-test harness (Windows-only today), this small test is
# also built on Linux so the HIP EP package used by OGA can be validated in
# place. One executable is linked to each configured per-arch kernel library.
if(HIPDNN_EP_LINK_HIP_HOST AND TARGET hip::host)
  foreach(_arch IN LISTS HIP_ARCHITECTURES)
    if(TARGET custom_kernels_${_arch})
      set(_state_slot_test test-state-slot-copy-${_arch})
      add_executable(${_state_slot_test} test_state_slot_copy.cpp)
      target_compile_features(${_state_slot_test} PRIVATE cxx_std_17)
      target_include_directories(${_state_slot_test} PRIVATE
        ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/include)
      target_link_libraries(${_state_slot_test} PRIVATE
        custom_kernels_${_arch}
        hip::host)
      add_test(NAME StateSlotCopy_${_arch}
        COMMAND ${_state_slot_test})
      set_tests_properties(StateSlotCopy_${_arch} PROPERTIES
        LABELS "gpu;kernel-ut;${_arch}")
      set_target_properties(${_state_slot_test} PROPERTIES
        FOLDER "runtime-tests")
    endif()
  endforeach()
endif()

# ELF-only. Require DF_1_NODELETE, plugin entry points, and the device API
# when the provider is linked to HIP.
# See test_hipgpu_elf_contract.cpp.
if(UNIX AND NOT APPLE AND TARGET ${morphizen_CORE_DYNAMIC_UNIQUE_ID})
  add_executable(test-hipgpu-elf-contract test_hipgpu_elf_contract.cpp)
  target_compile_features(test-hipgpu-elf-contract PRIVATE cxx_std_17)
  if(HIPDNN_EP_LINK_HIP_HOST)
    target_compile_definitions(test-hipgpu-elf-contract PRIVATE
      HIPDNN_EP_EXPECT_DEVICE_API=1)
  endif()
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
foreach(_op IN ITEMS paged_attention floor)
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
add_test(NAME FloorRuntimeUnitTest COMMAND test-floor-runtime)

# The K-quant, Q8_1 and token-major GQA custom kernels, on a GPU.
if(HIPDNN_EP_BUILD_GGML AND NOT BUILD_MOCK_RUNTIME)
  add_subdirectory(custom_kernels)
endif()
