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

# Native ledger and reclaim registry tests. Both compile without HIP.
find_package(Threads REQUIRED)
add_executable(test-residency-budget
    test_residency_budget.cpp
    ${CMAKE_SOURCE_DIR}/lib/Runtime/residency_budget.cpp
    ${CMAKE_SOURCE_DIR}/lib/Runtime/qmoe_cache_registry.cpp
)
target_compile_features(test-residency-budget PRIVATE cxx_std_17)
target_include_directories(test-residency-budget PRIVATE
    ${CMAKE_SOURCE_DIR}/lib/Runtime
    ${CMAKE_SOURCE_DIR}/include
)
target_compile_definitions(test-residency-budget PRIVATE HIPDNN_EP_RT_NO_EXPORT)
target_link_libraries(test-residency-budget PRIVATE Threads::Threads)
add_test(NAME ResidencyBudgetUnitTest COMMAND test-residency-budget)
set_target_properties(test-residency-budget PROPERTIES FOLDER "runtime-tests")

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

# The fixture is built in-process and exercises the real versioned loader.
add_executable(test-gqa-autotune-v2
    test_gqa_autotune_v2.cpp
    ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/hip/autotune/gqa/gqa_autotune.cpp)
target_compile_features(test-gqa-autotune-v2 PRIVATE cxx_std_17)
target_compile_definitions(test-gqa-autotune-v2 PRIVATE HIPDNN_EP_GQA_AUTOTUNE_GPU_FREE=1)
target_include_directories(test-gqa-autotune-v2 PRIVATE
    ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/hip/autotune/gqa)
target_link_libraries(test-gqa-autotune-v2 PRIVATE HipSchemasLib)
add_test(NAME GqaAutotuneV2UnitTest COMMAND test-gqa-autotune-v2)
set_target_properties(test-gqa-autotune-v2 PROPERTIES FOLDER "runtime-tests")

# wrap_gemm's offline hipBLASLt LUT, GPU-free like the GQA test: the resolver
# that ships in custom_kernels_<arch> (hipblaslt_gemm_lut.cpp), linked with a
# kHipblasltGemmLutBlobs[] registry of every committed lut/<arch>.fb, generated
# with pure CMake (file(READ ... HEX)). GEMM_LUT_FB_COUNT lets the test check
# that every table loads; a tree without tables expects none.
set(_gemm_lut_test_dir
    ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/hip/autotune/hipblaslt_gemm)
file(GLOB _gemm_lut_test_fbs CONFIGURE_DEPENDS ${_gemm_lut_test_dir}/lut/*.fb)
list(SORT _gemm_lut_test_fbs)
set(_gemm_lut_test_arrays "")
set(_gemm_lut_test_ptrs "")
set(_gemm_lut_test_sizes "")
set(_gemm_lut_test_count 0)
foreach(_fb IN LISTS _gemm_lut_test_fbs)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_fb})
    file(READ ${_fb} _hex HEX)
    string(LENGTH "${_hex}" _len)
    math(EXPR _n "${_len} / 2")
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _body "${_hex}")
    string(APPEND _gemm_lut_test_arrays
        "static const unsigned char _blob${_gemm_lut_test_count}[] = {${_body}};\n")
    string(APPEND _gemm_lut_test_ptrs "_blob${_gemm_lut_test_count}, ")
    string(APPEND _gemm_lut_test_sizes "${_n}, ")
    math(EXPR _gemm_lut_test_count "${_gemm_lut_test_count} + 1")
endforeach()
if(_gemm_lut_test_count EQUAL 0)
    set(_gemm_lut_test_ptrs "nullptr")
    set(_gemm_lut_test_sizes "0")
endif()
set(_gemm_lut_test_cpp ${CMAKE_CURRENT_BINARY_DIR}/hipblaslt_gemm_lut_data_test.cpp)
file(WRITE ${_gemm_lut_test_cpp}
"// Auto-generated from lut/*.fb by test/runtime/CMakeLists.txt; do not edit, do not commit.\n"
"#include <cstddef>\n"
"${_gemm_lut_test_arrays}"
"extern \"C\" const unsigned char* const kHipblasltGemmLutBlobs[] = { ${_gemm_lut_test_ptrs} };\n"
"extern \"C\" const size_t kHipblasltGemmLutBlobSizes[] = { ${_gemm_lut_test_sizes} };\n"
"extern \"C\" const size_t kHipblasltGemmLutBlobCount = ${_gemm_lut_test_count};\n")

add_executable(test-gemm-lut
    test_gemm_lut.cpp
    ${_gemm_lut_test_dir}/hipblaslt_gemm_lut.cpp
    ${_gemm_lut_test_cpp}
)
target_compile_features(test-gemm-lut PRIVATE cxx_std_17)
target_compile_definitions(test-gemm-lut PRIVATE
    GEMM_LUT_FB_COUNT=${_gemm_lut_test_count})
target_include_directories(test-gemm-lut PRIVATE
    ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/include
)
target_link_libraries(test-gemm-lut PRIVATE HipSchemasLib)
add_test(NAME GemmLutUnitTest COMMAND test-gemm-lut)
set_target_properties(test-gemm-lut PROPERTIES FOLDER "runtime-tests")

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

# The ggml path's autotune resolvers (hip_token_major_gqa's kernel choice,
# K-quant MMQ's tile width) on their real gfx1151 tables, GPU-free, as
# GqaAutotuneUnitTest: the arch comes from the environment.
if(HIPDNN_EP_BUILD_GGML)
  function(_ggml_autotune_test name test_name dir stem sym arch_variable)
    if(NOT EXISTS "${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/hip/autotune/${dir}/${stem}.cpp")
      return()
    endif()
    set(_fb ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/hip/autotune/${dir}/lut/gfx1151.fb)
    set(_cpp ${CMAKE_CURRENT_BINARY_DIR}/${stem}_lut_data_test.cpp)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_fb})
    file(READ ${_fb} _hex HEX)
    string(LENGTH "${_hex}" _len)
    math(EXPR _n "${_len} / 2")
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _body "${_hex}")
    file(WRITE ${_cpp}
"// Auto-generated from gfx1151.fb by test/runtime/CMakeLists.txt; do not edit, do not commit.\n"
"#include <cstddef>\n"
"static const unsigned char _blob[] = {${_body}};\n"
"extern \"C\" const unsigned char* const ${sym}Blobs[] = { _blob };\n"
"extern \"C\" const size_t ${sym}BlobSizes[] = { ${_n} };\n"
"extern \"C\" const size_t ${sym}BlobCount = 1;\n")
    add_executable(test-${name}
        test_${stem}.cpp
        ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/hip/autotune/${dir}/${stem}.cpp
        ${_cpp})
    target_compile_features(test-${name} PRIVATE cxx_std_17)
    target_compile_definitions(test-${name} PRIVATE
        HIPDNN_EP_AUTOTUNE_GPU_FREE=1)
    target_include_directories(test-${name} PRIVATE
        ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/hip/autotune/${dir})
    target_link_libraries(test-${name} PRIVATE HipSchemasLib)
    add_test(NAME ${test_name} COMMAND test-${name})
    set_tests_properties(${test_name} PROPERTIES
        ENVIRONMENT "${arch_variable}=gfx1151")
    set_target_properties(test-${name} PROPERTIES FOLDER "runtime-tests")
  endfunction()
  _ggml_autotune_test(token-major-gqa-autotune TokenMajorGqaAutotuneUnitTest
      token_major_gqa token_major_gqa_autotune kTokenMajorGqaLut
      HIPDNN_EP_TOKEN_MAJOR_GQA_ARCH)
  _ggml_autotune_test(kquant-mmq-autotune KquantMmqAutotuneUnitTest kquant_mmq
      kquant_mmq_autotune kKquantMmqLut HIPDNN_EP_KQUANT_MMQ_ARCH)
  _ggml_autotune_test(kquant-mmvq-autotune KquantMmvqAutotuneUnitTest
      kquant_mmvq kquant_mmvq_autotune kKquantMmvqLut
      HIPDNN_EP_KQUANT_MMVQ_ARCH)
endif()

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

# Header-only Sparse Page capacity/config contracts need no GPU or HIP SDK.
add_executable(test-sparse-paged-attention-config test_sparse_paged_attention_config.cpp)
target_compile_features(test-sparse-paged-attention-config PRIVATE cxx_std_17)
target_include_directories(test-sparse-paged-attention-config PRIVATE
    ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/include)
add_test(NAME SparsePagedAttentionConfigUnitTest COMMAND test-sparse-paged-attention-config)
set_target_properties(test-sparse-paged-attention-config PROPERTIES FOLDER "runtime-tests")

# The KV mirror (lib/Runtime/real/kv_mirror.cpp) against CPU stand-ins for the
# HIP calls it makes, defined by the test; kv_mirror_hip/ stands in for
# <hip/hip_runtime.h> and <hipblaslt/hipblaslt.h>.
add_executable(test-kv-mirror
    test_kv_mirror.cpp
    ${CMAKE_SOURCE_DIR}/lib/Runtime/real/kv_mirror.cpp)
target_compile_features(test-kv-mirror PRIVATE cxx_std_17)
target_include_directories(test-kv-mirror BEFORE PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/kv_mirror_hip
    ${CMAKE_SOURCE_DIR}/lib/Runtime/mock
    ${CMAKE_SOURCE_DIR}/lib/Runtime
    ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/include
    ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(test-kv-mirror PRIVATE Threads::Threads)
add_test(NAME KvMirrorRuntimeUnitTest COMMAND test-kv-mirror)
set_target_properties(test-kv-mirror PROPERTIES FOLDER "runtime-tests")

# wrap_linear_attention against CPU stand-ins for its kernels and the KV mirror
# hook: every path publishes the finished recurrent state exactly once.
add_executable(test-linear-attention-runtime
    test_linear_attention_runtime.cpp
    ${CMAKE_SOURCE_DIR}/lib/Runtime/real/linear_attention.cpp)
target_compile_features(test-linear-attention-runtime PRIVATE cxx_std_17)
target_compile_definitions(test-linear-attention-runtime PRIVATE HIPDNN_EP_RT_NO_EXPORT)
target_include_directories(test-linear-attention-runtime BEFORE PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/kv_mirror_hip
    ${CMAKE_SOURCE_DIR}/lib/Runtime/mock
    ${CMAKE_SOURCE_DIR}/lib/Runtime
    ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/include
    ${CMAKE_SOURCE_DIR}/include)
add_test(NAME LinearAttentionRuntimeUnitTest COMMAND test-linear-attention-runtime)
set_target_properties(test-linear-attention-runtime PROPERTIES FOLDER "runtime-tests")

# The fp32 Winograd wrapper (lib/Runtime/real/winograd_conv.cpp) the same way.
add_executable(test-winograd-conv-runtime
    test_winograd_conv_runtime.cpp
    ${CMAKE_SOURCE_DIR}/lib/Runtime/real/winograd_conv.cpp)
target_compile_features(test-winograd-conv-runtime PRIVATE cxx_std_17)
target_compile_definitions(test-winograd-conv-runtime PRIVATE HIPDNN_EP_RT_NO_EXPORT)
target_include_directories(test-winograd-conv-runtime BEFORE PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/kv_mirror_hip
    ${CMAKE_SOURCE_DIR}/lib/Runtime/mock
    ${CMAKE_SOURCE_DIR}/lib/Runtime
    ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/include
    ${CMAKE_SOURCE_DIR}/include)
add_test(NAME WinogradConvRuntimeUnitTest COMMAND test-winograd-conv-runtime)
set_target_properties(test-winograd-conv-runtime PROPERTIES FOLDER "runtime-tests")

# The K-quant, Q8_1 and token-major GQA custom kernels, on a GPU.
if(HIPDNN_EP_BUILD_GGML AND NOT BUILD_MOCK_RUNTIME)
  add_subdirectory(custom_kernels)
endif()
