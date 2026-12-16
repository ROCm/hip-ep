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

# The vendor-off hipBLASLt shim, compiled against the official headers (the
# SDK's, or the pinned header-only copy). It links no HIP or hipBLASLt library,
# so it runs without a GPU.
if(NOT BUILD_MOCK_RUNTIME AND HIPDNN_EP_DISABLE_VENDOR_BLAS)
    include(${CMAKE_SOURCE_DIR}/cmake/VendorBlasHeaders.cmake)
    hip_ep_resolve_vendor_blas_headers(_blas_test_includes _blas_test_headers)
    if(MSVC)
        # hipblaslt-ext.hpp uses GNU packed attributes, which cl.exe rejects.
        # Build this small test with the runtime's clang in cl mode instead;
        # the compiler used for the other host targets is unchanged.
        if(TARGET clang)
            set(_blas_test_clang clang)
        else()
            find_program(_blas_test_clang NAMES clang clang-cl
                HINTS ${LLVM_TOOLS_BINARY_DIR} ${LLVM_BINARY_DIR}/bin REQUIRED)
        endif()
        set(_blas_test_dir "${CMAKE_CURRENT_BINARY_DIR}/vendor-blas-stub/$<CONFIG>")
        set(_blas_test_exe "${_blas_test_dir}/test-vendor-blas-stub.exe")
        set(_blas_test_crt "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
        if(CMAKE_MSVC_RUNTIME_LIBRARY)
            set(_blas_test_crt "${CMAKE_MSVC_RUNTIME_LIBRARY}")
        endif()
        add_custom_command(OUTPUT "${_blas_test_exe}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${_blas_test_dir}"
            COMMAND ${_blas_test_clang} --driver-mode=cl /nologo /std:c++17 /EHsc
                $<$<CONFIG:Debug>:/Od> $<$<NOT:$<CONFIG:Debug>>:/O2>
                $<$<NOT:$<CONFIG:Debug>>:/DNDEBUG>
                $<$<STREQUAL:${_blas_test_crt},MultiThreaded>:/MT>
                $<$<STREQUAL:${_blas_test_crt},MultiThreadedDebug>:/MTd>
                $<$<STREQUAL:${_blas_test_crt},MultiThreadedDLL>:/MD>
                $<$<STREQUAL:${_blas_test_crt},MultiThreadedDebugDLL>:/MDd>
                /DHIPDNN_EP_DISABLE_VENDOR_BLAS /DHIPBLASLT_STATIC_DEFINE
                /D__HIP_PLATFORM_AMD__
                "/I${_blas_test_includes}" "/I${THEROCK_DIST}/include"
                "${CMAKE_CURRENT_SOURCE_DIR}/test_vendor_blas_stub.cpp"
                "${CMAKE_SOURCE_DIR}/lib/Runtime/real/vendor_blas_stub.cpp"
                "/Fo${_blas_test_dir}/" "/Fe${_blas_test_exe}"
            DEPENDS test_vendor_blas_stub.cpp
                ${CMAKE_SOURCE_DIR}/lib/Runtime/real/vendor_blas_stub.cpp
                ${_blas_test_headers} ${_blas_test_clang}
            BYPRODUCTS "${_blas_test_dir}/test_vendor_blas_stub.obj"
                "${_blas_test_dir}/vendor_blas_stub.obj"
            COMMENT "Building GPU-free vendor BLAS shim test with runtime Clang"
            VERBATIM COMMAND_EXPAND_LISTS)
        add_custom_target(test-vendor-blas-stub ALL DEPENDS "${_blas_test_exe}")
        add_test(NAME VendorBlasStubUnitTest COMMAND "${_blas_test_exe}")
    else()
        add_executable(test-vendor-blas-stub
            test_vendor_blas_stub.cpp
            ${CMAKE_SOURCE_DIR}/lib/Runtime/real/vendor_blas_stub.cpp
        )
        target_compile_features(test-vendor-blas-stub PRIVATE cxx_std_17)
        target_compile_definitions(test-vendor-blas-stub PRIVATE
            HIPDNN_EP_DISABLE_VENDOR_BLAS HIPBLASLT_STATIC_DEFINE __HIP_PLATFORM_AMD__)
        target_include_directories(test-vendor-blas-stub PRIVATE
            ${_blas_test_includes} ${THEROCK_DIST}/include)
        add_test(NAME VendorBlasStubUnitTest COMMAND test-vendor-blas-stub)
    endif()
    set_target_properties(test-vendor-blas-stub PROPERTIES FOLDER "runtime-tests")
endif()

# The K-quant, Q8_1 and token-major GQA custom kernels, on a GPU.
if(HIPDNN_EP_BUILD_GGML AND NOT BUILD_MOCK_RUNTIME)
  add_subdirectory(custom_kernels)
endif()
