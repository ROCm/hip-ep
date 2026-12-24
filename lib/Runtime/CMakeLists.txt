##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# HipDnnEpRuntime - Runtime library for ONNX HIP DNN Execution Provider
# Provides HIP/hipBLASLt wrappers called by generated LLVM IR
#
# This implements a two-stage compilation:
# Stage 1 (Build Time): runtime.cpp → bitcode → embedded in library
# Stage 2 (Model Compilation): Generated MLIR + runtime.bc → optimized DLL

cmake_minimum_required(VERSION 3.18)

# ============================================================================
# STEP 1: Find Required Tools
# ============================================================================

# Python for xxd.py (embeds binary data as C array)
find_package(Python3 COMPONENTS Interpreter)
if(NOT Python3_FOUND)
    # Try just python on Windows
    find_program(PYTHON_EXECUTABLE python)
    if(NOT PYTHON_EXECUTABLE)
        message(FATAL_ERROR "Python not found. Required for xxd.py script.")
    endif()
    set(Python3_EXECUTABLE ${PYTHON_EXECUTABLE})
endif()

message(STATUS "Found Python: ${Python3_EXECUTABLE}")

# Clang REQUIRED for bitcode generation.
# When LLVM is built from source as a subproject the `clang` target exists but
# its .exe is not present at configure time, so find_program cannot see it --
# use the target directly (the bitcode custom commands below then gain a
# build-time dependency on it). Fall back to find_program for the prebuilt /
# installed-LLVM case.
if(TARGET clang)
    set(CLANG_EXECUTABLE clang)
    message(STATUS "Using in-tree clang target for bitcode generation")
else()
    find_program(CLANG_EXECUTABLE NAMES clang clang-cl
        PATHS
            ${LLVM_BINARY_DIR}/bin       # When LLVM built from source
            ${LLVM_TOOLS_BINARY_DIR}     # When LLVM installed via package
    )
endif()

if(NOT CLANG_EXECUTABLE)
    message(FATAL_ERROR
        "Clang compiler not found. Runtime IR merging is REQUIRED.\n"
        "\n"
        "Why Clang is needed:\n"
        "  - Compiles Runtime to LLVM bitcode (.bc) for zero-cost abstraction\n"
        "  - Enables cross-module inlining (generated code + Runtime)\n"
        "  - MSVC and GCC cannot produce compatible LLVM bitcode\n"
        "\n"
        "To fix:\n"
        "  - Install LLVM with Clang: https://releases.llvm.org/\n"
        "  - Or build LLVM from source with -DLLVM_ENABLE_PROJECTS=clang\n"
        "\n"
        "Searched in:\n"
        "  - ${LLVM_BINARY_DIR}/bin\n"
        "  - ${LLVM_TOOLS_BINARY_DIR}\n"
        "  - System PATH\n")
endif()

message(STATUS "Found Clang for bitcode generation: ${CLANG_EXECUTABLE}")

# llvm-link REQUIRED for combining bitcode files. Same in-tree-target-first
# logic as clang above (llvm-link is a standard LLVM tool target).
if(TARGET llvm-link)
    set(LLVM_LINK_EXECUTABLE llvm-link)
    message(STATUS "Using in-tree llvm-link target")
else()
    find_program(LLVM_LINK_EXECUTABLE NAMES llvm-link
        PATHS
            ${LLVM_BINARY_DIR}/bin
            ${LLVM_TOOLS_BINARY_DIR}
    )
endif()

if(NOT LLVM_LINK_EXECUTABLE)
    message(FATAL_ERROR "llvm-link not found (required for combining runtime modules)")
endif()

message(STATUS "Found llvm-link: ${LLVM_LINK_EXECUTABLE}")

# ============================================================================
# STEP 1b: Find morphizen-foundation headers
# ============================================================================

find_path(MORPHIZEN_FOUNDATION_INCLUDE_DIR
    NAMES morphizen-foundation/file_io.hpp
    PATHS ${CMAKE_SOURCE_DIR}/include ${CMAKE_PREFIX_PATH}
    PATH_SUFFIXES include
    NO_DEFAULT_PATH
)
if(NOT MORPHIZEN_FOUNDATION_INCLUDE_DIR)
    message(FATAL_ERROR
        "morphizen-foundation/file_io.hpp not found.\n"
        "Expected in-tree at include/morphizen-foundation/file_io.hpp.")
endif()
message(STATUS "Found morphizen-foundation: ${MORPHIZEN_FOUNDATION_INCLUDE_DIR}")

# ============================================================================
# STEP 2: Determine Runtime Mode (Mock or Real)
# ============================================================================
# BUILD_MOCK_RUNTIME is declared once in the top-level CMakeLists.txt.

if(NOT BUILD_MOCK_RUNTIME)
    # Try to find ROCm components
    # Accept THEROCK_DIST from either CMake variable or environment variable
    if(NOT DEFINED THEROCK_DIST AND DEFINED ENV{THEROCK_DIST})
        set(THEROCK_DIST "$ENV{THEROCK_DIST}")
    endif()

    if(DEFINED THEROCK_DIST)
        message(STATUS "Using TheRock ROCm SDK at: ${THEROCK_DIST}")

        set(ORIGINAL_CMAKE_PREFIX_PATH "${CMAKE_PREFIX_PATH}")
        list(APPEND CMAKE_PREFIX_PATH "${THEROCK_DIST}")
        list(APPEND CMAKE_PREFIX_PATH "${THEROCK_DIST}/lib/cmake")
    endif()

    find_package(hip QUIET)
    if(NOT HIPDNN_EP_DISABLE_VENDOR_BLAS)
        find_package(hipblaslt QUIET)
    endif()

    if(DEFINED THEROCK_DIST)
        set(CMAKE_PREFIX_PATH "${ORIGINAL_CMAKE_PREFIX_PATH}")
    endif()

    # Vendor BLAS/DNN disabled: build the real runtime with only hip (the stubbed
    # wrappers, added in the follow-up change, keep the ABI intact).
    if(HIPDNN_EP_DISABLE_VENDOR_BLAS)
        if(NOT hip_FOUND)
            message(WARNING "HIP not found. Building mock runtime library for testing.")
            message(WARNING "  hip_FOUND=${hip_FOUND}; set THEROCK_DIST to the ROCm SDK path")
            set(BUILD_MOCK_RUNTIME TRUE)
        else()
            message(STATUS "Building REAL runtime with HIP (vendor hipBLASLt DISABLED)")
            message(STATUS "  HIP: ${hip_DIR}")
        endif()
    elseif(NOT hip_FOUND OR NOT hipblaslt_FOUND)
        message(WARNING "ROCm components not found. Building mock runtime library for testing.")
        message(WARNING "  hip_FOUND=${hip_FOUND}, hipblaslt_FOUND=${hipblaslt_FOUND}")
        message(WARNING "  Set THEROCK_DIST environment variable to ROCm SDK path")
        set(BUILD_MOCK_RUNTIME TRUE)
    else()
        message(STATUS "Building REAL runtime with HIP/hipBLASLt")
        message(STATUS "  HIP: ${hip_DIR}")
        message(STATUS "  hipBLASLt: ${hipblaslt_DIR}")
    endif()
else()
    message(STATUS "Building mock runtime (BUILD_MOCK_RUNTIME explicitly set)")
endif()

# ============================================================================
# STEP 2b: wrap_gemm offline LUT (real/gemm_lut/README.md)
# ============================================================================
# real/gemm_lut/lut/<arch>.json -> gemm_lut_tables.inc, the rows gemm_lut.h
# looks up, with pure CMake (string(JSON)) so the build needs no Python and no
# generated source is committed. configure_file(COPYONLY) leaves the file alone
# when the tables did not change. test/runtime's test-gemm-lut includes the
# same file through GEMM_LUT_INC_DIR.
#
# The runtime takes a table only for the hipBLASLt stamp it carries. When the
# real runtime is built against THEROCK_DIST, each table is checked against
# that SDK's stamp here: a table measured with another hipBLASLt still applies
# when the SDK ships the same Tensile library for its arch
# (tensile_library_sha256), and is then emitted with the SDK's stamp;
# otherwise it is stale and the configure warns that it will not apply.
include(${CMAKE_SOURCE_DIR}/cmake/GemmLut.cmake)
set(GEMM_LUT_INC_DIR ${CMAKE_CURRENT_BINARY_DIR}/gemm_lut CACHE INTERNAL
    "Directory of the generated wrap_gemm LUT tables")
file(GLOB _gemm_lut_jsons CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/real/gemm_lut/lut/*.json)
list(SORT _gemm_lut_jsons)
# CONFIGURE_DEPENDS above tracks only the set of files; re-run the configure
# when a table's contents change too.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_gemm_lut_jsons})
set(_gemm_lut_sdk_ver "")
set(_gemm_lut_sdk_rev "")
if(NOT BUILD_MOCK_RUNTIME AND NOT HIPDNN_EP_DISABLE_VENDOR_BLAS AND THEROCK_DIST)
    gemm_lut_sdk_stamp("${THEROCK_DIST}" _gemm_lut_sdk_ver _gemm_lut_sdk_rev)
    if(_gemm_lut_sdk_ver STREQUAL "")
        message(STATUS "wrap_gemm LUT: no hipblaslt-version.h in ${THEROCK_DIST}; "
            "the tables are not checked against the SDK")
    endif()
endif()
# The Windows SDK is the one the tables are measured for (cmake/deps.txt
# therock_windows); Linux pins another TheRock, where no table is expected.
if(WIN32)
    set(_gemm_lut_stale_level WARNING)
else()
    set(_gemm_lut_stale_level STATUS)
endif()
set(_gemm_lut_type_f16 0)
set(_gemm_lut_type_f32 1)
set(_gemm_lut_type_f64 2)
set(_gemm_lut_type_bf16 3)
set(_gemm_lut_rows "")
set(_gemm_lut_tables "")
set(_gemm_lut_count 0)
foreach(_json IN LISTS _gemm_lut_jsons)
    file(READ ${_json} _doc)
    string(JSON _schema GET "${_doc}" schema_version)
    if(NOT _schema EQUAL 1)
        message(FATAL_ERROR "${_json}: schema_version ${_schema}; this build reads 1")
    endif()
    string(JSON _arch GET "${_doc}" gpu_arch)
    string(JSON _ver GET "${_doc}" hipblaslt_version)
    string(JSON _rev GET "${_doc}" hipblaslt_revision)
    string(JSON _cu ERROR_VARIABLE _cu_err GET "${_doc}" cu_count)
    if(_cu_err)
        set(_cu 0)
    elseif(NOT _cu MATCHES "^[0-9]+$")
        message(FATAL_ERROR "${_json}: cu_count '${_cu}'")
    endif()
    string(JSON _n_entries LENGTH "${_doc}" entries)
    if(_n_entries EQUAL 0)
        continue()
    endif()
    if(NOT _gemm_lut_sdk_ver STREQUAL "" AND
       NOT (_ver EQUAL _gemm_lut_sdk_ver AND _rev STREQUAL _gemm_lut_sdk_rev))
        string(JSON _lib_hash ERROR_VARIABLE _lib_hash_err
            GET "${_doc}" tensile_library_sha256)
        if(_lib_hash_err)
            set(_lib_hash "")
        endif()
        string(JSON _sdk_name ERROR_VARIABLE _sdk_name_err GET "${_doc}" sdk)
        if(_sdk_name_err)
            set(_sdk_name "an unrecorded SDK")
        endif()
        gemm_lut_tensile_hash("${THEROCK_DIST}" ${_arch} _sdk_lib_hash)
        if(NOT _lib_hash STREQUAL "" AND _lib_hash STREQUAL _sdk_lib_hash)
            message(STATUS "wrap_gemm LUT ${_arch}: measured with hipBLASLt ${_ver} "
                "${_rev}; THEROCK_DIST has hipBLASLt ${_gemm_lut_sdk_ver} "
                "${_gemm_lut_sdk_rev} with the same ${_arch} Tensile library, "
                "so the table applies to it")
            set(_ver ${_gemm_lut_sdk_ver})
            set(_rev ${_gemm_lut_sdk_rev})
        else()
            if(_lib_hash STREQUAL "")
                set(_why "the table records no tensile_library_sha256")
            elseif(_sdk_lib_hash STREQUAL "")
                set(_why "THEROCK_DIST has no ${_arch} Tensile library")
            else()
                set(_why "its ${_arch} Tensile library differs")
            endif()
            message(${_gemm_lut_stale_level}
                "wrap_gemm LUT ${_arch} is stale: ${_json} was measured with "
                "hipBLASLt ${_ver} ${_rev} (${_sdk_name}), but THEROCK_DIST "
                "(${THEROCK_DIST}) has hipBLASLt ${_gemm_lut_sdk_ver} "
                "${_gemm_lut_sdk_rev} and ${_why}. The table will not apply and "
                "wrap_gemm falls back to its benchmark on ${_arch}; measure it "
                "again (lib/Runtime/real/gemm_lut/README.md, Regenerating).")
        endif()
    endif()
    set(_sym "kGemmLutRows${_gemm_lut_count}")
    string(APPEND _gemm_lut_rows
        "// ${_arch}, cu_count ${_cu}, hipBLASLt ${_ver} ${_rev}\n"
        "static const GemmLutRow ${_sym}[] = {\n")
    math(EXPR _last "${_n_entries} - 1")
    foreach(_i RANGE ${_last})
        string(JSON _e GET "${_doc}" entries ${_i})
        foreach(_f m n k trans_a trans_b type bias solution kernel_hash)
            string(JSON _v_${_f} GET "${_e}" ${_f})
        endforeach()
        foreach(_f m n k solution)
            if(NOT _v_${_f} MATCHES "^[0-9]+$")
                message(FATAL_ERROR "${_json}: entry ${_i} has ${_f} '${_v_${_f}}'")
            endif()
        endforeach()
        foreach(_f trans_a trans_b)
            if(NOT _v_${_f} MATCHES "^[01]$")
                message(FATAL_ERROR "${_json}: entry ${_i} has ${_f} '${_v_${_f}}'")
            endif()
        endforeach()
        set(_type_code "${_gemm_lut_type_${_v_type}}")
        if(_type_code STREQUAL "")
            message(FATAL_ERROR "${_json}: entry ${_i} has type '${_v_type}'")
        endif()
        if(NOT _v_kernel_hash MATCHES "^0x[0-9a-f]+$")
            message(FATAL_ERROR
                "${_json}: entry ${_i} has kernel_hash '${_v_kernel_hash}'")
        endif()
        if(_v_bias)
            set(_bias 1)
        else()
            set(_bias 0)
        endif()
        string(APPEND _gemm_lut_rows
            "    {${_v_m}, ${_v_n}, ${_v_k}, ${_v_trans_a}, ${_v_trans_b}, "
            "${_type_code}, ${_bias}, ${_v_solution}, ${_v_kernel_hash}ULL},\n")
    endforeach()
    string(APPEND _gemm_lut_rows "};\n")
    string(APPEND _gemm_lut_tables
        "    {\"${_arch}\", ${_cu}, ${_ver}, \"${_rev}\", ${_sym},\n"
        "     sizeof(${_sym}) / sizeof(${_sym}[0])},\n")
    math(EXPR _gemm_lut_count "${_gemm_lut_count} + 1")
endforeach()
if(_gemm_lut_count EQUAL 0)
    set(_gemm_lut_tables "    {\"\", 0, 0, \"\", nullptr, 0},\n")
endif()
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/gemm_lut_tables.inc.tmp
    "// Generated from lib/Runtime/real/gemm_lut/lut/*.json by "
    "lib/Runtime/CMakeLists.txt; do not edit, do not commit.\n"
    "${_gemm_lut_rows}"
    "static const GemmLutTable kGemmLutTables[] = {\n${_gemm_lut_tables}};\n"
    "static const size_t kGemmLutTableCount = ${_gemm_lut_count};\n")
configure_file(${CMAKE_CURRENT_BINARY_DIR}/gemm_lut_tables.inc.tmp
    ${GEMM_LUT_INC_DIR}/gemm_lut_tables.inc COPYONLY)
message(STATUS "wrap_gemm LUT: ${_gemm_lut_count} table(s) from real/gemm_lut/lut")

# The sweep that measures those tables, built against the runtime's SDK so it
# times the hipBLASLt that ships; installed with the other developer tools.
# The hipBLASLt headers need clang (MSVC rejects hipblaslt-ext.hpp), so it is
# compiled like the runtime bitcode, by CLANG_EXECUTABLE. The binary goes to
# gemm_lut/: without an executable suffix it would otherwise share its path
# with the gemm-lut-sweep target.
if(NOT BUILD_MOCK_RUNTIME AND NOT HIPDNN_EP_DISABLE_VENDOR_BLAS AND THEROCK_DIST)
    set(GEMM_LUT_SWEEP
        ${GEMM_LUT_INC_DIR}/gemm-lut-sweep${CMAKE_EXECUTABLE_SUFFIX})
    add_custom_command(
        OUTPUT ${GEMM_LUT_SWEEP}
        COMMAND ${CLANG_EXECUTABLE} --driver-mode=g++ -O2 -std=c++17
                -D__HIP_PLATFORM_AMD__ -D_CRT_SECURE_NO_WARNINGS
                -I ${THEROCK_DIST}/include
                ${CMAKE_CURRENT_SOURCE_DIR}/real/gemm_lut/tools/gemm_lut_sweep.cpp
                -L ${THEROCK_DIST}/lib -lhipblaslt -lamdhip64
                -o ${GEMM_LUT_SWEEP}
        DEPENDS real/gemm_lut/tools/gemm_lut_sweep.cpp
        COMMENT "Building gemm-lut-sweep"
        VERBATIM)
    add_custom_target(gemm-lut-sweep ALL DEPENDS ${GEMM_LUT_SWEEP})
    install(PROGRAMS ${GEMM_LUT_SWEEP} DESTINATION bin)
endif()

# ============================================================================
# STEP 3: Generate LLVM Bitcode from Runtime Modules
# ============================================================================

# Macro to compile a single C++ file to bitcode. Further arguments are headers
# only this source includes, added to its dependencies.
macro(compile_to_bitcode SOURCE_FILE OUTPUT_BC)
    # Build include flags
    # NOTE: -I and path are separate list items to handle paths with spaces
    # (e.g., "C:/Program Files/..."). Clang supports "-I" "<path>" as two args.
    set(COMPILE_FLAGS "-DHIP_EP_TURBOQUANT_ENABLED=${HIP_EP_TURBOQUANT_ENABLED}")
    if(HIP_EP_RING_ENABLED)
        list(APPEND COMPILE_FLAGS "-DHIP_EP_RING_ENABLED=${HIP_EP_RING_ENABLED}")
    endif()
    if(HIP_EP_KV_PARETO_ENABLED)
        list(APPEND COMPILE_FLAGS "-DHIP_EP_KV_PARETO_ENABLED=${HIP_EP_KV_PARETO_ENABLED}")
    endif()

    # PIC is required when this bitcode is later linked into the per-model
    # shared library on Linux (ELF .so). Without -fPIC the IR omits dso_local
    # markers, codegen emits R_X86_64_PC32 against statics like the Itanium
    # guard variables for function-local statics, and lld rejects them with
    # "relocation cannot be used against symbol; recompile with -fPIC". On
    # Windows COFF this flag is a no-op (clang ignores it for the MSVC ABI).
    if(NOT WIN32)
        list(APPEND COMPILE_FLAGS "-fPIC")
    endif()

    # Propagate the vendor-BLAS opt-out into the bitcode compile so the
    # hipBLASLt-backed wrappers (real/{hipblas,gemm}.cpp) compile their stub
    # branch instead of the vendor-backed one.
    if(HIPDNN_EP_DISABLE_VENDOR_BLAS)
        list(APPEND COMPILE_FLAGS "-DHIPDNN_EP_DISABLE_VENDOR_BLAS")
    endif()

    # Always add root directory for public headers
    list(APPEND COMPILE_FLAGS "-I" "${CMAKE_CURRENT_SOURCE_DIR}")

    # Shared project headers (timing.h, etc.)
    list(APPEND COMPILE_FLAGS "-I" "${CMAKE_SOURCE_DIR}/include")

    # Add morphizen-foundation headers
    list(APPEND COMPILE_FLAGS "-I" "${MORPHIZEN_FOUNDATION_INCLUDE_DIR}")

    # Add schemas generated headers (model_metadata_generated.h etc.)
    list(APPEND COMPILE_FLAGS "-I" "${CMAKE_BINARY_DIR}/schemas")

    # Add flatbuffers headers
    get_target_property(_fb_incs flatbuffers::flatbuffers INTERFACE_INCLUDE_DIRECTORIES)
    if(_fb_incs)
        foreach(_inc ${_fb_incs})
            list(APPEND COMPILE_FLAGS "-I" "${_inc}")
        endforeach()
    endif()

    # Add implementation directory and collect impl-specific deps. Both
    # `real/` and `mock/` ship their own `runtime_types.h` (resolved via the
    # -I flag below), so the DEPENDS list must reference whichever copy the
    # active build will actually compile against. `cache_utils.h` and the
    # custom-kernels header only exist for the real GPU runtime.
    set(IMPL_DEPS "")
    if(NOT BUILD_MOCK_RUNTIME)
        list(APPEND COMPILE_FLAGS "-DHIPDNN_EP_REAL_RUNTIME=1")
        if(HIPDNN_EP_BUILD_GGML)
            list(APPEND COMPILE_FLAGS "-DHIPDNN_EP_BUILD_GGML=1")
        endif()
        list(APPEND COMPILE_FLAGS "-I" "${CMAKE_CURRENT_SOURCE_DIR}/real")
        list(APPEND COMPILE_FLAGS "-I" "${GEMM_LUT_INC_DIR}")

        # Add custom_kernels include directory
        list(APPEND COMPILE_FLAGS "-I" "${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/include")
        # The GQA autotune policy (schema, LUT lookup, cost model) lives with the
        # kernels it configures. Only its own directory goes on the include path:
        # adding Kernels/hip wholesale would shadow runtime headers that share a
        # name with kernel-side ones (debug_log.h).
        list(APPEND COMPILE_FLAGS "-I"
            "${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/hip/autotune/gqa")

        # Add ROCm includes
        if(THEROCK_DIST)
            message(STATUS "Adding TheRock includes for ${OUTPUT_BC}: ${THEROCK_DIST}/include")
            list(APPEND COMPILE_FLAGS "-I" "${THEROCK_DIST}/include")
            list(APPEND COMPILE_FLAGS "-D__HIP_PLATFORM_AMD__")
        endif()

        list(APPEND IMPL_DEPS
            ${CMAKE_CURRENT_SOURCE_DIR}/real/runtime_types.h
            ${CMAKE_CURRENT_SOURCE_DIR}/real/cache_utils.h
            ${CMAKE_CURRENT_SOURCE_DIR}/real/gqa_fused.h
            ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/hip/autotune/gqa/gqa_autotune.h
            ${CMAKE_CURRENT_SOURCE_DIR}/real/zp_unpack_cache.h
            ${CMAKE_CURRENT_SOURCE_DIR}/real/qmoe_expert_cache.h
            ${CMAKE_CURRENT_SOURCE_DIR}/real/qmoe_lcnu.h
            ${CMAKE_SOURCE_DIR}/include/hip/token_major_gqa_abi.h
            ${CMAKE_CURRENT_SOURCE_DIR}/real/kquant_contract.h
            ${HIP_EP_RUNTIME_COMPONENT_DEPENDS}
            ${CMAKE_SOURCE_DIR}/include/hip/kquant_abi.h
            ${CMAKE_SOURCE_DIR}/include/hip/row_program_abi.h
            ${CMAKE_SOURCE_DIR}/include/hip/moe_route_abi.h
            ${CMAKE_SOURCE_DIR}/lib/Runtime/Kernels/include/hip_custom_kernels.h)
    else()
        list(APPEND COMPILE_FLAGS "-I" "${CMAKE_CURRENT_SOURCE_DIR}/mock")
        list(APPEND IMPL_DEPS
            ${CMAKE_CURRENT_SOURCE_DIR}/mock/runtime_types.h)
    endif()

    add_custom_command(
        OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${OUTPUT_BC}
        COMMAND ${CLANG_EXECUTABLE}
                -c -emit-llvm -std=c++17
                -D_CRT_SECURE_NO_WARNINGS
                # Trim MSVC-CRT symbols the JIT can't resolve: _Init_thread_*
                # (magic statics), sized operator delete, type_info vtable.
                # LlvmIrJit shims the unsized delete; the rest go unused.
                -fno-threadsafe-statics
                -fno-sized-deallocation
                -fno-rtti
                $<$<CONFIG:Debug>:-D_DEBUG>
                $<$<CONFIG:Debug>:-D_ITERATOR_DEBUG_LEVEL=2>
                $<$<CONFIG:Debug>:-O0>
                $<$<NOT:$<CONFIG:Debug>>:-DNDEBUG>
                $<$<NOT:$<CONFIG:Debug>>:-D_ITERATOR_DEBUG_LEVEL=0>
                $<$<NOT:$<CONFIG:Debug>>:-O2>
                ${COMPILE_FLAGS}
                # The depfile lists every header the source includes, so an
                # edit to any of them rebuilds this module. DEPENDS below
                # stays for the generated header and first builds.
                -MMD -MF ${CMAKE_CURRENT_BINARY_DIR}/${OUTPUT_BC}.d
                -MT ${CMAKE_CURRENT_BINARY_DIR}/${OUTPUT_BC}
                ${CMAKE_CURRENT_SOURCE_DIR}/${SOURCE_FILE}
                -o ${CMAKE_CURRENT_BINARY_DIR}/${OUTPUT_BC}
        DEPFILE ${CMAKE_CURRENT_BINARY_DIR}/${OUTPUT_BC}.d
        DEPENDS ${SOURCE_FILE}
                ${CMAKE_CURRENT_SOURCE_DIR}/hipdnn_ep_runtime.h
                ${CMAKE_SOURCE_DIR}/include/hip/artifact_abi.h
                ${CMAKE_SOURCE_DIR}/include/hip/datatype_abi.h
                ${CMAKE_SOURCE_DIR}/include/hip/qmoe_abi.h
                ${CMAKE_SOURCE_DIR}/include/hip/bitwise_abi.h
                ${CMAKE_SOURCE_DIR}/include/hip/elementwise_abi.h
                ${CMAKE_SOURCE_DIR}/include/hip/init_config_abi.h
                ${CMAKE_CURRENT_SOURCE_DIR}/runtime_state_internal.h
                ${CMAKE_CURRENT_SOURCE_DIR}/transient_arena.h
                ${CMAKE_CURRENT_SOURCE_DIR}/residency_budget.h
                ${CMAKE_CURRENT_SOURCE_DIR}/op_state.h
                ${CMAKE_CURRENT_SOURCE_DIR}/op_profile.h
                ${CMAKE_CURRENT_SOURCE_DIR}/chrome_trace.h
                ${CMAKE_CURRENT_SOURCE_DIR}/debug_log.h
                ${IMPL_DEPS}
                ${ARGN}
                ${CMAKE_BINARY_DIR}/schemas/model_metadata_generated.h
        COMMENT "Compiling ${SOURCE_FILE} to bitcode"
        VERBATIM
        COMMAND_EXPAND_LISTS
    )
endmacro()

# Compile shared implementation files
compile_to_bitcode(hipdnn_ep_runtime_state.cpp runtime_state.bc)
compile_to_bitcode(hipdnn_ep_runtime_tensor.cpp runtime_tensor.bc)
compile_to_bitcode(hipdnn_ep_runtime_loop.cpp runtime_loop.bc)
compile_to_bitcode(hipdnn_ep_runtime_if.cpp runtime_if.bc)
compile_to_bitcode(op_profile.cpp runtime_op_profile.bc)
compile_to_bitcode(chrome_trace.cpp runtime_chrome_trace.bc)
compile_to_bitcode(output_allocator.cpp runtime_output_allocator.bc)
# Op-state slots ABI + reference constructors. Shared (host-only allocation),
# so the same TU serves both the real and mock runtimes.
compile_to_bitcode(op_state.cpp runtime_op_state.bc)

# Compile implementation-specific files
if(NOT BUILD_MOCK_RUNTIME)
    # Real GPU runtime implementation
    compile_to_bitcode(real/hip.cpp runtime_hip.bc)
    compile_to_bitcode(real/hipblas.cpp runtime_hipblas.bc)
    # Vendor-symbol stubs so a model links without libhipblaslt (see
    # real/vendor_blas_stub.cpp).
    if(HIPDNN_EP_DISABLE_VENDOR_BLAS)
        compile_to_bitcode(real/vendor_blas_stub.cpp runtime_vendor_blas_stub.bc)
    endif()
    compile_to_bitcode(real/memory.cpp runtime_memory.bc)
    compile_to_bitcode(real/elementwise.cpp runtime_elementwise.bc)
    compile_to_bitcode(real/power.cpp runtime_power.bc)
    compile_to_bitcode(real/matmul.cpp runtime_matmul.bc)
    compile_to_bitcode(real/rocmlir.cpp runtime_rocmlir.bc)
    # Compiler backends' runtime sources (HIP_EP_RUNTIME_COMPONENTS,
    # lib/CMakeLists.txt).
    set(_runtime_component_modules "")
    foreach(_component IN LISTS HIP_EP_RUNTIME_COMPONENTS)
        get_filename_component(_component_name "${_component}" NAME_WE)
        compile_to_bitcode(${_component} runtime_${_component_name}.bc)
        list(APPEND _runtime_component_modules
            ${CMAKE_CURRENT_BINARY_DIR}/runtime_${_component_name}.bc)
    endforeach()
    compile_to_bitcode(real/activation.cpp runtime_activation.bc)
    compile_to_bitcode(real/trilu.cpp runtime_trilu.bc)
    compile_to_bitcode(real/bias_gelu.cpp runtime_bias_gelu.bc)
    compile_to_bitcode(real/fast_gelu.cpp runtime_fast_gelu.bc)
    compile_to_bitcode(real/layer_normalization.cpp runtime_layer_normalization.bc)
    compile_to_bitcode(real/instance_normalization.cpp runtime_instance_normalization.bc)
    compile_to_bitcode(real/batch_normalization.cpp runtime_batch_normalization.bc)
    compile_to_bitcode(real/group_norm.cpp runtime_group_norm.bc)
    compile_to_bitcode(real/simplified_layer_norm.cpp runtime_simplified_layer_norm.bc)
    compile_to_bitcode(real/skip_simplified_layer_norm.cpp runtime_skip_simplified_layer_norm.bc)
    compile_to_bitcode(real/rotary_embedding.cpp runtime_rotary_embedding.bc)
    compile_to_bitcode(real/gqa.cpp runtime_gqa.bc)
    compile_to_bitcode(real/paged_attention.cpp runtime_paged_attention.bc)
    compile_to_bitcode(real/mla.cpp runtime_mla.bc)
    compile_to_bitcode(real/cast.cpp runtime_cast.bc)
    compile_to_bitcode(real/range.cpp runtime_range.bc)
    compile_to_bitcode(real/gather.cpp runtime_gather.bc)
    compile_to_bitcode(real/gather_elements.cpp runtime_gather_elements.bc)
    compile_to_bitcode(real/top_k.cpp runtime_top_k.bc)
    compile_to_bitcode(real/random_normal_like.cpp runtime_random_normal_like.bc)
    compile_to_bitcode(real/arg_max.cpp runtime_arg_max.bc)
    compile_to_bitcode(real/scatter_elements.cpp runtime_scatter_elements.bc)
    compile_to_bitcode(real/compress.cpp runtime_compress.bc)
    compile_to_bitcode(real/one_hot.cpp runtime_one_hot.bc)
    compile_to_bitcode(real/ngram_hash_mapping.cpp runtime_ngram_hash_mapping.bc)
    compile_to_bitcode(real/reduce_sum.cpp runtime_reduce_sum.bc)
    compile_to_bitcode(real/reduce_mean.cpp runtime_reduce_mean.bc)
    compile_to_bitcode(real/reduce_qdq.cpp runtime_reduce_qdq.bc)
    compile_to_bitcode(real/reduce_l2.cpp runtime_reduce_l2.bc)
    compile_to_bitcode(real/reduce_max.cpp runtime_reduce_max.bc)
    compile_to_bitcode(real/reduce_min.cpp runtime_reduce_min.bc)
    compile_to_bitcode(real/matmul_nbits.cpp runtime_matmul_nbits.bc)
    compile_to_bitcode(real/dequant_bnb4.cpp runtime_dequant_bnb4.bc)
    compile_to_bitcode(real/qmoe.cpp runtime_qmoe.bc)
    compile_to_bitcode(real/qmoe_expert_cache.cpp runtime_qmoe_expert_cache.bc)
    compile_to_bitcode(real/kv_mirror.cpp runtime_kv_mirror.bc)
    compile_to_bitcode(real/qmoe_amd.cpp runtime_qmoe_amd.bc)
    compile_to_bitcode(real/gather_block_quantized.cpp runtime_gather_block_quantized.bc)
    compile_to_bitcode(real/qdq.cpp runtime_qdq.bc)
    compile_to_bitcode(real/causal_conv_with_state.cpp runtime_causal_conv_with_state.bc)
    compile_to_bitcode(real/test_hip_from_dll.cpp test_hip_from_dll.bc)
    compile_to_bitcode(real/gemm.cpp runtime_gemm.bc
        ${CMAKE_CURRENT_SOURCE_DIR}/real/gemm_lut.h
        ${GEMM_LUT_INC_DIR}/gemm_lut_tables.inc)
    compile_to_bitcode(real/where.cpp runtime_where.bc)
    compile_to_bitcode(real/bitwise.cpp runtime_bitwise.bc)
    compile_to_bitcode(real/equal.cpp runtime_equal.bc)
    compile_to_bitcode(real/or.cpp runtime_or.bc)
    compile_to_bitcode(real/and.cpp runtime_and.bc)
    compile_to_bitcode(real/div.cpp runtime_div.bc)
    compile_to_bitcode(real/linear_attention.cpp runtime_linear_attention.bc)
    compile_to_bitcode(real/gated_delta_net.cpp runtime_gated_delta_net.bc)
    compile_to_bitcode(real/dynamic_sparse_attention.cpp
                       runtime_dynamic_sparse_attention.bc)
    compile_to_bitcode(real/sparse_attention_indexer.cpp
                       runtime_sparse_attention_indexer.bc)
    compile_to_bitcode(real/packed_sparse_attention_indexer.cpp
                       runtime_packed_sparse_attention_indexer.bc)
    compile_to_bitcode(real/sparse_paged_attention.cpp
                       runtime_sparse_paged_attention.bc)
    compile_to_bitcode(real/transpose.cpp runtime_transpose.bc)
    compile_to_bitcode(real/abs.cpp runtime_abs.bc)
    compile_to_bitcode(real/neg.cpp runtime_neg.bc)
    compile_to_bitcode(real/not.cpp runtime_not.bc)
    compile_to_bitcode(real/isnan.cpp runtime_isnan.bc)
    compile_to_bitcode(real/cos.cpp runtime_cos.bc)
    compile_to_bitcode(real/erf.cpp runtime_erf.bc)
    compile_to_bitcode(real/sin.cpp runtime_sin.bc)
    compile_to_bitcode(real/ceil.cpp runtime_ceil.bc)
    compile_to_bitcode(real/round.cpp runtime_round.bc)
    compile_to_bitcode(real/atan.cpp runtime_atan.bc)
    compile_to_bitcode(real/floor.cpp runtime_floor.bc)
    compile_to_bitcode(real/exp.cpp runtime_exp.bc)
    compile_to_bitcode(real/sigmoid.cpp runtime_sigmoid.bc)
    compile_to_bitcode(real/tanh.cpp runtime_tanh.bc)
    compile_to_bitcode(real/log.cpp runtime_log.bc)
    compile_to_bitcode(real/cumsum.cpp runtime_cumsum.bc)
    compile_to_bitcode(real/pad.cpp runtime_pad.bc)
    compile_to_bitcode(real/tile.cpp runtime_tile.bc)
    compile_to_bitcode(real/expand.cpp runtime_expand.bc)
    compile_to_bitcode(real/reduce_prod.cpp runtime_reduce_prod.bc)
    compile_to_bitcode(real/less.cpp runtime_less.bc)
    compile_to_bitcode(real/gather_nd.cpp runtime_gather_nd.bc)
    compile_to_bitcode(real/sign.cpp runtime_sign.bc)
    compile_to_bitcode(real/mod.cpp runtime_mod.bc)
    compile_to_bitcode(real/slice.cpp runtime_slice.bc)
    compile_to_bitcode(real/scatter_nd.cpp runtime_scatter_nd.bc)
    compile_to_bitcode(real/tensor_scatter.cpp runtime_tensor_scatter.bc)
    compile_to_bitcode(real/multi_head_attention.cpp runtime_multi_head_attention.bc)
    compile_to_bitcode(real/nonzero.cpp runtime_nonzero.bc)
    compile_to_bitcode(real/non_max_suppression.cpp runtime_non_max_suppression.bc)
    compile_to_bitcode(real/size.cpp runtime_size.bc)
    compile_to_bitcode(real/pool.cpp runtime_pool.bc)
    compile_to_bitcode(real/conv.cpp runtime_conv.bc)
    compile_to_bitcode(real/winograd_conv.cpp runtime_winograd_conv.bc)
    compile_to_bitcode(real/conv_transpose.cpp runtime_conv_transpose.bc)
    compile_to_bitcode(real/resize.cpp runtime_resize.bc)
    compile_to_bitcode(real/grid_sample.cpp runtime_grid_sample.bc)
    compile_to_bitcode(real/roi_align.cpp runtime_roi_align.bc)
    compile_to_bitcode(real/global_pool.cpp runtime_global_pool.bc)
    compile_to_bitcode(real/qelementwise.cpp runtime_qelementwise.bc)
    compile_to_bitcode(real/reduce_product.cpp runtime_reduce_product.bc)
    compile_to_bitcode(real/qmatmul.cpp runtime_qmatmul.bc)
    compile_to_bitcode(real/qgemm.cpp runtime_qgemm.bc)
    compile_to_bitcode(real/qconv.cpp runtime_qconv.bc)
    compile_to_bitcode(real/qlinear_conv.cpp runtime_qlinear_conv.bc)
    compile_to_bitcode(real/qlinear_matmul.cpp runtime_qlinear_matmul.bc)
    compile_to_bitcode(real/qlpnormalization.cpp runtime_qlpnormalization.bc)
    compile_to_bitcode(real/qsigmoid.cpp runtime_qsigmoid.bc)

    set(RUNTIME_BC_MODULES
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_state.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_tensor.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_loop.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_if.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_op_profile.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_chrome_trace.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_output_allocator.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_op_state.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_memory.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_hip.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_hipblas.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_elementwise.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_power.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_matmul.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_rocmlir.bc
        ${_runtime_component_modules}
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_activation.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_trilu.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_bias_gelu.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_fast_gelu.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_layer_normalization.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_instance_normalization.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_batch_normalization.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_group_norm.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_simplified_layer_norm.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_skip_simplified_layer_norm.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_rotary_embedding.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_gqa.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_paged_attention.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_mla.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_cast.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_range.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_gather.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_gather_elements.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_top_k.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_random_normal_like.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_arg_max.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_scatter_elements.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_compress.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_one_hot.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_ngram_hash_mapping.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_reduce_sum.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_reduce_mean.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_reduce_qdq.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_reduce_l2.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_reduce_max.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_reduce_min.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_matmul_nbits.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_dequant_bnb4.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_qmoe.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_qmoe_expert_cache.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_kv_mirror.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_qmoe_amd.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_causal_conv_with_state.bc
        ${CMAKE_CURRENT_BINARY_DIR}/test_hip_from_dll.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_gemm.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_where.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_bitwise.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_equal.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_or.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_and.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_div.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_linear_attention.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_gated_delta_net.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_dynamic_sparse_attention.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_sparse_attention_indexer.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_packed_sparse_attention_indexer.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_sparse_paged_attention.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_transpose.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_abs.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_neg.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_not.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_isnan.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_cos.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_erf.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_sin.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_ceil.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_round.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_atan.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_floor.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_exp.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_sigmoid.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_tanh.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_log.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_cumsum.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_pad.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_tile.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_expand.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_reduce_prod.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_less.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_gather_nd.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_sign.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_mod.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_slice.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_scatter_nd.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_tensor_scatter.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_multi_head_attention.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_nonzero.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_non_max_suppression.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_size.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_pool.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_conv.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_winograd_conv.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_conv_transpose.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_resize.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_grid_sample.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_roi_align.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_global_pool.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_gather_block_quantized.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_qdq.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_qelementwise.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_reduce_product.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_qmatmul.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_qgemm.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_qconv.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_qlinear_conv.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_qlinear_matmul.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_qlpnormalization.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_qsigmoid.bc
    )
    # The wrappers of llama.cpp's ggml path, built with it (HIPDNN_EP_BUILD_GGML).
    if(HIPDNN_EP_BUILD_GGML)
        compile_to_bitcode(real/kquant.cpp runtime_kquant.bc)
        compile_to_bitcode(real/token_major_gqa.cpp runtime_token_major_gqa.bc)
        compile_to_bitcode(real/gated_delta_net_ggml.cpp
                           runtime_gated_delta_net_ggml.bc)
        compile_to_bitcode(real/ssm_scan.cpp runtime_ssm_scan.bc)
        compile_to_bitcode(real/ssm_conv_ggml.cpp runtime_ssm_conv_ggml.bc)
        compile_to_bitcode(real/sparse_attention.cpp
                           runtime_sparse_attention.bc)
        compile_to_bitcode(real/set_rows.cpp runtime_set_rows.bc)
        compile_to_bitcode(real/moe_route.cpp runtime_moe_route.bc)
        compile_to_bitcode(real/strided_gather.cpp runtime_strided_gather.bc)
        list(APPEND RUNTIME_BC_MODULES
            ${CMAKE_CURRENT_BINARY_DIR}/runtime_sparse_attention.bc
            ${CMAKE_CURRENT_BINARY_DIR}/runtime_set_rows.bc
            ${CMAKE_CURRENT_BINARY_DIR}/runtime_kquant.bc
            ${CMAKE_CURRENT_BINARY_DIR}/runtime_token_major_gqa.bc
            ${CMAKE_CURRENT_BINARY_DIR}/runtime_gated_delta_net_ggml.bc
            ${CMAKE_CURRENT_BINARY_DIR}/runtime_ssm_scan.bc
            ${CMAKE_CURRENT_BINARY_DIR}/runtime_moe_route.bc
            ${CMAKE_CURRENT_BINARY_DIR}/runtime_strided_gather.bc
            ${CMAKE_CURRENT_BINARY_DIR}/runtime_ssm_conv_ggml.bc)
    endif()
    # Vendor-symbol stubs (see the compile_to_bitcode above) join runtime.bc only
    # when the vendor BLAS/DNN backends are disabled.
    if(HIPDNN_EP_DISABLE_VENDOR_BLAS)
        list(APPEND RUNTIME_BC_MODULES
            ${CMAKE_CURRENT_BINARY_DIR}/runtime_vendor_blas_stub.bc)
    endif()
else()
    # Mock runtime for testing without GPU
    compile_to_bitcode(mock/mock_gpu.cpp runtime_mock.bc)
    compile_to_bitcode(mock/memory.cpp runtime_memory.bc)
    compile_to_bitcode(mock/test_hip_from_dll.cpp test_hip_from_dll.bc)
    # Mock per-op state constructors (real ones live in each op's real/ TU).
    compile_to_bitcode(mock/op_state_stubs.cpp runtime_op_state_stubs.bc)

    set(RUNTIME_BC_MODULES
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_state.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_tensor.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_loop.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_if.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_op_profile.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_chrome_trace.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_output_allocator.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_op_state.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_op_state_stubs.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_memory.bc
        ${CMAKE_CURRENT_BINARY_DIR}/runtime_mock.bc
        ${CMAKE_CURRENT_BINARY_DIR}/test_hip_from_dll.bc
    )
endif()

# ============================================================================
# STEP 4: Link Bitcode Modules into Single runtime.bc
# ============================================================================

add_custom_command(
    OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/runtime.bc

    # Combine all bitcode modules into single runtime.bc
    COMMAND ${LLVM_LINK_EXECUTABLE}
            ${RUNTIME_BC_MODULES}
            -o ${CMAKE_CURRENT_BINARY_DIR}/runtime.bc

    DEPENDS ${RUNTIME_BC_MODULES}

    COMMENT "Linking runtime modules into runtime.bc"
    VERBATIM
)

# ============================================================================
# STEP 5: Create Custom Target for Runtime Bitcode
# ============================================================================

add_custom_target(HipRuntime
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/runtime.bc
)

# Export runtime.bc path for consumers
set(RUNTIME_BC_PATH ${CMAKE_CURRENT_BINARY_DIR}/runtime.bc PARENT_SCOPE)

add_custom_target(RuntimeBitcode DEPENDS HipRuntime)

# ============================================================================
# STEP 6: Native runtime shims (NOT bitcode)
# ============================================================================
# The per-thread session-stream slot is compiled natively here, deliberately
# kept out of runtime.bc. A thread_local inside runtime.bc would force the JIT
# to lower emulated TLS (__emutls_get_address), which has no definition in the
# JIT process. Instead the JIT'd runtime calls these accessors as ordinary
# external functions: the host (EP DLL / hip-test / hip-inspect) defines them
# (see LlvmIrJit absolute-symbol registration), and native model DLLs link
# their own copy of this lib (CompilerDriver::discoverLibraries).
#
# The optional ROCTx bridge follows the same dual-path contract: runtime.bc
# calls exported shim functions, while this native library dynamically resolves
# ROCTx only when requested. Keeping both shims in one archive means the
# existing JIT host and native-model link paths need no additional library.
add_library(hipdnn-ep-tls STATIC tls_stream.cpp roctx_shim.cpp
    residency_budget.cpp)
set_target_properties(hipdnn-ep-tls PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(hipdnn-ep-tls PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include)
# Linked into hipgpu.dll; do not dllexport. ORT only looks up the plugin EP
# entry points. JIT resolves these by address; native model DLLs link their
# own copy of this lib.
target_compile_definitions(hipdnn-ep-tls PRIVATE HIPDNN_EP_RT_NO_EXPORT)

# Install the static shim lib so NATIVE model DLLs can link it on a deploy
# host that only has the packaged tree (no build dir). CompilerDriver bakes the
# build-tree path into HIPDNN_EP_TLS_LIB_DIR, which does not exist on the GPU
# test machine; staging hipdnn-ep-tls.lib into install/lib (then onto LIB) lets
# lld-link resolve it there. The bitcode path resolves the same shim functions
# from the JIT host through LlvmIrJit's absolute-symbol table.
install(TARGETS hipdnn-ep-tls ARCHIVE DESTINATION lib)

# ============================================================================
# STEP 7: Shared embedded runtime.bc (single source of truth)
# ============================================================================
# Both consumers need runtime.bc embedded as bytes:
#   - the compiler (LLVMBackend::linkRuntimeModule, native producer path)
#   - the EP / tools (LlvmIrJit, JIT load path)
# Generate the C array ONCE here and expose it as a static lib both link,
# instead of each target running its own xxd step. This keeps a single source
# of truth and removes the latent duplicate-symbol hazard if a binary ever
# links both consumers (each previously defined its own runtime_bc_data).
# Note: each consuming binary still embeds its own copy (separate DLLs); this
# consolidates the build logic, not the per-binary bytes.
if(TARGET RuntimeBitcode)
    add_custom_command(
        OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/runtime_ir_data.cpp
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/cmake/xxd.py
                --var runtime_bc_data
                --output ${CMAKE_CURRENT_BINARY_DIR}/runtime_ir_data.cpp.tmp
                ${CMAKE_CURRENT_BINARY_DIR}/runtime.bc
        COMMAND ${Python3_EXECUTABLE} -c
                "import os; data = open('${CMAKE_CURRENT_BINARY_DIR}/runtime_ir_data.cpp.tmp').read(); data = data.replace('static const unsigned char', 'extern \"C\" const unsigned char'); bc_size = os.path.getsize('${CMAKE_CURRENT_BINARY_DIR}/runtime.bc'); data = '#include <cstddef>\\n' + data + f'\\nextern \"C\" const size_t runtime_bc_data_size = {bc_size};\\n'; open('${CMAKE_CURRENT_BINARY_DIR}/runtime_ir_data.cpp', 'w').write(data)"
        COMMAND ${CMAKE_COMMAND} -E remove ${CMAKE_CURRENT_BINARY_DIR}/runtime_ir_data.cpp.tmp
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/runtime.bc RuntimeBitcode
        COMMENT "Embedding runtime.bc (shared) via runtime_ir_data.cpp"
        VERBATIM
    )
else()
    # No clang at configure time -> empty bytes; consumers treat size 0 as a
    # degraded/fatal mode but unrelated targets still build.
    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/runtime_ir_data.cpp
        "#include <cstddef>\n"
        "extern \"C\" const unsigned char runtime_bc_data[] = {0};\n"
        "extern \"C\" const size_t runtime_bc_data_size = 0;\n"
    )
endif()

add_library(runtime-bc-embed STATIC ${CMAKE_CURRENT_BINARY_DIR}/runtime_ir_data.cpp)
set_target_properties(runtime-bc-embed PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(TARGET RuntimeBitcode)
    add_dependencies(runtime-bc-embed RuntimeBitcode)
endif()

message(STATUS "Runtime library configuration:")
message(STATUS "  Mode: ${BUILD_MOCK_RUNTIME}")
message(STATUS "  Runtime bitcode will be at: ${CMAKE_CURRENT_BINARY_DIR}/runtime.bc")
