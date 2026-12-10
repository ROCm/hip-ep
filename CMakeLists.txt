##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##
cmake_minimum_required(VERSION 3.20)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# ==============================================================================
# HIP Support Notes
# ==============================================================================
# CMake 3.21+ has native HIP language support, but on Windows it requires using
# Clang for ALL languages (C, C++, HIP). Since this project uses MSVC for C/C++
# and many dependencies are MSVC-compiled, we use a hybrid approach:
#
#   - Windows: Custom hipcc invocation via hip_utils.cmake
#   - Linux: CMake native HIP language support
#
# This allows us to use find_package(hip) for proper CMake targets (hip::host,
# hip::device) while maintaining MSVC compatibility on Windows.
#
# Reference: https://rocm.docs.amd.com/en/latest/conceptual/cmake-packages.html
# ==============================================================================

project(
  onnx-hipdnn-ep
  VERSION 0.5.4
  LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Compile the experimental implementation; runtime dispatch remains opt-in.
option(HIP_EP_ENABLE_TURBOQUANT "Build TurboQuant KV kernels (runtime opt-in)" ON)
if(HIP_EP_ENABLE_TURBOQUANT)
  set(HIP_EP_TURBOQUANT_ENABLED 1)
else()
  set(HIP_EP_TURBOQUANT_ENABLED 0)
endif()

option(HIP_EP_ENABLE_RING_ATTENTION "Build Ring attention (runtime opt-in)" ON)
if(DEFINED HIP_EP_GQA_IMPL)
  message(FATAL_ERROR "HIP_EP_GQA_IMPL was replaced by HIP_EP_ENABLE_RING_ATTENTION=ON/OFF")
endif()
if(HIP_EP_ENABLE_RING_ATTENTION)
  set(HIP_EP_RING_ENABLED 1)
else()
  set(HIP_EP_RING_ENABLED 0)
endif()

if(WIN32)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR CMAKE_C_COMPILER_ID STREQUAL "Clang" )
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-fms-extensions;-fms-compatibility;-fdelayed-template-parsing>")
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/EHsc>")
  endif()

  option(USE_BINSKIM_COMPLIANT_COMPILE_FLAGS "Prepare HIP EP for BinSkim Binary Analyzer" ON)
  option(USE_SPECTRE_MITIGATED_LIBRARIES "Use Spectre-mitigated libraries" OFF)

  if(MSVC AND MSVC_VERSION GREATER_EQUAL 1900)
    if(USE_BINSKIM_COMPLIANT_COMPILE_FLAGS)
      message(STATUS "Control Flow Guard enabled")
      add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/guard:cf>)
      add_link_options(/guard:cf /DYNAMICBASE)
    endif()
    if(USE_SPECTRE_MITIGATED_LIBRARIES)
      message(STATUS "Using Spectre-mitigated libraries")
      add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/Qspectre>)
    endif()
  elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    if(USE_BINSKIM_COMPLIANT_COMPILE_FLAGS)
      message(STATUS "Control Flow Guard enabled (Clang)")
      add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:SHELL:-Xclang -cfguard>")
      add_link_options(-Wl,-guard:cf)
    endif()
    if(USE_SPECTRE_MITIGATED_LIBRARIES)
      message(WARNING "Spectre mitigated libraries are not yet available for Clang in this project.")
    endif()
  endif()

  option(USE_MSVC_STATIC_RUNTIME "Link MSVC runtime library statically" ON)

  if(NOT USE_MSVC_STATIC_RUNTIME)
    set(MSVC_RUNTIME_SUFFIX "DLL")
  endif()
  if(NOT CMAKE_MSVC_RUNTIME_LIBRARY)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>${MSVC_RUNTIME_SUFFIX}")
  endif()
endif()

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/VersionInfo.cmake)

# Use /Z7 (embedded debug info) instead of /Zi (shared PDB) so that parallel
# compilations under sccache don't fight over a single .pdb file (C1041).
# Also disable incremental linking to avoid .ilk file contention (LNK1104).
if(MSVC)
  foreach(lang C CXX)
    foreach(config DEBUG RELWITHDEBINFO)
      string(REPLACE "/Zi" "/Z7" CMAKE_${lang}_FLAGS_${config} "${CMAKE_${lang}_FLAGS_${config}}")
    endforeach()
  endforeach()
  foreach(type EXE SHARED MODULE)
    string(REPLACE "/INCREMENTAL" "/INCREMENTAL:NO" CMAKE_${type}_LINKER_FLAGS_RELWITHDEBINFO "${CMAKE_${type}_LINKER_FLAGS_RELWITHDEBINFO}")
  endforeach()
endif()

option(BUILD_MOCK_RUNTIME "Build mock runtime (no GPU required)" ON)
# Build the REAL runtime without the vendor BLAS backend (hipBLASLt).
# The hipBLASLt-backed op wrappers compile to error-returning stubs that
# preserve their ABI, and the model link + package discovery drop that library.
# For targets whose ROCm distribution lacks a usable hipBLASLt (e.g. a
# pre-silicon functional model, or a stripped SDK): the compiler still links and
# runs; only gemm/hipBLASLt ops are unavailable (they fail at runtime with a
# clear message unless a plugin supplies replacements).
option(HIPDNN_EP_DISABLE_VENDOR_BLAS
  "Build the real runtime without hipBLASLt (stub the vendor op wrappers)" OFF)
option(BUILD_HIP_UNIT_TESTS "Build and register LIT and E2E tests with CTest" ON)
# Standalone kernel unit-test executables (lib/Runtime/Kernels/unit_test)
# for the packaging CI. Windows real-runtime builds only; OFF skips them.
option(BUILD_HIP_KERNEL_UNIT_TESTS
  "Build the standalone GPU kernel unit-test executables (Windows, real runtime)" ON)
option(BUILD_PYTHON_WHEEL "Configure the 'wheel' target that packages the EP as a Python wheel" OFF)
# Native .dll/.so artifacts (DLLLinker + in-process lld on Windows). Off by
# default so hipgpu does not carry the native linker. artifact_format=NATIVE
# throws at runtime unless this is ON. Declared before deps.cmake so a
# from-source LLVM build can omit the lld project.
option(HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS
  "Build the opt-in native .dll/.so artifact path (lld). When OFF, artifact_format=NATIVE throws."
  OFF)

# llama.cpp's ggml graphs (docs/design/ggml-backend.md): the K-quant, Q8_1
# and token-major GQA kernels and their runtime wrappers, the ggml dialect, its
# conversion to HIP and the ggml-to-hip pipeline, the split frontend and
# libhipep_backend.
option(HIPDNN_EP_BUILD_GGML
  "Build the ggml-to-hip pipeline, its kernels and libhipep_backend for llama.cpp's ggml-hip (GGML_HIP_HIPEP)"
  OFF)

# Build rocMLIR/Triton (rocmlirTriton) in-tree as a subdirectory, reusing the
# same LLVM/MLIR this project already resolves (see cmake/deps.cmake). When ON,
# the in-tree LLVM is built as a superset (adds the AMDGPU target and matching
# assertions) and rocmlirTriton is added with add_subdirectory; its own CMake
# detects the already-defined MLIRSupport target and skips rebuilding LLVM.
option(ENABLE_ROCMLIRTRITON "Build rocmlirTriton (rocMLIR/Triton) in-tree, reusing this project's LLVM" OFF)

# Compiler plugins are linked STATICALLY into the host at configure time (see
# cmake/HipEpPlugins.cmake and docs/design/plugin-interface.md). Select which
# plugins to link with -DHIPDNN_EP_COMPILER_PLUGINS=<id;...> (default empty). No
# symbol export, no dynamic loader, identical on every platform. HipEpPlugins.cmake
# is included below (after the LLVM/MLIR toolchain is resolved) and defines
# HIPDNN_EP_COMPILER_PLUGINS.

# Centralized dependency resolution (LLVM/MLIR/LLD, flatbuffers, cpptrace,
# TheRock, morphizen, ONNX Runtime, protobuf).
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/deps.cmake)

# After the dependencies, so toggling the ggml path rebuilds none of them.
if(HIPDNN_EP_BUILD_GGML)
  add_compile_definitions(HIPDNN_EP_BUILD_GGML)
endif()

# AMDMLSS (https://github.com/amd/AMDMLSS) Winograd convolution kernels for
# hip-convert-conv-to-winograd. The pass asks AMDMLSS for a kernel at compile
# time, so the compiler links the AMDMLSS shared library; the generated model
# only embeds the selected code object. Point AMDMLSS_ROOT (or
# CMAKE_PREFIX_PATH) at an AMDMLSS install built against the same ROCm SDK.
# See docs/design/winograd-conv.md.
option(HIPDNN_EP_ENABLE_AMDMLSS
  "Link AMDMLSS and enable the hip-convert-conv-to-winograd pass (HIPDNN_EP_WINOGRAD)"
  OFF)
if(HIPDNN_EP_ENABLE_AMDMLSS)
  if(BUILD_MOCK_RUNTIME)
    message(FATAL_ERROR "HIPDNN_EP_ENABLE_AMDMLSS=ON needs the real runtime "
                        "(BUILD_MOCK_RUNTIME=OFF): AMDMLSS needs the ROCm SDK.")
  endif()
  set(AMDMLSS_ROOT "" CACHE PATH "AMDMLSS install prefix")
  find_package(amdmlss CONFIG REQUIRED HINTS "${AMDMLSS_ROOT}")
  find_package(amd_comgr CONFIG REQUIRED)
  get_target_property(_amdmlss_library amdmlss::amdmlss LOCATION)
  cmake_path(GET _amdmlss_library PARENT_PATH AMDMLSS_LIBRARY_DIR)
  # libamdmlss.so needs HIP, comgr and DXC, and a Linux AMDMLSS install ships
  # none of them: its RUNPATH is only $ORIGIN. DXC is found beside it. Every
  # consumer links HIP and comgr from this build's ROCm SDK itself, so the
  # loader has them before it resolves libamdmlss.so's own dependencies and the
  # process loads one HIP runtime. --as-needed would drop them from a consumer
  # that calls neither directly, so they are linked without it.
  find_library(AMDMLSS_DXCOMPILER dxcompiler PATHS "${AMDMLSS_LIBRARY_DIR}"
               NO_DEFAULT_PATH)
  find_library(AMDMLSS_DXIL dxil PATHS "${AMDMLSS_LIBRARY_DIR}" NO_DEFAULT_PATH)
  if(NOT AMDMLSS_DXCOMPILER OR NOT AMDMLSS_DXIL)
    message(FATAL_ERROR "AMDMLSS: libdxcompiler and libdxil must sit beside "
                        "${_amdmlss_library}; copy them from the AMDMLSS "
                        "build's DXC (_deps/dxc-src/*/lib).")
  endif()
  get_target_property(_amdmlss_hip hip::amdhip64 LOCATION)
  get_target_property(_amdmlss_comgr amd_comgr LOCATION)
  # Plain paths, not the hip::amdhip64 / amd_comgr targets: a consumer that
  # also links those targets keeps its own link items, and these stay inside
  # the --no-as-needed group in this order.
  set_property(TARGET amdmlss::amdmlss APPEND PROPERTY INTERFACE_LINK_LIBRARIES
    "-Wl,--push-state,--no-as-needed" "${_amdmlss_hip}" "${_amdmlss_comgr}"
    "-Wl,--pop-state")
  set_property(TARGET amdmlss::amdmlss APPEND PROPERTY
    INTERFACE_LINK_OPTIONS "LINKER:-rpath-link,${AMDMLSS_LIBRARY_DIR}")
  install(FILES "${_amdmlss_library}" "${AMDMLSS_DXCOMPILER}" "${AMDMLSS_DXIL}"
          DESTINATION lib)
  message(STATUS "AMDMLSS: ${_amdmlss_library}")
endif()

option(HIPDNN_EP_LINK_HIP_HOST
       "Link hip::host into the EP DLL (enables HIP host APIs in EP code)" ON)
option(HIPDNN_EP_LOAD_KERNEL_DLLS
       "JIT-load per-arch custom_kernels_<arch>.{dll,so} at session create" ON)

if(BUILD_MOCK_RUNTIME)
  set(HIPDNN_EP_LINK_HIP_HOST OFF)
  set(HIPDNN_EP_LOAD_KERNEL_DLLS OFF)
endif()

if(HIPDNN_EP_LOAD_KERNEL_DLLS AND NOT HIPDNN_EP_LINK_HIP_HOST)
  message(FATAL_ERROR
    "HIPDNN_EP_LOAD_KERNEL_DLLS=ON requires HIPDNN_EP_LINK_HIP_HOST=ON "
    "(LlvmIrJit::detectCustomKernelArch needs hipGetDeviceProperties).")
endif()

if(HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS)
  message(STATUS "Native artifacts: ON")
  add_compile_definitions(HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS=1)
else()
  message(STATUS "Native artifacts: OFF")
  add_compile_definitions(HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS=0)
endif()

# FlatBuffers schemas (HipSchemas). Added here rather than with the other
# subdirectories below because lib/Runtime/Kernels (next) consumes it:
# custom_kernels_<arch> compiles the matmul_nbits and gqa autotune resolvers,
# which include the generated *_autotune_generated.h headers and depend on the
# HipSchemas target. schemas/ needs only the flatbuffers/flatc that
# cmake/deps.cmake already resolved above -- no LLVM/MLIR -- so it is safe this
# early.
add_subdirectory(schemas)

# Add the GPU kernels subdirectory (lib/Runtime/Kernels) here -- driven from
# the top-level lists, NOT from lib/Runtime/CMakeLists.txt -- so the per-arch
# custom_kernels_<arch> SHARED targets exist before backend-mlir-compiler
# (custom-op-mlir) declares its dependency on them. lib/Runtime is only
# traversed later via add_subdirectory(lib), so nesting the add there would
# create the targets too late.
if(NOT BUILD_MOCK_RUNTIME AND NOT _CUSTOM_KERNELS_SUBDIR_ADDED)
  add_subdirectory(lib/Runtime/Kernels)
  set(_CUSTOM_KERNELS_SUBDIR_ADDED TRUE)
endif()

add_subdirectory(tools/hip-onnx-runner)

# ==============================================================================
# HIP MLIR compiler + EP
# ==============================================================================
# LLVM/MLIR, flatbuffers and cpptrace are fully resolved by cmake/deps.cmake
# (included above): find_package against a prefix, or a from-source FetchContent
# build that sets the LLVM_*/MLIR_* consumer variables and helper functions
# directly. The block below only consumes what deps.cmake already populated.
message(STATUS "Found LLVM ${LLVM_PACKAGE_VERSION}")
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")
message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "Using FlatBuffers version: ${flatbuffers_VERSION}")

separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND ${LLVM_DEFINITIONS})
add_definitions(${LLVM_DEFINITIONS_LIST})

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_BINARY_DIR}/include)
include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})

# The convert-onnx-to-hip pass matches ONNX ops by name via MLIR's generic
# Operation API, so no onnx-mlir headers or libraries are needed.

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)

# Static compiler-plugin machinery: HIPDNN_EP_COMPILER_PLUGINS cache var +
# hipdnn_ep_compiler_plugin_register() + hipdnn_ep_finalize_static_plugins().
# Included here (after the LLVM/MLIR toolchain is resolved) and before
# add_subdirectory(lib)/(tools)/(test) so plugin packages can register.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/HipEpPlugins.cmake)

llvm_map_components_to_libnames(llvm_libs Support Core)

# (schemas is added earlier, before lib/Runtime/Kernels, which consumes the
#  matmul_nbits and GQA autotune generated headers.)

# TableGen targets
add_subdirectory(include/hip)

# lib/Runtime produces runtime.bc consumed by backend-mlir-compiler.
add_subdirectory(lib)

# Must come AFTER lib/Runtime (RuntimeBitcode dep) and BEFORE tools/
# (tools/hip-test links morphizen-custom-op-mlir).
add_subdirectory(backend-mlir-compiler)

# Test-only pass registrations used by hip-mlir-opt LIT coverage.
# Define the library before configuring tools so the target is linked by name.
if(BUILD_HIP_UNIT_TESTS)
  add_subdirectory(test/lib/Dialect/Hip)
  if(HIPDNN_EP_BUILD_GGML)
    add_subdirectory(test/lib/Dialect/Ggml)
  endif()
endif()

# Executable targets
add_subdirectory(tools)

# ==============================================================================
# HIP Unit Tests (LIT + E2E)
# ==============================================================================
# Controls registration of LIT (MLIR pass verification) and E2E (compile MLIR
# to DLL and execute on GPU) tests with CTest.
#
# Usage:
#   cmake -DBUILD_HIP_UNIT_TESTS=OFF ...   # disable tests
#   ctest --test-dir <build> -C Release     # run all tests
#   ctest -R MorphizenMLIRLitTests          # run LIT tests only
# ==============================================================================
if(BUILD_HIP_UNIT_TESTS)
  include(CTest)
  enable_testing()

  # LIT tests for MLIR passes
  add_subdirectory(test/lit)

  # E2E integration tests (compile MLIR → DLL → execute)
  add_subdirectory(test/e2e)

  # Runtime unit tests (GPU-free; native against mock types)
  add_subdirectory(test/runtime)

  # Static compiler-plugin tests (sample plugin + unit test).
  # See docs/design/plugin-interface.md.
  add_subdirectory(test/plugin)

  # MLIR dialect/pass unit tests (plain main; GPU-free injected-I/O coverage).
  add_subdirectory(test/unit)

  # Kernel compile-time guards (GPU-free; device-kernel arch-gating invariants).
  add_subdirectory(test/kernel_guards/lds_barrier_arch_gate)
endif()

# Out-of-tree plugin dirs (HIPDNN_EP_COMPILER_PLUGIN_PATHS): add each so it can
# register its plugin. Must run before finalize (below).
hipdnn_ep_add_external_plugins()

# The split frontend and libhipep_backend, the library llama.cpp's ggml-hip
# backend compiles and runs its splits with; after the compiler and the EP's
# JIT (backend-mlir-compiler) they build on.
if(HIPDNN_EP_BUILD_GGML)
  add_subdirectory(lib/Frontend/Ggml)
  add_subdirectory(lib/HipepBackend)
endif()

# Finalize static compiler plugins: generate the registrar include and link
# the selected plugin static libs into LibHipCompiler. Must run after every
# plugin package (in-tree: test/plugin; out-of-tree: the paths above) has
# registered.
hipdnn_ep_finalize_static_plugins()

# Hide the statically-absorbed LLVM/MLIR symbols from each host executable's
# dynamic table so they cannot interpose ROCm comgr's private libLLVM at HIP
# init (see hipdnn_ep_harden_comgr_safe() in cmake/HipEpPlugins.cmake). Applied
# unconditionally, not just when a plugin is selected: the tools link LLVM/MLIR
# statically regardless, so the interposition hazard is latent in every build.
foreach(_host_exe hip-test hip-compiler hip-mlir-opt hip-onnx-runner hip-inspect hip-rocmlir-compiler)
  if(TARGET ${_host_exe})
    hipdnn_ep_harden_comgr_safe(${_host_exe})
  endif()
endforeach()

# hip-config-amd.cmake appends `clang-cl -print-libgcc-file-name`'s answer to
# hip::host/device without checking the file exists, so a prefix built without
# compiler-rt leaves every consumer depending on a library ninja cannot make.
# Drop only absent clang_rt paths, and do it after every add_subdirectory, since
# hip-config re-appends on each find_package(hip).
foreach(_hip_target hip::host hip::device)
  if(NOT TARGET ${_hip_target})
    continue()
  endif()
  get_target_property(_hip_link_libs ${_hip_target} INTERFACE_LINK_LIBRARIES)
  if(NOT _hip_link_libs)
    continue()
  endif()
  set(_hip_kept_libs "")
  foreach(_hip_lib IN LISTS _hip_link_libs)
    if(_hip_lib MATCHES "clang_rt" AND NOT EXISTS "${_hip_lib}")
      message(STATUS "[onnx-hipdnn-ep] ${_hip_target}: dropping absent compiler-rt "
                     "builtins ${_hip_lib}")
    else()
      list(APPEND _hip_kept_libs "${_hip_lib}")
    endif()
  endforeach()
  set_property(TARGET ${_hip_target}
    PROPERTY INTERFACE_LINK_LIBRARIES "${_hip_kept_libs}")
endforeach()

# Public C++ headers and canonical C API.
install(DIRECTORY ${CMAKE_SOURCE_DIR}/include/hip
  DESTINATION include
  FILES_MATCHING PATTERN "*.h"
)
install(DIRECTORY ${CMAKE_SOURCE_DIR}/include/hip-c
  DESTINATION include
  FILES_MATCHING PATTERN "*.h"
)

# Preserve both <hip/compiler_api.h> and <compiler_api.h> with -Iinclude/hip.
foreach(header IN ITEMS compiler_api.h compiler_types.h)
  set(canonical "${CMAKE_CURRENT_SOURCE_DIR}/include/hip-c/${header}")
  configure_file("${canonical}" "${CMAKE_CURRENT_BINARY_DIR}/include/hip/${header}" COPYONLY)
  install(FILES "${canonical}" DESTINATION include/hip)
endforeach()

# Python wheel packaging (opt-in; defines the 'wheel' target). Added last so the
# EP target (morphizen_CORE_DYNAMIC_UNIQUE_ID, from deps.cmake) exists. The JIT
# compiler is linked into that target, so there is no separate compiler library
# to stage.
if(BUILD_PYTHON_WHEEL)
  add_subdirectory(python)
endif()
