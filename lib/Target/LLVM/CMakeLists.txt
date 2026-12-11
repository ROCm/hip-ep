##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

message(STATUS "Building Target LLVM Library")

# Create target LLVM library. The embedded runtime.bc (runtime_bc_data) is
# provided by the shared runtime-bc-embed lib (lib/Runtime) so the bytes are
# generated once and shared with the EP/JIT consumer; LLVMBackend.cpp's extern
# reference pulls the embed object into the final binary.
set(_hip_target_llvm_sources LLVMBackend.cpp)
# DLLLinker and in-process lld exist only for the opt-in native artifact path.
if(HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS)
  list(APPEND _hip_target_llvm_sources DLLLinker.cpp)
endif()
add_library(HipTargetLLVM STATIC ${_hip_target_llvm_sources})

if(TARGET runtime-bc-embed)
    target_link_libraries(HipTargetLLVM PUBLIC runtime-bc-embed)
endif()

# Link LLVM components.
#
# When native artifacts are enabled, DLLLinker.cpp's Windows path invokes
# lld::lldMain in-process with the COFF driver. The Linux path uses a
# `clang++ -shared` subprocess instead (see linkDLL_Linux), so it pulls in no
# in-process lld libs. The COFF driver, lldCOFF/lldCommon, and the
# WindowsDriver/WindowsManifest/LibDriver transitives are therefore
# Windows-only, and only linked when HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS=ON.
# Bitcode emission and the O2 pipeline. Host codegen, the bitcode linker, and
# lld are native-artifact only; the default JIT path links its own codegen via
# morphizen-custom-op-mlir.
set(_hip_llvm_components
  Support
  Core
  IRReader
  BitWriter
  Passes
  Target
  TargetParser
)
if(HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS)
  list(APPEND _hip_llvm_components
    # Code generation (required by both lldCOFF and lldELF)
    CodeGen
    SelectionDAG
    AsmPrinter
    BinaryFormat
    MC
    MCParser

    # X86 backend
    X86CodeGen
    X86AsmParser
    X86Desc
    X86Info

    # Linker support
    Linker

    # LTO and option parsing (required by both lldCOFF and lldELF)
    LTO
    Option
  )
endif()
llvm_map_components_to_libnames(llvm_libs ${_hip_llvm_components})

set(lld_libs "")
set(LLVM_DTLTO_LIB "")
if(HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS)
  if(WIN32)
    # Windows COFF-only LLVM components needed by lldCOFF.
    llvm_map_components_to_libnames(llvm_libs_coff
        WindowsDriver
        WindowsManifest
        LibDriver
    )
    list(APPEND llvm_libs ${llvm_libs_coff})
  endif()

  # LLD: Windows only (Linux uses clang++ driver subprocess). Prefer
  # in-tree targets, then find_package(LLD CONFIG) (apt.llvm.org / IMPORTED
  # targets); fall back to find_library for legacy trees that omit
  # LLDConfig.cmake.
  if(WIN32)
    if(TARGET lldCOFF AND TARGET lldCommon)
      # In-tree LLVM/LLD build (no external prefix): the LLD libraries already
      # exist as real targets in this same build. find_package(LLD CONFIG)
      # would resolve the build-tree export package, whose LLDTargets.cmake is
      # an export()-generated file that CMake refuses to include(). Use the
      # existing targets directly.
      message(STATUS "Using in-tree LLD targets (lldCommon, lldCOFF)")
      set(lld_libs lldCommon lldCOFF)
    else()
      find_package(LLD CONFIG QUIET)
      if(LLD_FOUND)
        message(STATUS "Found LLD via CONFIG package: ${LLD_DIR}")
        set(lld_libs lldCommon lldCOFF)
      else()
        message(STATUS "LLD CONFIG package not found; falling back to find_library")
        find_library(LLD_COFF_LIB NAMES lldCOFF PATHS ${LLVM_LIBRARY_DIRS} REQUIRED)
        find_library(LLD_COMMON_LIB NAMES lldCommon PATHS ${LLVM_LIBRARY_DIRS} REQUIRED)
        list(APPEND lld_libs ${LLD_COFF_LIB} ${LLD_COMMON_LIB})
      endif()
    endif()
  endif()

  # LLVMDTLTO was split from LLVMLTO in LLVM 22.1; link it when present.
  # Prefer the target: an in-tree LLVM defines it before the library file
  # exists, and an installed LLVM package imports it.
  if(TARGET LLVMDTLTO)
    set(LLVM_DTLTO_LIB LLVMDTLTO)
  else()
    # find_library() does not search while a normal variable of the same name
    # is set (CMP0125), so drop the empty default above first.
    unset(LLVM_DTLTO_LIB)
    find_library(LLVM_DTLTO_LIB NAMES LLVMDTLTO PATHS ${LLVM_LIBRARY_DIRS})
  endif()
endif()

# Link against required libraries
target_link_libraries(HipTargetLLVM PUBLIC
  MLIRIR
  MLIRSupport
  MLIRTargetLLVMIRExport
  MLIRLLVMToLLVMIRTranslation
  MLIRBuiltinToLLVMIRTranslation
  ${llvm_libs}
  ${lld_libs}
  $<$<BOOL:${LLVM_DTLTO_LIB}>:${LLVM_DTLTO_LIB}>
)

# Bake the clang++ path used by DLLLinker.cpp's Linux subprocess link.
# DLLLinker has a PATH fallback if the baked path is stale (e.g. CI build
# deployed to a host with clang elsewhere). clang++ (not bare clang) — the
# driver auto-pulls libstdc++ which the generated model object needs for
# __cxa_begin_catch / __cxa_rethrow.
if(HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS AND NOT WIN32)
    if(TARGET clang)
        # In-tree (from-source) LLVM: the clang/lld .exe are not present at
        # configure time, so find_program can't see them and would fall back to
        # a system clang (defeating the self-contained from-source build). We
        # know where the driver lands, so bake that path. clang itself is built
        # because lib/Runtime's bitcode step depends on the in-tree clang target;
        # lld is forced to build by deps.cmake (a standalone ALL target, kept out
        # of any install/export set). Mirrors lib/Runtime's in-tree-target use.
        set(HIPDNN_CLANG_EXECUTABLE "${LLVM_TOOLS_BINARY_DIR}/clang++")
        message(STATUS "Using in-tree clang++ for runtime DLL linking: ${HIPDNN_CLANG_EXECUTABLE}")
    else()
        # Prebuilt / installed LLVM (find_package path, incl. CI's llvm-install):
        # the clang++ binary already exists, so resolve it now. HINTS scope the
        # search to the LLVM tree we configure against.
        find_program(HIPDNN_CLANG_EXECUTABLE NAMES clang++
            HINTS
                ${LLVM_BINARY_DIR}/bin
                ${LLVM_TOOLS_BINARY_DIR}
        )
        if(HIPDNN_CLANG_EXECUTABLE)
            message(STATUS "Found clang++ for runtime DLL linking: ${HIPDNN_CLANG_EXECUTABLE}")
        endif()
    endif()
    if(HIPDNN_CLANG_EXECUTABLE)
        target_compile_definitions(HipTargetLLVM PRIVATE
            HIPDNN_CLANG_PATH="${HIPDNN_CLANG_EXECUTABLE}"
            HIPDNN_LLVM_MAJOR=${LLVM_VERSION_MAJOR})
    else()
        message(WARNING
            "clang not found at configure time; runtime DLL linking will "
            "rely on PATH lookup at execution time.")
    endif()
endif()

# Set folder for IDE organization
set_target_properties(HipTargetLLVM PROPERTIES FOLDER "mlir/Target")
