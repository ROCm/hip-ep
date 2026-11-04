##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# The hip_mlir Python package: MLIR's Python bindings rebuilt from MLIR's
# declared sources under the `hip_mlir.` prefix, plus the HIP dialect. It
# follows mlir/examples/standalone/python and does not modify or import the
# upstream `mlir` package.
if(NOT TARGET MLIRPythonSources.Core)
  message(FATAL_ERROR
    "BUILD_HIP_MLIR_PYTHON=ON but MLIR's Python sources were not declared. They are "
    "enabled with MLIR_ENABLE_BINDINGS_PYTHON in cmake/deps.cmake.")
endif()

include(MLIRDetectPythonEnv)
mlir_configure_python_dev_packages()
include(AddMLIRPython)

set(_hip_mlir_build_root "${HIP_PYTHON_PACKAGES_DIR}/hip_mlir")
set(_hip_mlir_install_root "python_packages/hip_mlir")

# Every extension and the core support library resolve capsules and modules
# through this prefix (hip_mlir.ir, not mlir.ir).
add_compile_definitions("MLIR_PYTHON_PACKAGE_PREFIX=hip_mlir.")

# Shadows the `mlir` cache value in this directory.
# - add_mlir_python_extension compiles extensions with this variable and with
#   its domain argument. The core support library gets only the argument.
# - Both must name the same domain, or _mlir cannot link the support library.
set(MLIR_BINDINGS_PYTHON_NB_DOMAIN hip_mlir)

declare_mlir_python_sources(HipPythonSources)

# hip_mlir.dialects.hip: op classes from HipOps.td (-gen-python-op-bindings).
declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT HipPythonSources
  ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}"
  TD_FILE dialects/HipOps.td
  SOURCES dialects/hip.py
  DIALECT_NAME hip
)

# hip_mlir._mlir_libs._hipDialects: HIP types, imported by hip_mlir.dialects.hip.
declare_mlir_python_extension(HipPythonSources.hip.Extension
  MODULE_NAME _hipDialects
  ADD_TO_PARENT HipPythonSources.hip
  SOURCES DialectHip.cpp
  EMBED_CAPI_LINK_LIBS HipCAPI
)

# hip_mlir._mlir_libs._site_initialize_0: registers HIP dialects and passes
# when hip_mlir._mlir_libs is first imported.
declare_mlir_python_extension(HipPythonSources.SiteInitialize
  MODULE_NAME _site_initialize_0
  ADD_TO_PARENT HipPythonSources
  SOURCES SiteInitialize.cpp
  EMBED_CAPI_LINK_LIBS HipCAPI
)

# hip_mlir.compiler and hip_mlir.runtime. Each imports its extension on first
# use, so importing hip_mlir.ir loads neither.
declare_mlir_python_sources(HipPythonSources.Execution
  ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}"
  ADD_TO_PARENT HipPythonSources
  SOURCES
    compiler.py
    runtime.py
)

# hip_mlir._mlir_libs._hipCompiler: compiles a module in this process. The
# compiler is part of HipCAPI, so it uses the same MLIR as the bindings and the
# module is passed as an MlirModule.
declare_mlir_python_extension(HipPythonSources.Compiler
  MODULE_NAME _hipCompiler
  ADD_TO_PARENT HipPythonSources
  SOURCES HipCompiler.cpp
  EMBED_CAPI_LINK_LIBS HipCAPI
)

# hip_mlir._mlir_libs._hipRuntime: loads and runs artifacts with the EP's
# loader (LoadedArtifact and LlvmIrJit).
# - It uses no MLIR API and statically links its own LLVM for the JIT.
# - Its libraries link to the extension target below, not here. This sources
#   target is exported with MLIR's targets and cannot reference libraries
#   outside that export set.
declare_mlir_python_extension(HipPythonSources.Runtime
  MODULE_NAME _hipRuntime
  ADD_TO_PARENT HipPythonSources
  SOURCES HipRuntime.cpp
)

# _site_initialize_0 registers every dialect the HIP compiler uses, so
# upstream's _mlirRegisterEverything is left out. The upstream dialect modules
# are the ones HIP IR is built from.
set(_hip_mlir_sources
  HipPythonSources
  MLIRPythonSources.Core
  MLIRPythonSources.Dialects.builtin
  MLIRPythonSources.Dialects.func
  MLIRPythonSources.Dialects.arith
  MLIRPythonSources.Dialects.memref
  MLIRPythonSources.Dialects.scf
  MLIRPythonSources.Dialects.cf
  MLIRPythonSources.Dialects.tensor
)

# The one DSO through which every extension in the package reaches the C API.
# The core's rewrite module needs MLIRCAPITransforms, which upstream's package
# only pulls in through _mlirRegisterEverything.
add_mlir_python_common_capi_library(HipPythonCAPI
  INSTALL_COMPONENT HipPythonModules
  INSTALL_DESTINATION "${_hip_mlir_install_root}/_mlir_libs"
  OUTPUT_DIRECTORY "${_hip_mlir_build_root}/_mlir_libs"
  RELATIVE_INSTALL_ROOT "../../.."
  DECLARED_SOURCES ${_hip_mlir_sources}
  EMBED_LIBS MLIRCAPITransforms
)

add_mlir_python_modules(HipPythonModules
  ROOT_PREFIX "${_hip_mlir_build_root}"
  INSTALL_PREFIX "${_hip_mlir_install_root}"
  DECLARED_SOURCES ${_hip_mlir_sources}
  COMMON_CAPI_LINK_LIBS HipPythonCAPI
)

set(_hip_runtime_extension HipPythonModules.extension._hipRuntime.dso)
target_link_libraries(${_hip_runtime_extension} PRIVATE morphizen-custom-op-mlir)
target_include_directories(${_hip_runtime_extension} PRIVATE
  ${CMAKE_SOURCE_DIR}/backend-mlir-compiler/custom-op-mlir/src
)
# Output buffers must be device memory on GPU builds. Mock builds run CPU stubs
# that write host buffers, as in hip-test.
if(HIPDNN_EP_LINK_HIP_HOST)
  find_package(hip CONFIG REQUIRED)
  target_link_libraries(${_hip_runtime_extension} PRIVATE hip::host)
  target_compile_definitions(${_hip_runtime_extension} PRIVATE
    HIPDNN_EP_LINK_HIP_HOST=1)
endif()
# LlvmIrJit loads custom_kernels_<arch> by an explicit path in the directory of
# the module that contains it, which is _mlir_libs, so a copy has to sit there
# in both the build and the install tree.
if(HIPDNN_EP_LOAD_KERNEL_DLLS)
  foreach(_arch IN LISTS HIP_ARCHITECTURES)
    if(TARGET custom_kernels_${_arch})
      add_dependencies(${_hip_runtime_extension} custom_kernels_${_arch})
      add_custom_command(TARGET ${_hip_runtime_extension} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "$<TARGET_FILE:custom_kernels_${_arch}>"
          "$<TARGET_FILE_DIR:${_hip_runtime_extension}>"
        VERBATIM)
      install(FILES "$<TARGET_FILE:custom_kernels_${_arch}>"
        COMPONENT HipPythonModules
        DESTINATION "${_hip_mlir_install_root}/_mlir_libs")
    endif()
  endforeach()
endif()
