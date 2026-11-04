##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# C API for the HIP dialect, compiler registration, and in-process compilation,
# consumed by the hip_mlir Python package (python/hip_mlir embeds it into
# HipPythonCAPI).
# DISABLE_INSTALL keeps it out of the MLIRTargets export set, which cannot
# reference LibHipCompiler.
add_mlir_public_c_api_library(HipCAPI
  Compiler.cpp
  Dialects.cpp
  RegisterEverything.cpp

  DISABLE_INSTALL

  LINK_LIBS PUBLIC
  LibHipCompiler
)

if(MSVC)
  # InitAllPasses.h instantiates the full dialect and pass registry in this TU,
  # which exceeds the default COFF section limit (fatal error C1128).
  set_source_files_properties(RegisterEverything.cpp PROPERTIES
    COMPILE_OPTIONS "/bigobj")
endif()
