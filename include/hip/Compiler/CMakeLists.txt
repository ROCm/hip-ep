##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# Keep the old rocMLIR compiler include paths in the build and install trees.
# Only headers that existed before they moved under RocMlir need these aliases.
foreach(header IN ITEMS
    AdaptiveBenchmark.h
    RocMlirArtifactTarget.h
    RocMlirAutotune.h
    RocMlirKernelCompiler.h)
  set(alias "${CMAKE_CURRENT_BINARY_DIR}/${header}")
  file(GENERATE OUTPUT "${alias}" CONTENT "#include \"hip/Compiler/RocMlir/${header}\"\n")
  install(FILES "${alias}" DESTINATION include/hip/Compiler)
endforeach()
