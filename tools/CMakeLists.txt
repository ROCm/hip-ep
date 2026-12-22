##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

if(HIPDNN_EP_BUILD_GGML)
  # Generates the ggml dialect's parameter traversals (include/hip/Dialect/Ggml).
  add_subdirectory(ggml-tblgen)
endif()
# Generates the runtime part of the artifact ABI fingerprint from runtime.bc.
add_subdirectory(hip-abi-fingerprint)
add_subdirectory(hip-mlir-opt)
add_subdirectory(hip-compiler)
# hip-rocmlir-compiler links the rocMLIR (rocmlirTriton) C++ API directly, so it
# is only built when that dependency is present in-tree.
if(ENABLE_ROCMLIRTRITON)
  add_subdirectory(hip-rocmlir-compiler)
endif()

# hip-inspect parses the IR with `llvm::parseBitcodeFile` and reads
# the `@__metadata_json` global directly -- no JIT, no GPU dependency.
add_subdirectory(hip-inspect)

# hip-test is dual-format (bitcode via LlvmIrJit, native .dll/.so via
# morphizen::Plugin), using the same loaders the EP uses at runtime.
add_subdirectory(hip-test)

# Optional CPU-generated experimental codec assets.
add_subdirectory(turboquant)
