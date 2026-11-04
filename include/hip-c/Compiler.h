/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_C_COMPILER_H
#define HIP_C_COMPILER_H

#include "mlir-c/IR.h"
#include "mlir-c/Support.h"

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Compiles `module` into a per-model artifact at `outputPath`, with the
/// pipeline and backend of the Execution Provider.
///
/// - `module` holds ONNX IR or HIP tensor IR, and is left unchanged.
/// - The compiler works on a copy in a separate context. The copy is named
///   after the artifact's file stem unless the module already has a name.
/// - Constants go next to the artifact, as `<name>.constants.bin`.
/// - `native` selects a .dll/.so instead of LLVM bitcode.
/// - On failure, `errorCallback` (when non-null) receives the message. MLIR
///   diagnostics go to stderr.
///
/// Example: compiling an unnamed module to "out/model.bc" writes
/// out/model.bc and out/model.constants.bin.
MLIR_CAPI_EXPORTED MlirLogicalResult mlirHipCompileModule(
    MlirModule module, MlirStringRef outputPath, bool native, int optLevel,
    MlirStringCallback errorCallback, void *userData);

#ifdef __cplusplus
}
#endif

#endif // HIP_C_COMPILER_H
