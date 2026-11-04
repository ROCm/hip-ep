/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_C_REGISTEREVERYTHING_H
#define HIP_C_REGISTEREVERYTHING_H

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Inserts the HIP dialect plus every dialect, interface model, and plugin
/// dialect the HIP compiler uses into `registry`.
MLIR_CAPI_EXPORTED void
mlirHipRegisterAllDialects(MlirDialectRegistry registry);

/// Registers the HIP passes and pipelines by name. Safe to call repeatedly.
MLIR_CAPI_EXPORTED void mlirHipRegisterAllPasses(void);

#ifdef __cplusplus
}
#endif

#endif // HIP_C_REGISTEREVERYTHING_H
