/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_C_DIALECTS_H
#define HIP_C_DIALECTS_H

#include "mlir-c/IR.h"
#include "mlir-c/Support.h"

#ifdef __cplusplus
extern "C" {
#endif

MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(Hip, hip);

//===----------------------------------------------------------------------===//
// ContextType
//===----------------------------------------------------------------------===//

MLIR_CAPI_EXPORTED bool mlirTypeIsAHipContextType(MlirType type);

MLIR_CAPI_EXPORTED MlirTypeID mlirHipContextTypeGetTypeID(void);

/// Returns the `!hip.context` type.
MLIR_CAPI_EXPORTED MlirType mlirHipContextTypeGet(MlirContext ctx);

#ifdef __cplusplus
}
#endif

#endif // HIP_C_DIALECTS_H
