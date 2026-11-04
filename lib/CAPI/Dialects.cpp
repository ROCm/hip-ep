/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip-c/Dialects.h"

#include "hip/Dialect/IR/HipDialect.h"

#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Registration.h"
#include "mlir/CAPI/Support.h"

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(Hip, hip, mlir::hip::HipDialect)

//===----------------------------------------------------------------------===//
// ContextType
//===----------------------------------------------------------------------===//

bool mlirTypeIsAHipContextType(MlirType type) {
  return llvm::isa<mlir::hip::ContextType>(unwrap(type));
}

MlirTypeID mlirHipContextTypeGetTypeID(void) {
  return wrap(mlir::hip::ContextType::getTypeID());
}

MlirType mlirHipContextTypeGet(MlirContext ctx) {
  return wrap(mlir::hip::ContextType::get(unwrap(ctx)));
}
