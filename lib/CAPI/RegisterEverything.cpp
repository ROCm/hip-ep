/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip-c/RegisterEverything.h"

#include "hip/InitAllPasses.h"

#include "mlir/CAPI/IR.h"

void mlirHipRegisterAllDialects(MlirDialectRegistry registry) {
  mlir::DialectRegistry &cppRegistry = *unwrap(registry);
  hip::compiler::dispatchPluginRegistrationsOnce();
  hip::compiler::registerAllDialects(cppRegistry);
  for (auto registerFn : hip::compiler::pluginDialectRegistrations())
    registerFn(cppRegistry);
}

void mlirHipRegisterAllPasses(void) {
  hip::compiler::dispatchPluginRegistrationsOnce();
  hip::compiler::registerAllPasses();
}
