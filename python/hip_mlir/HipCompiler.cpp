/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// In-process compilation for hip_mlir.compiler. The compiler lives in
// HipPythonCAPI next to the MLIR the bindings use, so a module crosses into it
// as an MlirModule rather than as text.

#include "hip-c/Compiler.h"

#include "mlir/Bindings/Python/Nanobind.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"

#include <stdexcept>
#include <string>

namespace nb = nanobind;

NB_MODULE(_hipCompiler, m) {
  m.doc() = "In-process HIP compiler for the MLIR Python bindings";

  m.def(
      "compile_module",
      [](MlirModule module, const std::string &outputPath, bool native,
         int optLevel) {
        std::string error;
        MlirLogicalResult result = mlirHipCompileModule(
            module, mlirStringRefCreate(outputPath.data(), outputPath.size()),
            native, optLevel,
            [](MlirStringRef message, void *userData) {
              static_cast<std::string *>(userData)->append(message.data,
                                                           message.length);
            },
            &error);
        if (mlirLogicalResultIsFailure(result)) {
          throw std::runtime_error(error);
        }
      },
      nb::arg("module"), nb::arg("output_path"), nb::arg("native") = false,
      nb::arg("opt_level") = 2,
      "Compiles the module into a per-model artifact at output_path.");
}
