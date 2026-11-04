/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// HIP dialect types for hip_mlir.dialects.hip. mlir_type_subclass derives from
// the hip_mlir.ir.Type Python class through C API capsules, so this module
// only depends on the C API, not on the core extension's C++ classes.

#include "hip-c/Dialects.h"

#include "mlir/Bindings/Python/Nanobind.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"

namespace nb = nanobind;
using mlir::python::nanobind_adaptors::mlir_type_subclass;

NB_MODULE(_hipDialects, m) {
  m.doc() = "HIP dialect types for the MLIR Python bindings";

  mlir_type_subclass(m, "ContextType", mlirTypeIsAHipContextType,
                     mlirHipContextTypeGetTypeID)
      .def_classmethod(
          "get",
          [](const nb::object &cls, MlirContext context) {
            return cls(mlirHipContextTypeGet(context));
          },
          nb::arg("cls"), nb::arg("context").none() = nb::none(),
          "Returns the !hip.context type.");
}
