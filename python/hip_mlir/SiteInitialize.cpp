/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip_mlir._mlir_libs imports `_site_initialize_<i>` modules when it is first
// imported (for example by hip_mlir.ir). It calls register_dialects on the
// registry that every new Context appends, so HIP needs no explicit
// registration call in user code.

#include "hip-c/RegisterEverything.h"

#include "mlir/Bindings/Python/Nanobind.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"

NB_MODULE(_site_initialize_0, m) {
  m.doc() = "HIP dialect and pass registration for the MLIR Python bindings";

  m.def("register_dialects", [](MlirDialectRegistry registry) {
    mlirHipRegisterAllDialects(registry);
  });

  // The bindings serve tests and tools that build small modules. A per-Context
  // thread pool sized to the host only adds startup cost and oversubscribes
  // parallel lit runs. A Context can opt in with enable_multithreading(True).
  m.attr("disable_multithreading") = true;

  mlirHipRegisterAllPasses();
}
