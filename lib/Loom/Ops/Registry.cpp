/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Every operator this build compiles with Loom. A new operator adds its
// registration here (and its declaration in Providers.h), and nothing else
// outside lib/Loom/Ops/<Name>.

#include "OperatorProvider.h"
#include "Providers.h"

namespace mlir::hip::loom {

const OperatorRegistry &getOperatorRegistry() {
  static const OperatorRegistry registry = [] {
    OperatorRegistry providers;
    registerPackedMatmulProvider(providers);
    return providers;
  }();
  return registry;
}

} // namespace mlir::hip::loom
