/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_LOOM_HOST_LAUNCH_EXPORT_H
#define HIP_LOOM_HOST_LAUNCH_EXPORT_H

#include "loom/ir/module.h"
#include <cstdint>
#include <string>
#include <vector>

// Compiler-only interchange for Loom's pure host issue functions. All functions
// take the same issue scalars; the export evaluates them in order and returns
// their results concatenated, followed by |constants|. Value ordinals follow
// inputs, then operation results in definition order. This is never
// interpreted by the execution runtime.
std::string exportHostLaunch(const loom_module_t *module,
                             const std::vector<loom_op_t *> &functions,
                             const std::vector<int64_t> &constants);

#endif
