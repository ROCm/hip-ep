/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once

#include "metadata.pb.h"

namespace mlir_compilation {

// A missing setting is not evidence that the compiler protected caller pools.
inline bool matchesPoolDomainPolicy(const mlir_metadata::Metadata &metadata,
                                    bool resolutionDisabled) {
  return metadata.has_pool_domain_resolution_disabled() &&
         metadata.pool_domain_resolution_disabled() == resolutionDisabled;
}

} // namespace mlir_compilation
