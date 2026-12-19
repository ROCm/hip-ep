/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_TRANSFORMS_POOLMETADATA_H
#define HIP_TRANSFORMS_POOLMETADATA_H

#include "llvm/ADT/StringRef.h"

namespace mlir::hip {

// The per-function summary written by PoolAllocs. Conflict resolution drops
// stale copies; metadata collection publishes only the entry's summary.
inline constexpr llvm::StringLiteral kPoolMetadataAttrs[] = {
    "hipdnn.pool_size",    "hipdnn.buffer_count", "hipdnn.buffer_offsets",
    "hipdnn.domain_count", "hipdnn.pool_sizes",   "hipdnn.buffer_domains"};

} // namespace mlir::hip

#endif // HIP_TRANSFORMS_POOLMETADATA_H
