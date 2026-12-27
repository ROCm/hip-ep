/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_DIALECT_TRANSFORMS_ROCMLIRATTENTIONREGION_H
#define HIP_DIALECT_TRANSFORMS_ROCMLIRATTENTIONREGION_H

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/IR/PatternMatch.h"

namespace mlir {
namespace hip {

/// Replaces `op` with the ops of its body, placed where `op` was. A constant
/// that the body holds as a copy of one in front of `op` is that constant
/// again.
void inlineRocMlirAttention(RocMlirAttentionOp op, RewriterBase &rewriter);

} // namespace hip
} // namespace mlir

#endif // HIP_DIALECT_TRANSFORMS_ROCMLIRATTENTIONREGION_H
