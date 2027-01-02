/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_DIALECT_TRANSFORMS_ROCMLIRELEMENTWISE_H
#define HIP_DIALECT_TRANSFORMS_ROCMLIRELEMENTWISE_H

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include <mlir/IR/PatternMatch.h>

namespace mlir::hip {

// Replaces `op` with the ops of its body, placed where `op` was.
void inlineRocMlirElementwise(RocMlirElementwiseOp op, RewriterBase &rewriter);

// Groups `ops`, which sit in one block, into one hip.rocmlir_elementwise op
// after the last of them. A value read outside `ops` becomes a result. Returns
// null and leaves the ops unchanged when they cannot form a module.
RocMlirElementwiseOp groupIntoRocMlirElementwise(ArrayRef<Operation *> ops,
                                                 RewriterBase &rewriter);

// Whether `ops`, with `results` read outside them, are worth a rocMLIR kernel
// of their own and rocMLIR takes them. A static reshape is a free view on the
// host, so the kernel needs two other ops to save a launch, and each op must
// lower inside it (isTosaLowerableInKernel, the rule the grouping uses, or
// isTosaLowerableByteBool): a u8 Max or Min, for one, has no HIP kernel to
// fall back to. The elementwise pipeline of rocMLIR cannot store a result that
// only transposes a kernel argument (through reshapes) next to other results;
// such a group stays on the host.
bool formsElementwiseKernel(ArrayRef<Operation *> ops, ValueRange results);

// Once every anchor of `block` has its kernel: groups the ops that give an
// ONNX BOOL (ui8) with the pointwise ops around them, where that saves a
// launch. Such a group takes in the modules that are left, each one whole;
// the other modules stay as they are. A group that would not form a kernel, or
// that would keep another module from forming one, is not made.
void regroupWithByteBool(Block &block, RewriterBase &rewriter);

} // namespace mlir::hip

#endif // HIP_DIALECT_TRANSFORMS_ROCMLIRELEMENTWISE_H
