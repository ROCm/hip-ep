/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_COMPILER_BATCH_INDEPENDENCE_H
#define HIP_COMPILER_BATCH_INDEPENDENCE_H

#include <string>

namespace hip::compiler {

/// Whether a batch of the ONNX-dialect model `onnxBytecode` (MorphiZen's
/// serialized graph) may run padded up to a larger compiled batch: no op mixes
/// the samples carried at dim 0 of its dynamic-batch inputs
/// (mlir::hip::isBatchIndependent). When false, `reason` says why, including
/// a parse failure. Kept free of MLIR headers for the EP's level-1 pass.
bool isBatchIndependent(const std::string &onnxBytecode, std::string &reason);

} // namespace hip::compiler

#endif // HIP_COMPILER_BATCH_INDEPENDENCE_H
