/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_LIB_CONVERSION_HIPTOTOSA_ATTENTIONTOTOSA_H
#define HIP_LIB_CONVERSION_HIPTOTOSA_ATTENTIONTOTOSA_H

#include "mlir/IR/PatternMatch.h"

namespace mlir::hip {

/// The patterns of convert-hip-to-tosa that convert hip.multi_head_attention
/// and hip.rocmlir_attention into the attention op of TosaAttention.h with
/// TOSA ops around it.
void populateAttentionToTosaPatterns(RewritePatternSet &patterns);

} // namespace mlir::hip

#endif // HIP_LIB_CONVERSION_HIPTOTOSA_ATTENTIONTOTOSA_H
