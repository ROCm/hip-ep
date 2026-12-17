/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- qdq_norm_softmax_fusion.hpp - fold Q/DQ into softmax and norms -----===//
//
// Fold the DequantizeLinear in front of, and the QuantizeLinear behind, a
// softmax or a skip layer norm into one op, so the 8-bit tensors are read and
// written once instead of making a round trip through fp32:
//
//   DequantizeLinear -> hip.miopen.softmax -> QuantizeLinear   hip.qsoftmax
//   DequantizeLinear(skip) -> hip.skip_layer_norm -> [QuantizeLinear]
//                                                     hip.qskip_layer_norm
//
// Before/After IR: qdq_norm_softmax_fusion.cpp.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populateQdqNormSoftmaxFusionPatterns(mlir::RewritePatternSet &patterns,
                                          mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
