/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- conv1x1_transpose_to_matmul.hpp - 1x1 conv read channels-last ------===//
//
// A 1x1 `hip.conv` whose only reader is a `hip.transpose` to channels-last
// ([N, C, S...] -> [N, S..., C]) is a batched GEMM whose result is already in
// the layout the transpose produces:
//
//   hip.conv + hip.transpose -> collapse_shape x2, hip.matmul, expand_shape
//
// The transpose disappears into the matmul's operand flags, and the conv's
// bias rides along in the matmul's epilogue, so the output is written once.
//
// This is the case `patch_embed_conv_to_gemm` declines: a 1x1 conv on its own
// needs a transpose to become a GEMM, while here the graph already pays for
// one and the GEMM absorbs it.
//
// Before/After IR: conv1x1_transpose_to_matmul.cpp.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populateConv1x1TransposeToMatmulPattern(mlir::RewritePatternSet &patterns,
                                             mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
