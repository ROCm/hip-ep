/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- pack_elementwise_rank.hpp - elementwise rank packing ---------------===//
//
// hip.add/sub/mul/div/max/min/and/or/equal/less/mod take rank <= 4. One of
// static rank above 4 becomes the same op on contiguous axis groups, with
// tensor.collapse_shape around the operands and the destination and
// tensor.expand_shape around the result:
//
//   Before: hip.add ins(tensor<2x3x4x5x6x7xf32>, tensor<2x3x4x5x6x7xf32>)
//   After:  hip.add ins(tensor<2x3x4x210xf32>, tensor<2x3x4x210xf32>)
//           tensor.expand_shape -> tensor<2x3x4x5x6x7xf32>
//
// A dynamic rank above 4 or a broadcast with no safe grouping stays.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace mlir::hip::normalize {

void populatePackElementwiseRankPattern(RewritePatternSet &patterns);

} // namespace mlir::hip::normalize
