/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- pack_elementwise_rank.hpp - elementwise rank packing ---------------===//
//
// Pack a static rank > 4 elementwise hip op to rank <= 4; the hip-normalize
// pass description has the rules.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace mlir::hip::normalize {

void populatePackElementwiseRankPattern(RewritePatternSet &patterns);

} // namespace mlir::hip::normalize
