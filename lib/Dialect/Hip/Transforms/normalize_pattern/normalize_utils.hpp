/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- normalize_utils.hpp - helpers shared by the hip-normalize patterns -===//
#pragma once

#include <cstdint>

namespace mlir::hip::normalize {

/// hip.add/sub/mul/div/max/min/and/or/equal/less/mod lower through the 4-D
/// shape-passing broadcast ABI; hip.pow, hip.sqrt and hip.reciprocal pass an
/// element count and take any rank.
inline constexpr int64_t kMaxElementwiseRank = 4;

} // namespace mlir::hip::normalize
