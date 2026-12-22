/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- conv1x1_channels_last_input.hpp - 1x1 conv of a channels-last input ===//
//
// An fp16 1x1 `hip.conv` (unit stride, no padding or dilation, one group)
// whose only input is a channels-last tensor moved to channels-first by a
// `hip.transpose` reads the channels-last tensor directly instead
// (`input_channels_last`), and the transpose goes away. The runtime then runs
// the convolution as one GEMM that reads the input transposed, or transposes
// it into scratch and runs the convolution as before.
//
// Before/After IR: conv1x1_channels_last_input.cpp.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populateConv1x1ChannelsLastInputPattern(mlir::RewritePatternSet &patterns,
                                             mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
