/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_DEPTHWISE_WINDOW_ABI_H
#define HIP_DEPTHWISE_WINDOW_ABI_H

#include <cstdint>
#include <utility>

// The 2-D depthwise convolutions that conv_depthwise_window_kernel
// (conv_kernel.hip) computes. The rocMLIR fusion leaves such a convolution to
// the runtime, so both sides read the coverage from here.

namespace hipdnn::abi {

// The kernel is built for each of these square filter sizes.
using DepthwiseWindowSizes = std::integer_sequence<int, 3, 5, 7, 9, 11>;

// Each work-group computes one square output tile with this side.
constexpr int kDepthwiseWindowTile = 8;

template <int... Sizes>
constexpr bool isDepthwiseWindowSize(int64_t size,
                                     std::integer_sequence<int, Sizes...>) {
  return ((size == Sizes) || ...);
}

constexpr bool depthwiseWindowCovers(int64_t kernelH, int64_t kernelW,
                                     int64_t strideH, int64_t strideW,
                                     int64_t dilationH, int64_t dilationW) {
  return kernelH == kernelW && strideH == 1 && strideW == 1 && dilationH == 1 &&
         dilationW == 1 &&
         isDepthwiseWindowSize(kernelH, DepthwiseWindowSizes{});
}

} // namespace hipdnn::abi

#endif // HIP_DEPTHWISE_WINDOW_ABI_H
