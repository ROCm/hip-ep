/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_DEPTHWISE_WINDOW_ABI_H
#define HIP_DEPTHWISE_WINDOW_ABI_H

#include <cstdint>
#include <string_view>
#include <utility>

// What conv_depthwise_window_kernel (conv_kernel.hip) computes: 2-D depthwise
// convolutions with one of these square filters, unit stride and dilation, in
// f16 or f32. The rocMLIR fusion leaves such a convolution to the runtime, so
// both sides read the sizes and the GPU from here.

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

constexpr bool isDepthwiseWindowSize(int64_t size) {
  return isDepthwiseWindowSize(size, DepthwiseWindowSizes{});
}

// Whether the runtime uses the kernel on this GPU. A parameter set with
// DepthwiseWindowParams (ConvLayoutParams.cpp) needs its GPU listed here. An
// arch name may carry feature suffixes ("gfx1151:xnack-").
constexpr bool isDepthwiseWindowArch(std::string_view arch) {
  return arch.substr(0, arch.find(':')) == "gfx1151";
}

} // namespace hipdnn::abi

#endif // HIP_DEPTHWISE_WINDOW_ABI_H
