/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- Limits.h - What the ggml-to-hip conversion takes of an operation ---===//
//
// Bounds the ggml-to-hip conversion puts on an operation beyond its types,
// which libhipep_backend asks too before it hands the compiler a split
// (lib/HipepBackend/Ops.cpp): a split the compiler would refuse at one node is
// cut there instead.
//
//===----------------------------------------------------------------------===//

#ifndef HIP_CONVERSION_GGMLTOHIP_LIMITS_H
#define HIP_CONVERSION_GGMLTOHIP_LIMITS_H

#include <cstdint>

namespace mlir::hip {

/// Whether hip.top_k selects `k` of each row of `count` elements (negative:
/// not known when compiling) on a path of its own (top_k_kernel.hip): up to
/// 32 in one pass over a row of any length; up to 256 in two from at most
/// 65535 rows of more than two 4096-element chunks whose candidates fit one
/// block; all of a row of more than 256, sorted whole. Any other selection
/// takes one thread per row, far slower than what it would replace.
constexpr bool isFastTopK(int64_t count, int64_t k) {
  if (k <= 0 || (count >= 0 && k > count))
    return false;
  if (k <= 32)
    return true;
  if (count < 0)
    return false;
  if (k == count)
    return count > 256;
  return count > 2 * 4096 && k <= 256 && (count + 4095) / 4096 * k <= 256 * 32;
}

} // namespace mlir::hip

#endif // HIP_CONVERSION_GGMLTOHIP_LIMITS_H
