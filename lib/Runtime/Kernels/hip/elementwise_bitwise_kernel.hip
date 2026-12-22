/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/bitwise_abi.h"
#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace {

struct BroadcastLayout {
  int rank;
  uint64_t dims[HIP_BITWISE_MAX_BROADCAST_RANK];
  uint64_t aStrides[HIP_BITWISE_MAX_BROADCAST_RANK];
  uint64_t bStrides[HIP_BITWISE_MAX_BROADCAST_RANK];
};

// Signed and unsigned tensors have identical bitwise semantics at each width.
template <typename T, int Kind, bool Broadcast>
__global__ void bitwiseKernel(const T *a, const T *b, T *out, uint64_t count,
                              BroadcastLayout layout) {
  uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  uint64_t step = uint64_t(gridDim.x) * blockDim.x;
  for (; i < count; i += step) {
    uint64_t ai = i, bi = i;
    if constexpr (Broadcast) {
      ai = bi = 0;
      uint64_t index = i;
      for (int d = layout.rank - 1; d >= 0; --d) {
        uint64_t coord = index % layout.dims[d];
        index /= layout.dims[d];
        ai += coord * layout.aStrides[d];
        bi += coord * layout.bStrides[d];
      }
    }

    if constexpr (Kind == HIP_BITWISE_NOT)
      out[i] = static_cast<T>(~a[ai]);
    else if constexpr (Kind == HIP_BITWISE_AND)
      out[i] = a[ai] & b[bi];
    else if constexpr (Kind == HIP_BITWISE_OR)
      out[i] = a[ai] | b[bi];
    else if constexpr (Kind == HIP_BITWISE_XOR)
      out[i] = a[ai] ^ b[bi];
  }
}

template <typename T, int Kind>
int launch(hipStream_t stream, const void *a, const void *b, void *out,
           uint64_t count, const BroadcastLayout &layout) {
  constexpr unsigned blockSize = 256;
  unsigned blocks = static_cast<unsigned>(
      std::min<uint64_t>(1 + (count - 1) / blockSize, 65535));
  auto x = static_cast<const T *>(a);
  auto y = static_cast<const T *>(b);
  auto dst = static_cast<T *>(out);
  (void)hipGetLastError();
  if constexpr (Kind != HIP_BITWISE_NOT) {
    if (layout.rank != 0) {
      hipLaunchKernelGGL(HIP_KERNEL_NAME(bitwiseKernel<T, Kind, true>),
                         dim3(blocks), dim3(blockSize), 0, stream, x, y, dst,
                         count, layout);
      return hipGetLastError();
    }
  }
  hipLaunchKernelGGL(HIP_KERNEL_NAME(bitwiseKernel<T, Kind, false>),
                     dim3(blocks), dim3(blockSize), 0, stream, x, y, dst, count,
                     layout);
  return hipGetLastError();
}

template <int Kind>
int launchByWidth(hipStream_t stream, const void *a, const void *b, void *out,
                  uint64_t count, const BroadcastLayout &layout,
                  int32_t elementBytes) {
  switch (elementBytes) {
  case 1:
    return launch<uint8_t, Kind>(stream, a, b, out, count, layout);
  case 2:
    return launch<uint16_t, Kind>(stream, a, b, out, count, layout);
  case 4:
    return launch<uint32_t, Kind>(stream, a, b, out, count, layout);
  case 8:
    return launch<uint64_t, Kind>(stream, a, b, out, count, layout);
  default:
    return hipErrorInvalidValue;
  }
}

} // namespace

extern "C" int hip_elementwise_bitwise(void *stream, const void *a,
                                       const void *b, void *output,
                                       const int64_t *aShape,
                                       const int64_t *bShape,
                                       const int64_t *outShape, int64_t rank,
                                       int32_t elementBytes, int32_t kind) {
  const bool unary = kind == HIP_BITWISE_NOT;
  if (kind < HIP_BITWISE_AND || kind > HIP_BITWISE_NOT ||
      (elementBytes != 1 && elementBytes != 2 && elementBytes != 4 &&
       elementBytes != 8) ||
      rank < 0 || (!unary && rank > HIP_BITWISE_MAX_BROADCAST_RANK) ||
      (rank != 0 && (!aShape || !outShape || (!unary && !bShape))))
    return hipErrorInvalidValue;

  bool empty = false, broadcast = false;
  for (int64_t d = 0; d < rank; ++d) {
    int64_t aDim = aShape[d];
    int64_t bDim = unary ? 1 : bShape[d];
    int64_t outDim = outShape[d];
    // Choosing the non-one dimension rather than max handles 0 with 1.
    if (aDim < 0 || bDim < 0 || (aDim != bDim && aDim != 1 && bDim != 1) ||
        outDim != (aDim == 1 ? bDim : aDim))
      return hipErrorInvalidValue;
    empty |= outDim == 0;
    broadcast |= !unary && (aDim != outDim || bDim != outDim);
  }
  if (empty)
    return hipSuccess;
  if (!a || !output || (!unary && !b))
    return hipErrorInvalidValue;

  BroadcastLayout layout{};
  uint64_t count = 1, aStride = 1, bStride = 1;
  constexpr uint64_t maxBytes = std::numeric_limits<int64_t>::max();
  const uint64_t maxElements = maxBytes / elementBytes;
  if (broadcast)
    layout.rank = static_cast<int>(rank);
  for (int64_t d = rank; d-- > 0;) {
    uint64_t dim = outShape[d];
    if (count > maxElements / dim)
      return hipErrorInvalidValue;
    count *= dim;
    if (broadcast) {
      layout.dims[d] = dim;
      layout.aStrides[d] = aShape[d] == 1 ? 0 : aStride;
      layout.bStrides[d] = bShape[d] == 1 ? 0 : bStride;
      aStride *= aShape[d];
      bStride *= bShape[d];
    }
  }

  auto hipStream = static_cast<hipStream_t>(stream);
  switch (kind) {
  case HIP_BITWISE_AND:
    return launchByWidth<HIP_BITWISE_AND>(hipStream, a, b, output, count,
                                          layout, elementBytes);
  case HIP_BITWISE_OR:
    return launchByWidth<HIP_BITWISE_OR>(hipStream, a, b, output, count, layout,
                                         elementBytes);
  case HIP_BITWISE_XOR:
    return launchByWidth<HIP_BITWISE_XOR>(hipStream, a, b, output, count,
                                          layout, elementBytes);
  case HIP_BITWISE_NOT:
    return launchByWidth<HIP_BITWISE_NOT>(hipStream, a, b, output, count,
                                          layout, elementBytes);
  default:
    return hipErrorInvalidValue;
  }
}
