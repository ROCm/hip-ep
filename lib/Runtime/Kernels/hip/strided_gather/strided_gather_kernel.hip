/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- strided_gather_kernel.hip - any strided read, made dense ----------===//
//
// A GGML view the compiler cannot express as a slice of its storage
// (windows that overlap, strides that do not nest): element
// (i0, i1, i2, i3) of the dense result, outermost first, is source element
// offset + i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3. Elements are moved as
// whole words of their size; their type does not matter.
//
//===----------------------------------------------------------------------===//

#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

constexpr int kThreads = 256;

template <typename Word>
__global__ void __launch_bounds__(kThreads)
    stridedGatherKernel(Word *__restrict__ dst, const Word *__restrict__ src,
                        int64_t n1, int64_t n2, int64_t n3, int64_t count,
                        int64_t offset, int64_t s0, int64_t s1, int64_t s2,
                        int64_t s3) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (index >= count)
    return;
  int64_t rest = index;
  const int64_t i3 = rest % n3;
  rest /= n3;
  const int64_t i2 = rest % n2;
  rest /= n2;
  const int64_t i1 = rest % n1;
  const int64_t i0 = rest / n1;
  dst[index] = src[offset + i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3];
}

template <typename Word>
int launch(void *stream, void *dst, const void *src, const int64_t *extents,
           int64_t count, int64_t offset, const int64_t *strides) {
  const int64_t blocks = (count + kThreads - 1) / kThreads;
  if (blocks > std::numeric_limits<int32_t>::max())
    return -1;
  (void)hipGetLastError();
  hipLaunchKernelGGL(stridedGatherKernel<Word>,
                     dim3(static_cast<unsigned>(blocks)), dim3(kThreads), 0,
                     static_cast<hipStream_t>(stream), static_cast<Word *>(dst),
                     static_cast<const Word *>(src), extents[1], extents[2],
                     extents[3], count, offset, strides[0], strides[1],
                     strides[2], strides[3]);
  return static_cast<int>(hipGetLastError());
}

} // namespace

extern "C" int hip_strided_gather(void *stream, void *dst, const void *src,
                                  int64_t element_bytes,
                                  const int64_t *extents, int64_t offset,
                                  const int64_t *strides) {
  if (!extents || !strides) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_strided_gather: null pointer\n");
    return -1;
  }
  int64_t count = 1;
  for (int d = 0; d < 4; ++d) {
    if (extents[d] < 0 || strides[d] < 0) {
      std::fprintf(stderr, "[custom_kernels] hip_strided_gather: negative "
                           "extent or stride\n");
      return -1;
    }
    count *= extents[d];
  }
  if (offset < 0) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_strided_gather: negative offset\n");
    return -1;
  }
  if (count == 0)
    return 0;
  if (!dst || !src) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_strided_gather: null pointer\n");
    return -1;
  }
  switch (element_bytes) {
  case 1:
    return launch<uint8_t>(stream, dst, src, extents, count, offset, strides);
  case 2:
    return launch<uint16_t>(stream, dst, src, extents, count, offset, strides);
  case 4:
    return launch<uint32_t>(stream, dst, src, extents, count, offset, strides);
  case 8:
    return launch<uint64_t>(stream, dst, src, extents, count, offset, strides);
  default:
    std::fprintf(stderr,
                 "[custom_kernels] hip_strided_gather: elements of %lld "
                 "bytes\n",
                 static_cast<long long>(element_bytes));
    return -1;
  }
}
