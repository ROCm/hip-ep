/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include <cstdint>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {
// Retain all three half-precision rounding points.
__global__ void batch_swiglu(const __half *gate, const __half *up, __half *y, int count) {
    const int pos = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (pos >= count)
        return;
    __half g[8], u[8], s[8], p[8];
    __builtin_memcpy(g, gate + pos, 16);
    __builtin_memcpy(u, up + pos, 16);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float v = __half2float(g[j]);
        auto sig = __float2half_rn(1.f / (1.f + expf(-v)));
        s[j] = __float2half_rn(v * __half2float(sig));
        p[j] = __float2half_rn(__half2float(s[j]) * __half2float(u[j]));
    }
    __builtin_memcpy(y + pos, p, 16);
}
} // namespace

extern "C" int hipdnn_ep_batch_swiglu(void *stream, void *gate, void *up, void *output,
                                      int64_t count) {
    if (count <= 0 || count > INT32_MAX - 2047 || count % 8 || !gate || !up || !output ||
        gate == up || up == output || gate == output)
        return -1;
    hipLaunchKernelGGL(batch_swiglu, dim3((count + 2047) / 2048), dim3(256), 0,
                       static_cast<hipStream_t>(stream), static_cast<const __half *>(gate),
                       static_cast<const __half *>(up), static_cast<__half *>(output),
                       static_cast<int>(count));
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
