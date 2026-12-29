// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// Two probe kernels for test_packed_matmul_launch.cpp. Each writes a value
// that shows which kernel ran and that every argument arrived:
//   y[r, c] = tables[0] + a[r, 0] + w[c] + tag (+ 1000 for probe_large).
#include <hip/hip_runtime.h>

extern "C" __global__ void probe_small(const float *tables, const float *a,
                                       const unsigned char *w, float *y,
                                       unsigned n, unsigned k, unsigned tag) {
  unsigned c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  if (c < n)
    y[r * n + c] = tables[0] + a[r * k] + w[c] + tag;
}

extern "C" __global__ void probe_large(const float *tables, const float *a,
                                       const unsigned char *w, float *y,
                                       unsigned n, unsigned k, unsigned tag) {
  unsigned c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  if (c < n)
    y[r * n + c] = tables[0] + a[r * k] + w[c] + tag + 1000.0f;
}
