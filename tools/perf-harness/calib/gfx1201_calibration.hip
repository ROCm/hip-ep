/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
void check(hipError_t result) {
  if (result != hipSuccess) {
    std::fprintf(stderr, "%s\n", hipGetErrorString(result));
    std::exit(1);
  }
}

constexpr size_t MiB = 1024 * 1024;
constexpr unsigned threads = 256, blocks = 2048;

__global__ void read(const uint4 *src, unsigned *sink, size_t n, unsigned stride) {
  const size_t lane = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned sum = 0;
  for (size_t i = lane * stride; i < n; i += gridDim.x * blockDim.x * size_t(stride)) {
    const uint4 data = src[i];
    sum ^= data.x ^ data.y ^ data.z ^ data.w;
  }
  sink[lane] = sum;
}

__global__ void write(uint4 *dst, size_t n) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    dst[i] = make_uint4(i, i ^ 1, i ^ 3, i ^ 7);
}

__global__ void copy(const uint4 *src, uint4 *dst, size_t n) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    dst[i] = src[i];
}

using f8 = float __attribute__((ext_vector_type(8)));
using h8 = _Float16 __attribute__((ext_vector_type(8)));

__global__ void wmma_f16(float *out, int iterations, int k) {
#if defined(__HIP_DEVICE_COMPILE__)
  const int lane = threadIdx.x % 32;
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  h8 a{}, b{};
  f8 acc{};
  for (int j = 0; j < 8; ++j) {
    a[j] = (lane / 16) * 8 + j < k ? 1 : 0;
    b[j] = 1;
  }
  for (int j = 0; j < iterations; ++j)
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
  for (int j = 0; j < 8; ++j)
    out[i * 8 + j] = acc[j];
#endif
}

struct Clock {
  hipEvent_t start{}, end{};
  Clock() {
    check(hipEventCreate(&start));
    check(hipEventCreate(&end));
  }
  ~Clock() {
    (void)hipEventDestroy(start);
    (void)hipEventDestroy(end);
  }

  template <class Launch> float time(Launch launch) {
    check(hipEventRecord(start));
    launch();
    check(hipGetLastError());
    check(hipEventRecord(end));
    check(hipEventSynchronize(end));
    float ms = 0;
    check(hipEventElapsedTime(&ms, start, end));
    return ms * 1000;
  }
};

void memory(const char *mode, size_t bytes) {
  uint4 *src = nullptr, *dst = nullptr;
  unsigned *sink = nullptr;
  check(hipMalloc(&src, bytes));
  check(hipMalloc(&dst, bytes));
  check(hipMalloc(&sink, threads * blocks * sizeof(unsigned)));
  const size_t n = bytes / sizeof(uint4);
  write<<<blocks, threads>>>(src, n);
  check(hipDeviceSynchronize());
  Clock clock;
  const bool sparse = std::strcmp(mode, "sparse_read") == 0;
  const bool copying = std::strcmp(mode, "copy") == 0;
  const bool writing = std::strcmp(mode, "write") == 0;
  const unsigned stride = sparse ? 64 : 1;
  if (!sparse && !copying && !writing && std::strcmp(mode, "read") != 0)
    std::exit(2);
  for (int trial = 0; trial < 12; ++trial) {
    const float us = clock.time([&] {
      if (copying)
        copy<<<blocks, threads>>>(src, dst, n);
      else if (writing)
        write<<<blocks, threads>>>(dst, n);
      else
        read<<<blocks, threads>>>(src, sink, n, stride);
    });
    // Logical payload excludes the bounded read reduction sink stores.
    std::printf("%s,%d,%zu,%zu,0,0,%.6f\n", mode, trial,
                writing ? 0 : bytes / stride, copying || writing ? bytes : 0, us);
  }
  if (writing || copying) {
    // Evict the destination from cache before checking a written page.
    read<<<blocks, threads>>>(src, sink, n, 1);
    uint4 result{};
    check(hipDeviceSynchronize());
    check(hipMemcpy(&result, dst + n - 1, sizeof(result), hipMemcpyDeviceToHost));
    if (result.x != n - 1 || result.w != ((n - 1) ^ 7))
      std::exit(3);
  }
  check(hipFree(src));
  check(hipFree(dst));
  check(hipFree(sink));
}

void matrix(int waves, int k) {
  const int iterations = 64;
  const int wave_width = 32;
  const int group = waves < 8 ? waves * wave_width : 256;
  const int count = waves * wave_width;
  float *out = nullptr;
  check(hipMalloc(&out, count * 8 * sizeof(float)));
  Clock clock;
  for (int trial = 0; trial < 12; ++trial) {
    const float us = clock.time([&] {
      wmma_f16<<<count / group, group>>>(out, iterations, k);
    });
    float value = 0;
    check(hipMemcpy(&value, out + count * 8 - 1, sizeof(value), hipMemcpyDeviceToHost));
    if (value != k * iterations)
      std::exit(4);
    const long long fmas = 2LL * waves * iterations * 16 * 16;
    std::printf("fp16_wmma,%d,0,0,%lld,%lld,%.6f\n", trial, fmas * 16, fmas * k, us);
  }
  check(hipFree(out));
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 3 && argc != 4) {
    std::fprintf(stderr, "usage: gfx1201-calibration read|write|copy|sparse_read MiB, or wmma WAVES K\n");
    return 2;
  }
  hipDeviceProp_t device{};
  check(hipGetDeviceProperties(&device, 0));
  if (std::strncmp(device.gcnArchName, "gfx1201", 7) != 0 || device.warpSize != 32)
    return 2;
  std::puts("probe,trial,read_payload_bytes,write_payload_bytes,issued_flops,useful_flops,hip_event_us");
  const int size = std::atoi(argv[2]);
  if (argc == 4 && std::strcmp(argv[1], "wmma") == 0) {
    const int k = std::atoi(argv[3]);
    if (size <= 0 || (size > 8 && size % 8 != 0) || k <= 0 || k > 16)
      return 2;
    matrix(size, k);
  } else {
    if (argc != 3 || size <= 0)
      return 2;
    memory(argv[1], size_t(size) * MiB);
  }
}
