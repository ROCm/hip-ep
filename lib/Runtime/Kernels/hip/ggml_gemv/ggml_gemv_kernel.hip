/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * A few F32 rows by one dense f32, f16 or bf16 matrix [N, K] (K contiguous),
 * llama.cpp's ggml path's product of a decode step by a weight kept dense (a
 * router, a shared expert's gate, an indexer's projections): the weight read
 * once as it is stored, with no widened copy. And a prompt's rows by a
 * narrow matrix (a few outputs), read in order.
 */

#include "hip_custom_kernels.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace {

// 16 bytes of a weight row, widened to F32.
template <typename W> struct Chunk;
template <> struct Chunk<float> {
  static constexpr int kValues = 4;
  using Bits = float4;
  __device__ static void widen(const float4 &bits, float (&out)[4]) {
    out[0] = bits.x, out[1] = bits.y, out[2] = bits.z, out[3] = bits.w;
  }
};
template <> struct Chunk<__hip_bfloat16> {
  static constexpr int kValues = 8;
  using Bits = uint4;
  __device__ static void widen(const uint4 &bits, float (&out)[8]) {
    const uint32_t words[4] = {bits.x, bits.y, bits.z, bits.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      out[2 * i] = __uint_as_float(words[i] << 16);
      out[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
    }
  }
};
template <> struct Chunk<__half> {
  static constexpr int kValues = 8;
  using Bits = uint4;
  __device__ static void widen(const uint4 &bits, float (&out)[8]) {
    const uint32_t words[4] = {bits.x, bits.y, bits.z, bits.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __half_raw low, high;
      low.x = static_cast<uint16_t>(words[i] & 0xffffu);
      high.x = static_cast<uint16_t>(words[i] >> 16);
      out[2 * i] = __half2float(__half(low));
      out[2 * i + 1] = __half2float(__half(high));
    }
  }
};

// A block per output n (and batch, blockIdx.z): Threads threads stride over
// the weight row's 16-byte chunks, Unroll loads in flight each, and each
// chunk read once serves all R input rows; then a wave and a block reduction
// a row. (A block a row read the weight once a row: past the last-level
// cache, R times the bytes.)
template <typename W, int Threads, int Unroll, int R>
__global__ void __launch_bounds__(Threads)
    ggmlGemvKernel(const float *__restrict__ input, const W *__restrict__ weight,
                   float *__restrict__ output, int64_t N, int64_t K) {
  using C = Chunk<W>;
  using Bits = typename C::Bits;
  const int64_t n = blockIdx.x;
  // blockIdx.z picks a batch: its rows and its matrix.
  const int64_t batch = blockIdx.z;
  input += batch * R * K;
  weight += batch * N * K;
  output += batch * R * N;
  const Bits *weightRow = reinterpret_cast<const Bits *>(weight + n * K);
  const int chunks = static_cast<int>(K / C::kValues);
  float sums[R] = {};
  for (int base = threadIdx.x; base < chunks; base += Threads * Unroll) {
    Bits bits[Unroll];
#pragma unroll
    for (int u = 0; u < Unroll; ++u)
      if (base + u * Threads < chunks)
        bits[u] = weightRow[base + u * Threads];
#pragma unroll
    for (int u = 0; u < Unroll; ++u) {
      const int chunk = base + u * Threads;
      if (chunk < chunks) {
        float w[C::kValues];
        C::widen(bits[u], w);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const float4 *x = reinterpret_cast<const float4 *>(input + r * K) +
                            chunk * (C::kValues / 4);
#pragma unroll
          for (int v = 0; v < C::kValues / 4; ++v) {
            const float4 xv = x[v];
            sums[r] += w[4 * v] * xv.x + w[4 * v + 1] * xv.y +
                       w[4 * v + 2] * xv.z + w[4 * v + 3] * xv.w;
          }
        }
      }
    }
  }
  __shared__ float waveSums[R][Threads / 32];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float sum = sums[r];
    for (int offset = warpSize / 2; offset > 0; offset >>= 1)
      sum += __shfl_xor(sum, offset);
    if (threadIdx.x % warpSize == 0)
      waveSums[r][threadIdx.x / warpSize] = sum;
  }
  __syncthreads();
  if (threadIdx.x < warpSize) {
    const int waves = Threads / warpSize;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float total = threadIdx.x < waves ? waveSums[r][threadIdx.x] : 0.f;
      for (int offset = warpSize / 2; offset > 0; offset >>= 1)
        total += __shfl_xor(total, offset);
      if (threadIdx.x == 0)
        output[r * N + n] = total;
    }
  }
}

constexpr int64_t kMaxRows = 4;

int bytesOf(int format) { return format == HIP_GGML_GEMV_F32 ? 4 : 2; }

// The grid's z extent: a batch a slice.
constexpr int64_t kMaxBatches = 65535;

template <typename W, int R>
void launchRows(hipStream_t stream, const float *input, const W *weight,
                float *output, int64_t N, int64_t K, int64_t batches) {
  const dim3 grid(static_cast<unsigned>(N), 1, static_cast<unsigned>(batches));
  // Few outputs leave few blocks: wider blocks keep more loads in flight.
  if (N <= 64) {
    constexpr int unroll = sizeof(W) == 4 ? 2 : 1;
    hipLaunchKernelGGL((ggmlGemvKernel<W, 1024, unroll, R>), grid, dim3(1024),
                       0, stream, input, weight, output, N, K);
  } else {
    hipLaunchKernelGGL((ggmlGemvKernel<W, 256, 2, R>), grid, dim3(256), 0,
                       stream, input, weight, output, N, K);
  }
}

template <typename W>
int launch(hipStream_t stream, const float *input, const void *weight,
           float *output, int64_t rows, int64_t N, int64_t K,
           int64_t batches) {
  const auto *w = static_cast<const W *>(weight);
  static_assert(kMaxRows == 4, "a kernel for each row count up to kMaxRows");
  switch (rows) {
  case 1:
    launchRows<W, 1>(stream, input, w, output, N, K, batches);
    break;
  case 2:
    launchRows<W, 2>(stream, input, w, output, N, K, batches);
    break;
  case 3:
    launchRows<W, 3>(stream, input, w, output, N, K, batches);
    break;
  default:
    launchRows<W, 4>(stream, input, w, output, N, K, batches);
    break;
  }
  return 0;
}

// A prompt's rows by a narrow matrix: a block takes R rows and NC outputs
// (blockIdx.y's), its threads striding over the rows' 16-byte weight chunks
// together, so the block reads its rows in order (rows a wave each would
// stride the memory a row apart); the weight's few rows come from the cache.
constexpr int kNarrowThreads = 256;
constexpr int64_t kNarrowMaxN = 8;

template <typename W, int NC, int R, int Unroll>
__global__ void __launch_bounds__(kNarrowThreads)
    ggmlNarrowKernel(const float *__restrict__ input,
                     const W *__restrict__ weight, float *__restrict__ output,
                     int64_t rows, int64_t N, int64_t K) {
  using C = Chunk<W>;
  using Bits = typename C::Bits;
  const int64_t row0 = static_cast<int64_t>(blockIdx.x) * R;
  const int64_t n0 = static_cast<int64_t>(blockIdx.y) * NC;
  const int64_t chunks = K / C::kValues;
  float sums[R][NC] = {};
#pragma unroll Unroll
  for (int64_t chunk = threadIdx.x; chunk < chunks; chunk += kNarrowThreads) {
    float4 x[R][C::kValues / 4];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int v = 0; v < C::kValues / 4; ++v)
        x[r][v] = row0 + r < rows
                      ? reinterpret_cast<const float4 *>(
                            input + (row0 + r) * K)[chunk * (C::kValues / 4) + v]
                      : float4{};
#pragma unroll
    for (int n = 0; n < NC; ++n) {
      float w[C::kValues] = {};
      if (n0 + n < N)
        C::widen(reinterpret_cast<const Bits *>(weight + (n0 + n) * K)[chunk],
                 w);
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int v = 0; v < C::kValues / 4; ++v)
          sums[r][n] += x[r][v].x * w[4 * v] + x[r][v].y * w[4 * v + 1] +
                        x[r][v].z * w[4 * v + 2] + x[r][v].w * w[4 * v + 3];
    }
  }
  // Each wave's sums, then the block's in wave order.
  constexpr int waves = kNarrowThreads / 32;
  __shared__ float waveSums[waves][R * NC];
  const int lane = threadIdx.x % 32;
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int n = 0; n < NC; ++n) {
      float sum = sums[r][n];
      for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_xor(sum, offset, 32);
      if (lane == 0)
        waveSums[threadIdx.x / 32][r * NC + n] = sum;
    }
  __syncthreads();
  if (threadIdx.x < R * NC) {
    const int r = threadIdx.x / NC;
    const int n = threadIdx.x % NC;
    float total = 0.f;
#pragma unroll
    for (int wave = 0; wave < waves; ++wave)
      total += waveSums[wave][threadIdx.x];
    if (row0 + r < rows && n0 + n < N)
      output[(row0 + r) * N + n0 + n] = total;
  }
}

template <typename W>
void launchNarrow(hipStream_t stream, const float *input, const void *weight,
                  float *output, int64_t rows, int64_t N, int64_t K) {
  const auto *w = static_cast<const W *>(weight);
  const auto launch = [&](auto kernel, int columns, int blockRows) {
    const dim3 grid(static_cast<unsigned>((rows + blockRows - 1) / blockRows),
                    static_cast<unsigned>((N + columns - 1) / columns));
    hipLaunchKernelGGL(kernel, grid, dim3(kNarrowThreads), 0, stream, input, w,
                       output, rows, N, K);
  };
  if (N <= 4)
    launch(ggmlNarrowKernel<W, 4, 1, 4>, 4, 1);
  else
    launch(ggmlNarrowKernel<W, 8, 2, 2>, 8, 2);
}

constexpr int kRowThreads = 256;
// The rows whose threads a launch can number.
constexpr int64_t kMaxHalfRows = 0xffffffffll / kRowThreads;

// A block a row: the row times the power of two that brings its norm below
// one, as F16, and that power's inverse.
template <int Items>
__global__ void __launch_bounds__(kRowThreads)
    ggmlHalfRowsKernel(const float *__restrict__ input,
                       __half *__restrict__ output, float *__restrict__ scales,
                       int64_t K) {
  const float *x = input + blockIdx.x * K;
  __half *y = output + blockIdx.x * K;
  float sum = 0.f;
  float values[Items ? Items : 1];
  if constexpr (Items) {
#pragma unroll
    for (int item = 0; item < Items; ++item) {
      values[item] = x[threadIdx.x + item * kRowThreads];
      sum += values[item] * values[item];
    }
  } else {
    for (int64_t column = threadIdx.x; column < K; column += kRowThreads)
      sum += x[column] * x[column];
  }
  for (int offset = warpSize / 2; offset > 0; offset >>= 1)
    sum += __shfl_xor(sum, offset);
  __shared__ float waveSums[kRowThreads / 32];
  if (threadIdx.x % warpSize == 0)
    waveSums[threadIdx.x / warpSize] = sum;
  __syncthreads();
  float total = 0.f;
  for (int wave = 0; wave < kRowThreads / warpSize; ++wave)
    total += waveSums[wave];
  int exponent = 0;
  if (total > 0.f && isfinite(total))
    (void)frexpf(sqrtf(total), &exponent);
  const float scale = ldexpf(1.f, -exponent);
  if constexpr (Items) {
#pragma unroll
    for (int item = 0; item < Items; ++item)
      y[threadIdx.x + item * kRowThreads] =
          __float2half_rn(values[item] * scale);
  } else {
    for (int64_t column = threadIdx.x; column < K; column += kRowThreads)
      y[column] = __float2half_rn(x[column] * scale);
  }
  if (threadIdx.x == 0)
    scales[blockIdx.x] = ldexpf(1.f, exponent);
}

struct alignas(8) HalfQuad {
  __half2 low, high;
};

__global__ void __launch_bounds__(kRowThreads)
    ggmlScaleQuadsKernel(const HalfQuad *__restrict__ input,
                         const float *__restrict__ scales,
                         float4 *__restrict__ output, int64_t width) {
  const float scale = scales[blockIdx.x];
  for (int64_t column = threadIdx.x; column < width; column += kRowThreads) {
    const int64_t index = blockIdx.x * width + column;
    const HalfQuad values = input[index];
    const float2 low = __half22float2(values.low);
    const float2 high = __half22float2(values.high);
    output[index] = make_float4(low.x * scale, low.y * scale, high.x * scale,
                                high.y * scale);
  }
}

__global__ void __launch_bounds__(kRowThreads)
    ggmlScaleRowsKernel(const __half *__restrict__ input,
                        const float *__restrict__ scales,
                        float *__restrict__ output, int64_t N,
                        const float *bias) {
  const float scale = scales[blockIdx.x];
  for (int64_t column = threadIdx.x; column < N; column += kRowThreads) {
    const int64_t index = blockIdx.x * N + column;
    const float value = __half2float(input[index]) * scale;
    output[index] = bias ? value + bias[column] : value;
  }
}

// f32 values as bf16 by dropping their low 16 bits, and whether any of
// those bits was set: the copy holds the same values exactly when none was.
constexpr int kExactThreads = 256;

__global__ void __launch_bounds__(kExactThreads)
    ggmlNarrowExactKernel(const uint32_t *__restrict__ source,
                          uint16_t *__restrict__ narrowed, int64_t count,
                          int *__restrict__ inexact) {
  bool lost = false;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * kExactThreads +
                   threadIdx.x;
       i < count; i += static_cast<int64_t>(gridDim.x) * kExactThreads) {
    const uint32_t bits = source[i];
    narrowed[i] = static_cast<uint16_t>(bits >> 16);
    lost |= (bits & 0xffffu) != 0;
  }
  if (lost)
    atomicOr(inexact, 1);
}

} // namespace

extern "C" int hip_ggml_narrow_exact(void *stream, const float *source,
                                     void *narrowed, int64_t count,
                                     int *inexact) {
  if (!source || !narrowed || !inexact || count <= 0) {
    fprintf(stderr, "[custom_kernels] hip_ggml_narrow_exact: bad arguments\n");
    return -1;
  }
  hipStream_t s = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  constexpr int64_t kMaxBlocks = 4096;
  const int64_t blocks =
      std::min<int64_t>((count + kExactThreads - 1) / kExactThreads, kMaxBlocks);
  hipLaunchKernelGGL(ggmlNarrowExactKernel, dim3(static_cast<unsigned>(blocks)),
                     dim3(kExactThreads), 0, s,
                     reinterpret_cast<const uint32_t *>(source),
                     static_cast<uint16_t *>(narrowed), count, inexact);
  const hipError_t error = hipGetLastError();
  if (error != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_ggml_narrow_exact failed: %s\n",
            hipGetErrorString(error));
  return static_cast<int>(error);
}

extern "C" int hip_ggml_half_rows(void *stream, const float *input,
                                  void *output, float *scales, int64_t rows,
                                  int64_t K) {
  if (!input || !output || !scales || rows <= 0 || rows > kMaxHalfRows ||
      K <= 0)
    return -1;
  (void)hipGetLastError();
  const auto kernel = K == 3 * kRowThreads    ? ggmlHalfRowsKernel<3>
                      : K == 12 * kRowThreads ? ggmlHalfRowsKernel<12>
                                              : ggmlHalfRowsKernel<0>;
  hipLaunchKernelGGL(kernel, dim3(static_cast<unsigned>(rows)),
                     dim3(kRowThreads), 0, static_cast<hipStream_t>(stream),
                     input, static_cast<__half *>(output), scales, K);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hip_ggml_scale_rows(void *stream, const void *input,
                                   const float *scales, float *output,
                                   int64_t rows, int64_t N) {
  return hip_ggml_scale_rows_bias(stream, input, scales, nullptr, output, rows,
                                  N);
}

extern "C" int hip_ggml_scale_rows_bias(void *stream, const void *input,
                                        const float *scales, const float *bias,
                                        float *output, int64_t rows,
                                        int64_t N) {
  if (!input || !scales || !output || rows <= 0 || rows > kMaxHalfRows ||
      N <= 0)
    return -1;
  (void)hipGetLastError();
  if (!bias && N % 4 == 0 &&
      reinterpret_cast<uintptr_t>(input) % alignof(HalfQuad) == 0 &&
      reinterpret_cast<uintptr_t>(output) % alignof(float4) == 0) {
    hipLaunchKernelGGL(ggmlScaleQuadsKernel, dim3(static_cast<unsigned>(rows)),
                       dim3(kRowThreads), 0, static_cast<hipStream_t>(stream),
                       static_cast<const HalfQuad *>(input), scales,
                       reinterpret_cast<float4 *>(output), N / 4);
    return static_cast<int>(hipGetLastError());
  }
  hipLaunchKernelGGL(ggmlScaleRowsKernel, dim3(static_cast<unsigned>(rows)),
                     dim3(kRowThreads), 0, static_cast<hipStream_t>(stream),
                     static_cast<const __half *>(input), scales, output, N,
                     bias);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hip_ggml_gemv_supported(const void *input, const void *weight,
                                       int64_t rows, int64_t N, int64_t K,
                                       int64_t batches, int format) {
  if (format != HIP_GGML_GEMV_F32 && format != HIP_GGML_GEMV_F16 &&
      format != HIP_GGML_GEMV_BF16)
    return 0;
  const int64_t values = 16 / bytesOf(format);
  return rows > 0 && rows <= kMaxRows && N > 0 && N <= 0x7fffffff && K > 0 &&
         K <= 0x7fffffff && K % values == 0 && batches > 0 &&
         batches <= kMaxBatches &&
         ((reinterpret_cast<uintptr_t>(input) |
           reinterpret_cast<uintptr_t>(weight)) %
          16) == 0;
}

extern "C" int hip_ggml_gemv(void *stream, const float *input,
                             const void *weight, float *output, int64_t rows,
                             int64_t N, int64_t K, int64_t batches,
                             int format) {
  if (!input || !weight || !output ||
      !hip_ggml_gemv_supported(input, weight, rows, N, K, batches, format)) {
    fprintf(stderr, "[custom_kernels] hip_ggml_gemv: unsupported call\n");
    return -1;
  }
  hipStream_t s = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  switch (format) {
  case HIP_GGML_GEMV_F32:
    launch<float>(s, input, weight, output, rows, N, K, batches);
    break;
  case HIP_GGML_GEMV_F16:
    launch<__half>(s, input, weight, output, rows, N, K, batches);
    break;
  default:
    launch<__hip_bfloat16>(s, input, weight, output, rows, N, K, batches);
    break;
  }
  const hipError_t error = hipGetLastError();
  if (error != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_ggml_gemv failed: %s\n",
            hipGetErrorString(error));
  return static_cast<int>(error);
}

extern "C" int hip_ggml_narrow_matmul_supported(const void *input,
                                                const void *weight,
                                                int64_t rows, int64_t N,
                                                int64_t K, int format) {
  if (format != HIP_GGML_GEMV_F32 && format != HIP_GGML_GEMV_F16 &&
      format != HIP_GGML_GEMV_BF16)
    return 0;
  const int64_t values = 16 / bytesOf(format);
  return rows > 0 && rows < 0x7fffffff && N > 0 && N <= kNarrowMaxN && K > 0 && K <= 0x7fffffff && K % values == 0 &&
         ((reinterpret_cast<uintptr_t>(input) |
           reinterpret_cast<uintptr_t>(weight)) %
          16) == 0;
}

extern "C" int hip_ggml_narrow_matmul(void *stream, const float *input,
                                      const void *weight, float *output,
                                      int64_t rows, int64_t N, int64_t K,
                                      int format) {
  if (!input || !weight || !output ||
      !hip_ggml_narrow_matmul_supported(input, weight, rows, N, K, format)) {
    fprintf(stderr,
            "[custom_kernels] hip_ggml_narrow_matmul: unsupported call\n");
    return -1;
  }
  hipStream_t s = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  switch (format) {
  case HIP_GGML_GEMV_F32:
    launchNarrow<float>(s, input, weight, output, rows, N, K);
    break;
  case HIP_GGML_GEMV_F16:
    launchNarrow<__half>(s, input, weight, output, rows, N, K);
    break;
  default:
    launchNarrow<__hip_bfloat16>(s, input, weight, output, rows, N, K);
    break;
  }
  const hipError_t error = hipGetLastError();
  if (error != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_ggml_narrow_matmul failed: %s\n",
            hipGetErrorString(error));
  return static_cast<int>(error);
}
