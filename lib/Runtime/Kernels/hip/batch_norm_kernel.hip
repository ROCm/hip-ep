/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * BatchNormalization (inference):
 *
 *   y = scale[c] * (x - mean[c]) * rsqrt(var[c] + epsilon) + bias[c]
 *
 * Mean and variance are the supplied per-channel vectors, not reduced from
 * the input. Layout is (N, C, spatial) row-major. A row of at least one block
 * of elements gets one block per (n, c) row; a shorter row gets one thread per
 * element, so a rank-2 (N, C) input does not launch a block per element.
 */

#include "hip_custom_kernels.h"
#include "debug_log.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>

static constexpr int kBatchNormBlockSize = 256;

template <typename T> struct BatchNormTraits;

template <> struct BatchNormTraits<float> {
  using Compute = float;
  __device__ static inline Compute load(float v) { return v; }
  __device__ static inline float store(Compute v) { return v; }
  __device__ static inline Compute rsqrt_fn(Compute v) { return rsqrtf(v); }
};

template <> struct BatchNormTraits<__half> {
  using Compute = float;
  __device__ static inline Compute load(__half v) { return __half2float(v); }
  __device__ static inline __half store(Compute v) { return __float2half(v); }
  __device__ static inline Compute rsqrt_fn(Compute v) { return rsqrtf(v); }
};

template <> struct BatchNormTraits<__hip_bfloat16> {
  using Compute = float;
  __device__ static inline Compute load(__hip_bfloat16 v) {
    return __bfloat162float(v);
  }
  __device__ static inline __hip_bfloat16 store(Compute v) {
    return __float2bfloat16(v);
  }
  __device__ static inline Compute rsqrt_fn(Compute v) { return rsqrtf(v); }
};

template <> struct BatchNormTraits<double> {
  using Compute = double;
  __device__ static inline Compute load(double v) { return v; }
  __device__ static inline double store(Compute v) { return v; }
  __device__ static inline Compute rsqrt_fn(Compute v) { return rsqrt(v); }
};

template <typename T>
__global__ void hip_batch_norm_kernel(const T *__restrict__ input,
                                      const T *__restrict__ scale,
                                      const T *__restrict__ bias,
                                      const T *__restrict__ mean,
                                      const T *__restrict__ variance,
                                      T *__restrict__ output, int64_t outer,
                                      int64_t channels, int64_t spatial,
                                      float epsilon) {
  using Tr = BatchNormTraits<T>;
  using Compute = typename Tr::Compute;

  int64_t row = blockIdx.x;
  if (row >= outer)
    return;

  int64_t channel = row % channels;
  const T *x_row = input + row * spatial;
  T *y_row = output + row * spatial;

  Compute mean_c = Tr::load(mean[channel]);
  Compute var_c = Tr::load(variance[channel]);
  Compute inv_std = Tr::rsqrt_fn(var_c + static_cast<Compute>(epsilon));
  Compute s = Tr::load(scale[channel]);
  Compute b = Tr::load(bias[channel]);
  for (int64_t i = threadIdx.x; i < spatial; i += blockDim.x) {
    Compute v = Tr::load(x_row[i]);
    y_row[i] = Tr::store((v - mean_c) * inv_std * s + b);
  }
}

template <typename T>
__global__ void hip_batch_norm_flat_kernel(
    const T *__restrict__ input, const T *__restrict__ scale,
    const T *__restrict__ bias, const T *__restrict__ mean,
    const T *__restrict__ variance, T *__restrict__ output, int64_t total,
    int64_t channels, int64_t spatial, float epsilon) {
  using Tr = BatchNormTraits<T>;
  using Compute = typename Tr::Compute;

  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total)
    return;

  int64_t channel = (index / spatial) % channels;
  Compute inv_std = Tr::rsqrt_fn(Tr::load(variance[channel]) +
                                 static_cast<Compute>(epsilon));
  output[index] =
      Tr::store((Tr::load(input[index]) - Tr::load(mean[channel])) * inv_std *
                    Tr::load(scale[channel]) +
                Tr::load(bias[channel]));
}

// A row shorter than a block would leave most threads of its block idle, so it
// is split by element instead.
template <typename T>
static void launch_batch_norm(hipStream_t stream, const void *input,
                              const void *scale, const void *bias,
                              const void *mean, const void *variance,
                              void *output, int64_t n, int64_t c,
                              int64_t spatial, float epsilon) {
  const T *x = static_cast<const T *>(input);
  const T *s = static_cast<const T *>(scale);
  const T *b = static_cast<const T *>(bias);
  const T *m = static_cast<const T *>(mean);
  const T *v = static_cast<const T *>(variance);
  T *y = static_cast<T *>(output);

  if (spatial < kBatchNormBlockSize) {
    int64_t total = n * c * spatial;
    dim3 grid(static_cast<unsigned int>(
        (total + kBatchNormBlockSize - 1) / kBatchNormBlockSize));
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_batch_norm_flat_kernel<T>), grid,
                       dim3(kBatchNormBlockSize), 0, stream, x, s, b, m, v, y,
                       total, c, spatial, epsilon);
    return;
  }
  hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_batch_norm_kernel<T>),
                     dim3(static_cast<unsigned int>(n * c)),
                     dim3(kBatchNormBlockSize), 0, stream, x, s, b, m, v, y,
                     n * c, c, spatial, epsilon);
}

extern "C" int hip_batch_norm(void *stream, const void *input,
                              const void *scale, const void *bias,
                              const void *mean, const void *variance,
                              void *output, int64_t n, int64_t c,
                              int64_t spatial, float epsilon, int hip_dtype) {
  if (n <= 0 || c <= 0 || spatial <= 0)
    return 0;

  hipStream_t hip_stream = static_cast<hipStream_t>(stream);

  (void)hipGetLastError();

  CUSTOM_KERNELS_DEBUG_LOG(
      "[custom_kernels] hip_batch_norm: dtype=%d n=%lld c=%lld spatial=%lld "
      "eps=%f\n",
      hip_dtype, (long long)n, (long long)c, (long long)spatial, epsilon);

  if (hip_dtype == HIP_DTYPE_FLOAT16) {
    launch_batch_norm<__half>(hip_stream, input, scale, bias, mean, variance,
                              output, n, c, spatial, epsilon);
  } else if (hip_dtype == HIP_DTYPE_BFLOAT16) {
    launch_batch_norm<__hip_bfloat16>(hip_stream, input, scale, bias, mean,
                                      variance, output, n, c, spatial,
                                      epsilon);
  } else if (hip_dtype == HIP_DTYPE_FLOAT32) {
    launch_batch_norm<float>(hip_stream, input, scale, bias, mean, variance,
                             output, n, c, spatial, epsilon);
  } else if (hip_dtype == HIP_DTYPE_FLOAT64) {
    launch_batch_norm<double>(hip_stream, input, scale, bias, mean, variance,
                              output, n, c, spatial, epsilon);
  } else {
    fprintf(stderr, "[custom_kernels] hip_batch_norm: unsupported dtype=%d\n",
            hip_dtype);
    return -1;
  }

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_batch_norm launch failed: %s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}
