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
#include "hip_qdq_io.h"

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

// Quantized codes are normalized in fp32; the codes themselves go through
// BatchNormIo.
struct BatchNormQuantizedMath {
  using Compute = float;
  __device__ static inline Compute rsqrt_fn(Compute v) { return rsqrtf(v); }
};
template <> struct BatchNormTraits<int8_t> : BatchNormQuantizedMath {};
template <> struct BatchNormTraits<uint8_t> : BatchNormQuantizedMath {};
template <> struct BatchNormTraits<int16_t> : BatchNormQuantizedMath {};
template <> struct BatchNormTraits<uint16_t> : BatchNormQuantizedMath {};

// Element I/O of the tensor: the conversions of BatchNormTraits for the float
// types, dequantize / quantize for 8- and 16-bit codes (hip_qdq_io.h).
template <typename T> struct BatchNormIo {
  using Params = HipNoQdqIo;
  using A = typename BatchNormTraits<T>::Compute;
  __device__ static inline A load(T v, const Params &) {
    return BatchNormTraits<T>::load(v);
  }
  __device__ static inline T store(A v, const Params &) {
    return BatchNormTraits<T>::store(v);
  }
};
template <> struct BatchNormIo<int8_t> : HipKernelIo<int8_t> {};
template <> struct BatchNormIo<uint8_t> : HipKernelIo<uint8_t> {};
template <> struct BatchNormIo<int16_t> : HipKernelIo<int16_t> {};
template <> struct BatchNormIo<uint16_t> : HipKernelIo<uint16_t> {};

// T is the element type of the tensor, P of the four per-channel vectors:
// the same type for a float tensor, fp32 for quantized codes.
template <typename T, typename P>
__global__ void hip_batch_norm_kernel(
    const T *__restrict__ input, const P *__restrict__ scale,
    const P *__restrict__ bias, const P *__restrict__ mean,
    const P *__restrict__ variance, T *__restrict__ output, int64_t outer,
    int64_t channels, int64_t spatial, float epsilon,
    typename BatchNormIo<T>::Params io) {
  using Tr = BatchNormTraits<T>;
  using Pr = BatchNormTraits<P>;
  using Io = BatchNormIo<T>;
  using Compute = typename Tr::Compute;

  int64_t row = blockIdx.x;
  if (row >= outer)
    return;

  int64_t channel = row % channels;
  const T *x_row = input + row * spatial;
  T *y_row = output + row * spatial;

  Compute mean_c = static_cast<Compute>(Pr::load(mean[channel]));
  Compute var_c = static_cast<Compute>(Pr::load(variance[channel]));
  Compute inv_std = Tr::rsqrt_fn(var_c + static_cast<Compute>(epsilon));
  Compute s = static_cast<Compute>(Pr::load(scale[channel]));
  Compute b = static_cast<Compute>(Pr::load(bias[channel]));
  for (int64_t i = threadIdx.x; i < spatial; i += blockDim.x) {
    Compute v = Io::load(x_row[i], io);
    y_row[i] = Io::store((v - mean_c) * inv_std * s + b, io);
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
  hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_batch_norm_kernel<T, T>),
                     dim3(static_cast<unsigned int>(n * c)),
                     dim3(kBatchNormBlockSize), 0, stream, x, s, b, m, v, y,
                     n * c, c, spatial, epsilon, HipNoQdqIo{});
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

// The same with quantized I/O: `input` and `output` hold codes of hip_dtype;
// scale, bias, mean and variance are fp32. Codes take the row kernel for
// every row length.
extern "C" int hip_batch_norm_qdq(void *stream, const void *input,
                                  const void *scale, const void *bias,
                                  const void *mean, const void *variance,
                                  void *output, int64_t n, int64_t c,
                                  int64_t spatial, float epsilon,
                                  int hip_dtype, const hip_qdq_io_t *io) {
  if (!io || !(io->in_scale > 0.0f) || !(io->out_scale > 0.0f))
    return -1;
  if (n <= 0 || c <= 0 || spatial <= 0)
    return 0;
  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  int64_t outer = n * c;
  dim3 grid(static_cast<unsigned int>(outer));
  dim3 block(kBatchNormBlockSize);
  (void)hipGetLastError();
  int rc = hip_qdq_dispatch(hip_dtype, [&](auto tag) {
    using T = typename decltype(tag)::type;
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_batch_norm_kernel<T, float>), grid,
                       block, 0, hip_stream, static_cast<const T *>(input),
                       static_cast<const float *>(scale),
                       static_cast<const float *>(bias),
                       static_cast<const float *>(mean),
                       static_cast<const float *>(variance),
                       static_cast<T *>(output), outer, c, spatial, epsilon,
                       *io);
    return 0;
  });
  if (rc != 0) {
    fprintf(stderr,
            "[custom_kernels] hip_batch_norm_qdq: unsupported dtype=%d\n",
            hip_dtype);
    return -1;
  }
  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_batch_norm_qdq launch failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}
