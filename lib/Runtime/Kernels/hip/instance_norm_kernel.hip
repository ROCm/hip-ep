/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * InstanceNormalization: per-(N,C) mean/variance over spatial axes, then
 * channel-wise affine.
 *
 *   y = scale[c] * (x - mean) * rsqrt(var + epsilon) + bias[c]
 *
 * Layout: input/output are (N, C, spatial) row-major. One block per (n, c)
 * row; FP32 (or FP64 for f64) Welford reduction keeps the mean and variance
 * stable when |mean| >> stddev.
 */

#include "hip_custom_kernels.h"
#include "debug_log.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include "hip_qdq_io.h"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>

static constexpr int kInstanceNormBlockSize = 256;

template <typename T> struct InstanceNormTraits;

template <> struct InstanceNormTraits<float> {
  using Compute = float;
  __device__ static inline Compute load(float v) { return v; }
  __device__ static inline float store(Compute v) { return v; }
  __device__ static inline Compute rsqrt_fn(Compute v) { return rsqrtf(v); }
};

template <> struct InstanceNormTraits<__half> {
  using Compute = float;
  __device__ static inline Compute load(__half v) { return __half2float(v); }
  __device__ static inline __half store(Compute v) { return __float2half(v); }
  __device__ static inline Compute rsqrt_fn(Compute v) { return rsqrtf(v); }
};

template <> struct InstanceNormTraits<__hip_bfloat16> {
  using Compute = float;
  __device__ static inline Compute load(__hip_bfloat16 v) {
    return __bfloat162float(v);
  }
  __device__ static inline __hip_bfloat16 store(Compute v) {
    return __float2bfloat16(v);
  }
  __device__ static inline Compute rsqrt_fn(Compute v) { return rsqrtf(v); }
};

template <> struct InstanceNormTraits<double> {
  using Compute = double;
  __device__ static inline Compute load(double v) { return v; }
  __device__ static inline double store(Compute v) { return v; }
  __device__ static inline Compute rsqrt_fn(Compute v) { return rsqrt(v); }
};

// Quantized codes are normalized in fp32; the codes themselves go through
// InstanceNormIo.
struct InstanceNormQuantizedMath {
  using Compute = float;
  __device__ static inline Compute rsqrt_fn(Compute v) { return rsqrtf(v); }
};
template <> struct InstanceNormTraits<int8_t> : InstanceNormQuantizedMath {};
template <> struct InstanceNormTraits<uint8_t> : InstanceNormQuantizedMath {};
template <> struct InstanceNormTraits<int16_t> : InstanceNormQuantizedMath {};
template <> struct InstanceNormTraits<uint16_t> : InstanceNormQuantizedMath {};

// Element I/O of the tensor: the conversions of InstanceNormTraits for the
// float types, dequantize / quantize for 8- and 16-bit codes (hip_qdq_io.h).
template <typename T> struct InstanceNormIo {
  using Params = HipNoQdqIo;
  using A = typename InstanceNormTraits<T>::Compute;
  __device__ static inline A load(T v, const Params &) {
    return InstanceNormTraits<T>::load(v);
  }
  __device__ static inline T store(A v, const Params &) {
    return InstanceNormTraits<T>::store(v);
  }
};
template <> struct InstanceNormIo<int8_t> : HipKernelIo<int8_t> {};
template <> struct InstanceNormIo<uint8_t> : HipKernelIo<uint8_t> {};
template <> struct InstanceNormIo<int16_t> : HipKernelIo<int16_t> {};
template <> struct InstanceNormIo<uint16_t> : HipKernelIo<uint16_t> {};

// T is the element type of the tensor, P of scale and bias: the same type
// for a float tensor, fp32 for quantized codes.
template <typename T, typename P>
__global__ void hip_instance_norm_kernel(
    const T *__restrict__ input, const P *__restrict__ scale,
    const P *__restrict__ bias, T *__restrict__ output, int64_t outer,
    int64_t channels, int64_t spatial, float epsilon,
    typename InstanceNormIo<T>::Params io) {
  using Tr = InstanceNormTraits<T>;
  using Io = InstanceNormIo<T>;
  using Compute = typename Tr::Compute;

  int64_t row = blockIdx.x;
  if (row >= outer)
    return;

  int64_t channel = row % channels;
  const T *x_row = input + row * spatial;
  T *y_row = output + row * spatial;

  __shared__ Compute s_inv_std;
  __shared__ Compute s_mean[kInstanceNormBlockSize];
  __shared__ Compute s_m2[kInstanceNormBlockSize];
  __shared__ int64_t s_count[kInstanceNormBlockSize];

  Compute local_mean = Compute(0);
  Compute local_m2 = Compute(0);
  int64_t local_count = 0;
  for (int64_t i = threadIdx.x; i < spatial; i += blockDim.x) {
    Compute value = Io::load(x_row[i], io);
    ++local_count;
    Compute delta = value - local_mean;
    local_mean += delta / static_cast<Compute>(local_count);
    local_m2 += delta * (value - local_mean);
  }

  s_mean[threadIdx.x] = local_mean;
  s_m2[threadIdx.x] = local_m2;
  s_count[threadIdx.x] = local_count;
  __syncthreads();
  // Merge the per-thread Welford statistics using Chan's formula.
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      int64_t count_a = s_count[threadIdx.x];
      int64_t count_b = s_count[threadIdx.x + stride];
      if (count_b != 0) {
        if (count_a == 0) {
          s_mean[threadIdx.x] = s_mean[threadIdx.x + stride];
          s_m2[threadIdx.x] = s_m2[threadIdx.x + stride];
          s_count[threadIdx.x] = count_b;
        } else {
          Compute count = static_cast<Compute>(count_a + count_b);
          Compute delta = s_mean[threadIdx.x + stride] - s_mean[threadIdx.x];
          Compute weight_b = static_cast<Compute>(count_b) / count;
          s_mean[threadIdx.x] += delta * weight_b;
          s_m2[threadIdx.x] +=
              s_m2[threadIdx.x + stride] +
              delta * delta * static_cast<Compute>(count_a) * weight_b;
          s_count[threadIdx.x] = count_a + count_b;
        }
      }
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    Compute var = s_m2[0] / static_cast<Compute>(spatial);
    s_inv_std = Tr::rsqrt_fn(var + static_cast<Compute>(epsilon));
  }
  __syncthreads();

  Compute mean = s_mean[0];
  Compute inv_std = s_inv_std;
  Compute s = static_cast<Compute>(InstanceNormTraits<P>::load(scale[channel]));
  Compute b = static_cast<Compute>(InstanceNormTraits<P>::load(bias[channel]));
  for (int64_t i = threadIdx.x; i < spatial; i += blockDim.x) {
    Compute v = Io::load(x_row[i], io);
    y_row[i] = Io::store((v - mean) * inv_std * s + b, io);
  }
}

extern "C" int hip_instance_norm(void *stream, const void *input,
                                 const void *scale, const void *bias,
                                 void *output, int64_t n, int64_t c,
                                 int64_t spatial, float epsilon,
                                 int hip_dtype) {
  if (n <= 0 || c <= 0 || spatial <= 0)
    return 0;

  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  int64_t outer = n * c;
  dim3 grid(static_cast<unsigned int>(outer));
  dim3 block(kInstanceNormBlockSize);

  (void)hipGetLastError();

  CUSTOM_KERNELS_DEBUG_LOG(
      "[custom_kernels] hip_instance_norm: dtype=%d n=%lld c=%lld spatial=%lld "
      "eps=%f\n",
      hip_dtype, (long long)n, (long long)c, (long long)spatial, epsilon);

  if (hip_dtype == HIP_DTYPE_FLOAT16) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_instance_norm_kernel<__half, __half>), grid,
                       block, 0, hip_stream, static_cast<const __half *>(input),
                       static_cast<const __half *>(scale),
                       static_cast<const __half *>(bias),
                       static_cast<__half *>(output), outer, c, spatial,
                       epsilon, HipNoQdqIo{});
  } else if (hip_dtype == HIP_DTYPE_BFLOAT16) {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(hip_instance_norm_kernel<__hip_bfloat16, __hip_bfloat16>), grid, block,
        0, hip_stream, static_cast<const __hip_bfloat16 *>(input),
        static_cast<const __hip_bfloat16 *>(scale),
        static_cast<const __hip_bfloat16 *>(bias),
        static_cast<__hip_bfloat16 *>(output), outer, c, spatial, epsilon,
        HipNoQdqIo{});
  } else if (hip_dtype == HIP_DTYPE_FLOAT32) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_instance_norm_kernel<float, float>), grid,
                       block, 0, hip_stream, static_cast<const float *>(input),
                       static_cast<const float *>(scale),
                       static_cast<const float *>(bias),
                       static_cast<float *>(output), outer, c, spatial,
                       epsilon, HipNoQdqIo{});
  } else if (hip_dtype == HIP_DTYPE_FLOAT64) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_instance_norm_kernel<double, double>), grid,
                       block, 0, hip_stream, static_cast<const double *>(input),
                       static_cast<const double *>(scale),
                       static_cast<const double *>(bias),
                       static_cast<double *>(output), outer, c, spatial,
                       epsilon, HipNoQdqIo{});
  } else {
    fprintf(stderr, "[custom_kernels] hip_instance_norm: unsupported dtype=%d\n",
            hip_dtype);
    return -1;
  }

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_instance_norm launch failed: %s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}

// The same with quantized I/O: `input` and `output` hold codes of hip_dtype,
// `scale` and `bias` are fp32.
extern "C" int hip_instance_norm_qdq(void *stream, const void *input,
                                     const void *scale, const void *bias,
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
  dim3 block(kInstanceNormBlockSize);
  (void)hipGetLastError();
  int rc = hip_qdq_dispatch(hip_dtype, [&](auto tag) {
    using T = typename decltype(tag)::type;
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_instance_norm_kernel<T, float>),
                       grid, block, 0, hip_stream,
                       static_cast<const T *>(input),
                       static_cast<const float *>(scale),
                       static_cast<const float *>(bias),
                       static_cast<T *>(output), outer, c, spatial, epsilon,
                       *io);
    return 0;
  });
  if (rc != 0) {
    fprintf(stderr,
            "[custom_kernels] hip_instance_norm_qdq: unsupported dtype=%d\n",
            hip_dtype);
    return -1;
  }
  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_instance_norm_qdq launch failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}
