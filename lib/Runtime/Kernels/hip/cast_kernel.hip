/*
 * Copyright (C) 2023 - 2025 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip_custom_kernels.h"
#include "debug_log.h"

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstdio>
#include <type_traits>

namespace {

// Element <-> float for the bf16 cast paths. Integers and f64 use
// static_cast; f16/bf16 use the HIP intrinsics, which round to nearest even
// (same as PyTorch and ONNX).
template <typename T>
struct CastIO {
  __device__ static inline float load(T x) { return static_cast<float>(x); }
  __device__ static inline T store(float x) { return static_cast<T>(x); }
};

template <>
struct CastIO<__half> {
  __device__ static inline float load(__half x) { return __half2float(x); }
  __device__ static inline __half store(float x) { return __float2half(x); }
};

template <>
struct CastIO<__hip_bfloat16> {
  __device__ static inline float load(__hip_bfloat16 x) {
    return __bfloat162float(x);
  }
  __device__ static inline __hip_bfloat16 store(float x) {
    return __float2bfloat16(x);
  }
};

template <typename T>
struct TypeTag {
  using type = T;
};

// Runtime dtype -> f(TypeTag<T>{}). Returns -1 for an unsupported dtype.
template <typename F>
int dispatch_dtype(int dtype, F&& f) {
  switch (dtype) {
  case HIP_DTYPE_FLOAT32:  return f(TypeTag<float>{});
  case HIP_DTYPE_FLOAT16:  return f(TypeTag<__half>{});
  case HIP_DTYPE_BFLOAT16: return f(TypeTag<__hip_bfloat16>{});
  case HIP_DTYPE_FLOAT64:  return f(TypeTag<double>{});
  case HIP_DTYPE_INT64:    return f(TypeTag<int64_t>{});
  case HIP_DTYPE_INT32:    return f(TypeTag<int32_t>{});
  case HIP_DTYPE_INT16:    return f(TypeTag<int16_t>{});
  case HIP_DTYPE_INT8:     return f(TypeTag<int8_t>{});
  case HIP_DTYPE_UINT8:    return f(TypeTag<uint8_t>{});
  default:                 return -1;
  }
}

} // namespace

__global__ void cast_i64_to_i32_kernel(
    const int64_t* __restrict__ input,
    int32_t* __restrict__ output,
    int64_t num_elements) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = static_cast<int32_t>(input[idx]);
  }
}

__global__ void cast_f32_to_f16_kernel(
    const float* __restrict__ input,
    __half* __restrict__ output,
    int64_t num_elements) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = __float2half(input[idx]);
  }
}

__global__ void cast_f16_to_f32_kernel(
    const __half* __restrict__ input,
    float* __restrict__ output,
    int64_t num_elements) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = __half2float(input[idx]);
  }
}

__global__ void cast_i64_to_f32_kernel(
    const int64_t* __restrict__ input,
    float* __restrict__ output,
    int64_t num_elements) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = static_cast<float>(input[idx]);
  }
}

__global__ void cast_i32_to_f32_kernel(
    const int32_t* __restrict__ input,
    float* __restrict__ output,
    int64_t num_elements) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = static_cast<float>(input[idx]);
  }
}

__global__ void cast_i64_to_f16_kernel(
    const int64_t* __restrict__ input,
    __half* __restrict__ output,
    int64_t num_elements) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = __float2half(static_cast<float>(input[idx]));
  }
}

__global__ void cast_i32_to_f16_kernel(
    const int32_t* __restrict__ input,
    __half* __restrict__ output,
    int64_t num_elements) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = __float2half(static_cast<float>(input[idx]));
  }
}

__global__ void cast_i32_to_i64_kernel(
    const int32_t* __restrict__ input,
    int64_t* __restrict__ output,
    int64_t num_elements) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = static_cast<int64_t>(input[idx]);
  }
}

__global__ void cast_f32_to_i64_kernel(
    const float* __restrict__ input,
    int64_t* __restrict__ output,
    int64_t num_elements) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = static_cast<int64_t>(input[idx]);
  }
}

__global__ void cast_f32_to_i32_kernel(
    const float* __restrict__ input,
    int32_t* __restrict__ output,
    int64_t num_elements) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = static_cast<int32_t>(input[idx]);
  }
}

__global__ void cast_f16_to_i64_kernel(
    const __half* __restrict__ input,
    int64_t* __restrict__ output,
    int64_t num_elements) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = static_cast<int64_t>(__half2float(input[idx]));
  }
}

__global__ void cast_f16_to_i32_kernel(
    const __half* __restrict__ input,
    int32_t* __restrict__ output,
    int64_t num_elements) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = static_cast<int32_t>(__half2float(input[idx]));
  }
}

// double -> binary16 with one rounding (round to nearest even). Going through
// float first rounds twice and can land on the wrong side of an f16 tie. HIP
// has no double -> half intrinsic, so the IEEE bits are rounded directly.
// NaN returns the canonical quiet NaN 0x7e00.
__device__ static inline uint16_t f64_to_f16_bits_rn(double value) {
  const uint64_t bits = __builtin_bit_cast(uint64_t, value);
  const uint16_t sign = static_cast<uint16_t>((bits >> 48) & 0x8000u);
  const int exp_field = static_cast<int>((bits >> 52) & 0x7ffu);
  const uint64_t frac = bits & ((1ull << 52) - 1);
  if (exp_field == 0x7ff) {
    return frac != 0 ? static_cast<uint16_t>(0x7e00)
                     : static_cast<uint16_t>(sign | 0x7c00);
  }
  // Zero, and double subnormals (far below the smallest half subnormal).
  if (exp_field == 0) {
    return sign;
  }
  const int e = exp_field - 1023;  // value = m * 2^(e - 52), m in [2^52, 2^53)
  if (e > 15) {                    // at least 2^16: overflows to infinity
    return static_cast<uint16_t>(sign | 0x7c00);
  }
  const uint64_t m = frac | (1ull << 52);
  // Bits dropped from m: 42 for a normal half (10 fraction bits). A subnormal
  // half has quantum 2^-24, which drops more bits.
  const int shift = 42 + (e < -14 ? -14 - e : 0);
  if (shift >= 54) {  // m < 2^53 is below half of the quantum: rounds to zero
    return sign;
  }
  uint64_t q = m >> shift;
  const uint64_t rem = m & ((1ull << shift) - 1);
  const uint64_t half = 1ull << (shift - 1);
  if (rem > half || (rem == half && (q & 1))) {
    ++q;
  }
  if (e >= -14) {
    // q is in [1024, 2048]; 2048 carries into the next binade.
    int biased = e + 15;
    if (q == 2048) {
      q = 1024;
      ++biased;
    }
    if (biased >= 31) {
      return static_cast<uint16_t>(sign | 0x7c00);
    }
    return static_cast<uint16_t>(sign | (biased << 10) | (q - 1024));
  }
  // Subnormal half: q is the bit pattern. q == 1024 is the smallest normal.
  return static_cast<uint16_t>(sign | q);
}

__global__ void cast_f64_to_f16_kernel(
    const double* __restrict__ input,
    __half* __restrict__ output,
    int64_t num_elements) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = __ushort_as_half(f64_to_f16_bits_rn(input[idx]));
  }
}

// Generic static_cast. Integer pairs use it directly, and so does f64 <->
// integer: routing those through fp32 would drop every integer wider than
// 24 bits. Float -> integer truncates toward zero. The kernels above stay
// as-is so existing FP paths keep their __float2half / __half2float
// intrinsics.
template <typename Src, typename Dst>
__global__ void cast_int_to_int_kernel(
    const Src* __restrict__ input,
    Dst* __restrict__ output,
    int64_t num_elements) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = static_cast<Dst>(input[idx]);
  }
}

// Generic cast through fp32 (used for the bf16 paths). Matches PyTorch
// torch.aten.to.dtype and ONNX Cast: fp32 -> bf16 rounds to nearest even and
// keeps NaN, bf16 -> fp32 is exact, float -> integer truncates.
template <typename Src, typename Dst>
__global__ void cast_via_float_kernel(
    const Src* __restrict__ input,
    Dst* __restrict__ output,
    int64_t num_elements) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = CastIO<Dst>::store(CastIO<Src>::load(input[idx]));
  }
}

__global__ void cast_ui8_to_f16_kernel(
    const uint8_t* __restrict__ input,
    __half* __restrict__ output,
    int64_t num_elements) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = __float2half(static_cast<float>(input[idx]));
  }
}

// bool is represented as uint8 in the EP, so ONNX Cast(bool -> float32)
// (e.g. a padding-mask `Not(...)` promoted to a float multiplier) arrives
// here as UINT8 -> FLOAT32. Without this path the dispatch fell through to
// the unsupported branch, left the output buffer untouched (pool zeros), and
// silently zeroed every masked value downstream.
__global__ void cast_ui8_to_f32_kernel(
    const uint8_t* __restrict__ input,
    float* __restrict__ output,
    int64_t num_elements) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = static_cast<float>(input[idx]);
  }
}

// ConvInteger casts int8 activations and weights to f32 before hip.conv.
// Sign is preserved: static_cast<float> of int8_t sign-extends.
__global__ void cast_i8_to_f32_kernel(
    const int8_t* __restrict__ input,
    float* __restrict__ output,
    int64_t num_elements) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = static_cast<float>(input[idx]);
  }
}

__global__ void cast_f32_to_ui8_kernel(
    const float* __restrict__ input,
    uint8_t* __restrict__ output,
    int64_t num_elements) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = static_cast<uint8_t>(input[idx]);
  }
}

__global__ void cast_f16_to_ui8_kernel(
    const __half* __restrict__ input,
    uint8_t* __restrict__ output,
    int64_t num_elements) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = static_cast<uint8_t>(__half2float(input[idx]));
  }
}

template <typename Src, typename Dst>
static int launch_cast_direct(hipStream_t stream, const void* input,
                              void* output, int64_t num_elements,
                              int grid_size, int block_size) {
  hipLaunchKernelGGL(HIP_KERNEL_NAME(cast_int_to_int_kernel<Src, Dst>),
                     dim3(grid_size), dim3(block_size), 0, stream,
                     static_cast<const Src*>(input),
                     static_cast<Dst*>(output), num_elements);
  return 0;
}

template <typename Src, typename Dst>
static int launch_cast_via_float(hipStream_t stream, const void* input,
                                 void* output, int64_t num_elements,
                                 int grid_size, int block_size) {
  hipLaunchKernelGGL(HIP_KERNEL_NAME(cast_via_float_kernel<Src, Dst>),
                     dim3(grid_size), dim3(block_size), 0, stream,
                     static_cast<const Src*>(input),
                     static_cast<Dst*>(output), num_elements);
  return 0;
}

// Launches a cast where one side is bf16. Returns -1 without launching when
// neither side is bf16 or the other dtype is unsupported, so hip_cast()
// reports it through its existing "unsupported conversion" branch.
static int launch_cast_bf16(hipStream_t stream, const void* input,
                            void* output, int64_t num_elements,
                            int input_dtype, int output_dtype,
                            int grid_size, int block_size) {
  if (input_dtype == HIP_DTYPE_BFLOAT16) {
    return dispatch_dtype(output_dtype, [&](auto dst) {
      using Dst = typename decltype(dst)::type;
      return launch_cast_via_float<__hip_bfloat16, Dst>(
          stream, input, output, num_elements, grid_size, block_size);
    });
  }
  if (output_dtype == HIP_DTYPE_BFLOAT16) {
    return dispatch_dtype(input_dtype, [&](auto src) {
      using Src = typename decltype(src)::type;
      return launch_cast_via_float<Src, __hip_bfloat16>(
          stream, input, output, num_elements, grid_size, block_size);
    });
  }
  return -1;
}

// f64 <-> f32 uses the float conversion path. f64 -> f16 is rounded once
// directly from the double (cast_f64_to_f16_kernel), not through fp32. f64 <->
// integer is a direct static_cast: routing i64 through fp32 would drop every
// integer wider than 24 bits. bf16 <-> f64 stays on launch_cast_bf16, which
// rounds twice (through fp32).
static int launch_cast_f64(hipStream_t stream, const void* input,
                           void* output, int64_t num_elements,
                           int input_dtype, int output_dtype,
                           int grid_size, int block_size) {
  auto isF16OrF32 = [](int dtype) {
    return dtype == HIP_DTYPE_FLOAT16 || dtype == HIP_DTYPE_FLOAT32;
  };
  auto isInt = [](int dtype) {
    return dtype == HIP_DTYPE_INT64 || dtype == HIP_DTYPE_INT32 ||
           dtype == HIP_DTYPE_INT16 || dtype == HIP_DTYPE_INT8 ||
           dtype == HIP_DTYPE_UINT8;
  };
  if (input_dtype == HIP_DTYPE_FLOAT64 && output_dtype == HIP_DTYPE_FLOAT16) {
    hipLaunchKernelGGL(cast_f64_to_f16_kernel, dim3(grid_size),
                       dim3(block_size), 0, stream,
                       static_cast<const double*>(input),
                       static_cast<__half*>(output), num_elements);
    return 0;
  }
  if (input_dtype == HIP_DTYPE_FLOAT64 && isF16OrF32(output_dtype)) {
    return dispatch_dtype(output_dtype, [&](auto dst) {
      using Dst = typename decltype(dst)::type;
      return launch_cast_via_float<double, Dst>(
          stream, input, output, num_elements, grid_size, block_size);
    });
  }
  if (output_dtype == HIP_DTYPE_FLOAT64 && isF16OrF32(input_dtype)) {
    return dispatch_dtype(input_dtype, [&](auto src) {
      using Src = typename decltype(src)::type;
      return launch_cast_via_float<Src, double>(
          stream, input, output, num_elements, grid_size, block_size);
    });
  }
  if (input_dtype == HIP_DTYPE_FLOAT64 && isInt(output_dtype)) {
    return dispatch_dtype(output_dtype, [&](auto dst) {
      using Dst = typename decltype(dst)::type;
      return launch_cast_direct<double, Dst>(
          stream, input, output, num_elements, grid_size, block_size);
    });
  }
  if (output_dtype == HIP_DTYPE_FLOAT64 && isInt(input_dtype)) {
    return dispatch_dtype(input_dtype, [&](auto src) {
      using Src = typename decltype(src)::type;
      return launch_cast_direct<Src, double>(
          stream, input, output, num_elements, grid_size, block_size);
    });
  }
  return -1;
}

// Launches any integer -> integer cast (two's-complement truncation or
// extension, as ONNX Cast and torch .to()). Returns -1 without launching when
// either side is not an integer dtype.
static int launch_cast_int(hipStream_t stream, const void* input, void* output,
                           int64_t num_elements, int input_dtype,
                           int output_dtype, int grid_size, int block_size) {
  return dispatch_dtype(input_dtype, [&](auto src) {
    using Src = typename decltype(src)::type;
    if constexpr (!std::is_integral_v<Src>) {
      return -1;
    } else {
      return dispatch_dtype(output_dtype, [&](auto dst) {
        using Dst = typename decltype(dst)::type;
        if constexpr (!std::is_integral_v<Dst>) {
          return -1;
        } else {
          hipLaunchKernelGGL(HIP_KERNEL_NAME(cast_int_to_int_kernel<Src, Dst>),
                             dim3(grid_size), dim3(block_size), 0, stream,
                             static_cast<const Src*>(input),
                             static_cast<Dst*>(output), num_elements);
          return 0;
        }
      });
    }
  });
}

extern "C" int hip_cast(
    void* stream,
    const void* input,
    void* output,
    int64_t num_elements,
    int input_dtype,
    int output_dtype) {
  if (num_elements <= 0) return 0;

  // Drop a stale error so the status returned below belongs to this launch.
  (void)hipGetLastError();

  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  constexpr int kBlockSize = 256;
  int grid_size = static_cast<int>((num_elements + kBlockSize - 1) / kBlockSize);

  if (input_dtype == HIP_DTYPE_INT64 && output_dtype == HIP_DTYPE_INT32) {
    CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_cast: INT64->INT32, "
            "num_elements=%lld, grid=%d, block=%d\n",
            (long long)num_elements, grid_size, kBlockSize);
    hipLaunchKernelGGL(cast_i64_to_i32_kernel,
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const int64_t*>(input),
                       static_cast<int32_t*>(output),
                       num_elements);
  } else if (input_dtype == HIP_DTYPE_FLOAT32 && output_dtype == HIP_DTYPE_FLOAT16) {
    CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_cast: FLOAT32->FLOAT16, "
            "num_elements=%lld, grid=%d, block=%d\n",
            (long long)num_elements, grid_size, kBlockSize);
    hipLaunchKernelGGL(cast_f32_to_f16_kernel,
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const float*>(input),
                       static_cast<__half*>(output),
                       num_elements);
  } else if (input_dtype == HIP_DTYPE_FLOAT16 && output_dtype == HIP_DTYPE_FLOAT32) {
    CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_cast: FLOAT16->FLOAT32, "
            "num_elements=%lld, grid=%d, block=%d\n",
            (long long)num_elements, grid_size, kBlockSize);
    hipLaunchKernelGGL(cast_f16_to_f32_kernel,
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const __half*>(input),
                       static_cast<float*>(output),
                       num_elements);
  } else if (input_dtype == HIP_DTYPE_INT64 && output_dtype == HIP_DTYPE_FLOAT32) {
    CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_cast: INT64->FLOAT32, num_elements=%lld\n", (long long)num_elements);
    hipLaunchKernelGGL(cast_i64_to_f32_kernel,
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const int64_t*>(input),
                       static_cast<float*>(output), num_elements);
  } else if (input_dtype == HIP_DTYPE_INT32 && output_dtype == HIP_DTYPE_FLOAT32) {
    hipLaunchKernelGGL(cast_i32_to_f32_kernel,
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const int32_t*>(input),
                       static_cast<float*>(output), num_elements);
  } else if (input_dtype == HIP_DTYPE_INT64 && output_dtype == HIP_DTYPE_FLOAT16) {
    hipLaunchKernelGGL(cast_i64_to_f16_kernel,
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const int64_t*>(input),
                       static_cast<__half*>(output), num_elements);
  } else if (input_dtype == HIP_DTYPE_INT32 && output_dtype == HIP_DTYPE_FLOAT16) {
    hipLaunchKernelGGL(cast_i32_to_f16_kernel,
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const int32_t*>(input),
                       static_cast<__half*>(output), num_elements);
  } else if (input_dtype == HIP_DTYPE_INT32 && output_dtype == HIP_DTYPE_INT64) {
    hipLaunchKernelGGL(cast_i32_to_i64_kernel,
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const int32_t*>(input),
                       static_cast<int64_t*>(output), num_elements);
  } else if (input_dtype == HIP_DTYPE_FLOAT32 && output_dtype == HIP_DTYPE_INT64) {
    hipLaunchKernelGGL(cast_f32_to_i64_kernel,
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const float*>(input),
                       static_cast<int64_t*>(output), num_elements);
  } else if (input_dtype == HIP_DTYPE_FLOAT32 && output_dtype == HIP_DTYPE_INT32) {
    hipLaunchKernelGGL(cast_f32_to_i32_kernel,
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const float*>(input),
                       static_cast<int32_t*>(output), num_elements);
  } else if (input_dtype == HIP_DTYPE_FLOAT16 && output_dtype == HIP_DTYPE_INT64) {
    hipLaunchKernelGGL(cast_f16_to_i64_kernel,
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const __half*>(input),
                       static_cast<int64_t*>(output), num_elements);
  } else if (input_dtype == HIP_DTYPE_FLOAT16 && output_dtype == HIP_DTYPE_INT32) {
    hipLaunchKernelGGL(cast_f16_to_i32_kernel,
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const __half*>(input),
                       static_cast<int32_t*>(output), num_elements);
  } else if (input_dtype == HIP_DTYPE_INT64 && output_dtype == HIP_DTYPE_UINT8) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(cast_int_to_int_kernel<int64_t, uint8_t>),
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const int64_t*>(input),
                       static_cast<uint8_t*>(output), num_elements);
  } else if (input_dtype == HIP_DTYPE_UINT8 && output_dtype == HIP_DTYPE_INT64) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(cast_int_to_int_kernel<uint8_t, int64_t>),
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const uint8_t*>(input),
                       static_cast<int64_t*>(output), num_elements);
  } else if (input_dtype == HIP_DTYPE_INT32 && output_dtype == HIP_DTYPE_UINT8) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(cast_int_to_int_kernel<int32_t, uint8_t>),
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const int32_t*>(input),
                       static_cast<uint8_t*>(output), num_elements);
  } else if (input_dtype == HIP_DTYPE_UINT8 && output_dtype == HIP_DTYPE_INT32) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(cast_int_to_int_kernel<uint8_t, int32_t>),
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const uint8_t*>(input),
                       static_cast<int32_t*>(output), num_elements);
  } else if (input_dtype == HIP_DTYPE_UINT8 && output_dtype == HIP_DTYPE_FLOAT16) {
    hipLaunchKernelGGL(cast_ui8_to_f16_kernel,
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const uint8_t*>(input),
                       static_cast<__half*>(output), num_elements);
  } else if (input_dtype == HIP_DTYPE_UINT8 && output_dtype == HIP_DTYPE_FLOAT32) {
    CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_cast: UINT8->FLOAT32, "
            "num_elements=%lld, grid=%d, block=%d\n",
            (long long)num_elements, grid_size, kBlockSize);
    hipLaunchKernelGGL(cast_ui8_to_f32_kernel,
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const uint8_t*>(input),
                       static_cast<float*>(output), num_elements);
  } else if (input_dtype == HIP_DTYPE_INT8 && output_dtype == HIP_DTYPE_FLOAT32) {
    CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_cast: INT8->FLOAT32, "
            "num_elements=%lld, grid=%d, block=%d\n",
            (long long)num_elements, grid_size, kBlockSize);
    hipLaunchKernelGGL(cast_i8_to_f32_kernel,
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const int8_t*>(input),
                       static_cast<float*>(output), num_elements);
  } else if (input_dtype == HIP_DTYPE_INT8 && output_dtype == HIP_DTYPE_INT32) {
    CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_cast: INT8->INT32, "
            "num_elements=%lld, grid=%d, block=%d\n",
            (long long)num_elements, grid_size, kBlockSize);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(cast_int_to_int_kernel<int8_t, int32_t>),
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const int8_t*>(input),
                       static_cast<int32_t*>(output), num_elements);
  } else if (input_dtype == HIP_DTYPE_FLOAT32 && output_dtype == HIP_DTYPE_UINT8) {
    hipLaunchKernelGGL(cast_f32_to_ui8_kernel,
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const float*>(input),
                       static_cast<uint8_t*>(output), num_elements);
  } else if (input_dtype == HIP_DTYPE_FLOAT16 && output_dtype == HIP_DTYPE_UINT8) {
    hipLaunchKernelGGL(cast_f16_to_ui8_kernel,
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const __half*>(input),
                       static_cast<uint8_t*>(output), num_elements);
  } else if (input_dtype == HIP_DTYPE_INT8 && output_dtype == HIP_DTYPE_INT16) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(cast_int_to_int_kernel<int8_t, int16_t>),
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const int8_t*>(input),
                       static_cast<int16_t*>(output), num_elements);
  } else if (input_dtype == HIP_DTYPE_INT16 && output_dtype == HIP_DTYPE_UINT8) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(cast_int_to_int_kernel<int16_t, uint8_t>),
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const int16_t*>(input),
                       static_cast<uint8_t*>(output), num_elements);
  } else if (launch_cast_f64(hip_stream, input, output, num_elements,
                             input_dtype, output_dtype, grid_size,
                             kBlockSize) == 0) {
    // f64 <-> {f32, f16} launched.
  } else if (launch_cast_bf16(hip_stream, input, output, num_elements,
                              input_dtype, output_dtype, grid_size,
                              kBlockSize) == 0) {
    // bf16 <-> {f32, f16, f64, i64, i32, i16, i8, u8} launched.
  } else if (launch_cast_int(hip_stream, input, output, num_elements,
                             input_dtype, output_dtype, grid_size,
                             kBlockSize) == 0) {
    // {i64, i32, i16, i8, u8} <-> {i64, i32, i16, i8, u8} launched.
  } else {
    fprintf(stderr,
            "[custom_kernels] hip_cast: unsupported conversion "
            "input_dtype=%d -> output_dtype=%d\n",
            input_dtype, output_dtype);
    return -1;
  }

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr,
            "[custom_kernels] hip_cast launch failed: %s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}
