/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- hip_qdq_io.h - Element I/O of a kernel, float or quantized ---------===//
//
// Device code shared by the kernels that can read and write quantized codes
// in place of a DequantizeLinear in front of them and a QuantizeLinear
// behind them (the qdq_* attributes of a hip op; see Hip_QdqIoAttrs in
// HipOps.td).
//
// A kernel that computes in fp32 is written once against HipKernelIo<T>:
//
//   float x = HipKernelIo<T>::load(in[i], io);
//   out[i]  = HipKernelIo<T>::store(y, io);
//
// with `HipKernelIo<T>::Params io` as a kernel argument. For a float T the
// parameters are an empty struct and load / store are the conversions to and
// from fp32. For an 8- or 16-bit integer T they are hip_qdq_io_t and load /
// store are the arithmetic of the dequantize and quantize kernels
// (qdq_kernel.hip), in the same order, so a fused kernel gives the codes the
// three launches gave:
//
//   load:  (code - in_zp) * in_scale        subtraction in integers
//   store: saturate(rint(v / out_scale) + out_zp)
//
//===----------------------------------------------------------------------===//

#ifndef HIP_QDQ_IO_H
#define HIP_QDQ_IO_H

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#include <cstdint>

#include "hip_custom_kernels.h"

// The parameters of a float element type: none.
struct HipNoQdqIo {};

template <typename T> struct HipKernelIo;

template <> struct HipKernelIo<float> {
  using Params = HipNoQdqIo;
  __device__ static inline float load(float v, const Params&) { return v; }
  __device__ static inline float store(float v, const Params&) { return v; }
};
template <> struct HipKernelIo<__half> {
  using Params = HipNoQdqIo;
  __device__ static inline float load(__half v, const Params&) {
    return __half2float(v);
  }
  __device__ static inline __half store(float v, const Params&) {
    return __float2half(v);
  }
};
template <> struct HipKernelIo<__hip_bfloat16> {
  using Params = HipNoQdqIo;
  __device__ static inline float load(__hip_bfloat16 v, const Params&) {
    return __bfloat162float(v);
  }
  __device__ static inline __hip_bfloat16 store(float v, const Params&) {
    return __float2bfloat16(v);
  }
};

template <> struct HipKernelIo<double> {
  using Params = HipNoQdqIo;
  __device__ static inline float load(double v, const Params&) {
    return static_cast<float>(v);
  }
  __device__ static inline double store(float v, const Params&) {
    return static_cast<double>(v);
  }
};

// Quantized codes of storage type T, whose values span [LO, HI].
template <typename T, int32_t LO, int32_t HI> struct HipQdqKernelIo {
  using Params = hip_qdq_io_t;
  __device__ static inline float load(T code, const Params& io) {
    // The difference is exact in int32 and in fp32 for 8- and 16-bit codes.
    return static_cast<float>(static_cast<int32_t>(code) - io.in_zp) *
           io.in_scale;
  }
  __device__ static inline T store(float v, const Params& io) {
    // rintf rounds ties to even, as the spec asks. The division is kept: a
    // multiply by 1 / out_scale would round a second time and can move a
    // result at a tie by one code. Clamping in fp32 before narrowing also
    // sends a NaN to LO.
    float q = rintf(v / io.out_scale) + static_cast<float>(io.out_zp);
    q = fmaxf(q, static_cast<float>(LO));
    q = fminf(q, static_cast<float>(HI));
    return static_cast<T>(static_cast<int32_t>(q));
  }
};
template <>
struct HipKernelIo<int8_t> : HipQdqKernelIo<int8_t, -128, 127> {};
template <>
struct HipKernelIo<uint8_t> : HipQdqKernelIo<uint8_t, 0, 255> {};
template <>
struct HipKernelIo<int16_t> : HipQdqKernelIo<int16_t, -32768, 32767> {};
template <>
struct HipKernelIo<uint16_t> : HipQdqKernelIo<uint16_t, 0, 65535> {};

// Host side: runs `launch<T>(args...)` for the storage type of `hip_dtype`
// (the four integer types of the quantized form), or returns -1.
//
//   return hip_qdq_dispatch(hip_dtype, [&](auto tag) {
//     using T = typename decltype(tag)::type;
//     return launch<T>(...);
//   });
template <typename T> struct HipQdqTypeTag { using type = T; };
template <typename Fn> int hip_qdq_dispatch(int hip_dtype, Fn&& fn) {
  switch (hip_dtype) {
  case HIP_DTYPE_INT8:
    return fn(HipQdqTypeTag<int8_t>{});
  case HIP_DTYPE_UINT8:
    return fn(HipQdqTypeTag<uint8_t>{});
  case HIP_DTYPE_INT16:
    return fn(HipQdqTypeTag<int16_t>{});
  case HIP_DTYPE_UINT16:
    return fn(HipQdqTypeTag<uint16_t>{});
  default:
    return -1;
  }
}

#endif // HIP_QDQ_IO_H
