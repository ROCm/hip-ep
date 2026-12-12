/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- winograd_conv_impl.h - AOT Winograd F(2x2, 3x3) conv instances -----===//
//
// Device side of hip_winograd_f23_conv_f16 (winograd_conv_kernel.hip): the
// kernel template (winograd_f23_wmma.h) instantiated ahead of time with the
// shape as kernel arguments. N, C, H, W and K arrive at launch; the packed
// NCHW strides are rebuilt from them in the kernel, so the innermost stride
// stays the constant 1. The bias, the activation and its slope are arguments
// too, so one instance serves every conv of its configuration. Each
// waves-per-group value has its own translation unit
// (winograd_conv_nw<N>.hip, one instance table each), so the instances build
// in parallel. Only slices with Winograd code compile those units.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hip/math_functions.h>

#include <cstdlib>

#include "debug_log.h"
#include "winograd_conv.h"

#if !HIP_WINOGRAD_DEVICE_ENABLED
#error "the Winograd instances build only with HIP_WINOGRAD_DEVICE_ENABLED"
#endif

// The kernel header relies on unannotated constexpr functions being
// __host__ __device__ (clang's default); the kernel library builds with
// -fno-cuda-host-device-constexpr on Windows (hip_utils.cmake), so restore
// that for this header only.
#pragma clang force_cuda_host_device begin
#include "winograd_f23_wmma.h"
#pragma clang force_cuda_host_device end

namespace hipdnn_ep::winograd {

// T(v) for a scalar, element-wise for a vector.
template <class T, class U> __host__ __device__ constexpr auto convert(U v) {
  return vec_transform(v)([](auto x) -> T { return static_cast<T>(x); });
}
struct winograd_rt_shape {
  array<index_int, 4> lens;
  array<index_int, 4> strides;
  __device__ index_int element_space() const {
    return strides[0] * (lens[0] - 1) + strides[1] * (lens[1] - 1) +
           strides[2] * (lens[2] - 1) + strides[3] * (lens[3] - 1) + 1;
  }
};

template <class T> struct winograd_rt_view {
  using type = T;
  T *p;
  winograd_rt_shape s;
  __device__ winograd_rt_shape get_shape() const { return s; }
  __device__ T *data() const { return p; }
};

// The [K] bias read at every (n, k, h, w) output position; 0 without a bias
// (the epilogue then skips the add).
template <class T> struct winograd_rt_bias {
  using type = T;
  const T *p;
  index_int k;
  // A buffer load with a 32-bit offset; without a bias the descriptor is
  // empty, so the load returns 0 with no branch.
  __device__ T operator[](array<index_int, 4> i) const {
    const auto rsrc =
        make_oob_buffer_rsrc(p, p ? static_cast<uint32_t>(k * sizeof(T)) : 0u);
    return __builtin_bit_cast(
        T, __builtin_amdgcn_raw_buffer_load_b16(
               rsrc, static_cast<uint32_t>(i[1] * sizeof(T)), 0, 0));
  }
};

// max(s, s * alpha), the activation of every epilogue (alpha 0 for ReLU, the
// slope for LeakyRelu, 1 for none): IEEE maxNum, a v_mul and a v_max per
// value. A NaN s gives NaN (both operands are NaN), as ONNX; a finite s gives
// the same value as the NaN-propagating maximum. The one difference from it is
// ReLU of an infinite s, where s * 0 is NaN: +inf stays +inf (as ONNX) and
// -inf stays -inf (ONNX gives 0) instead of NaN.
template <class T> __device__ T winograd_act(T s, float alpha) {
  return __builtin_elementwise_maxnum(s, s * alpha);
}

// The fused epilogue with its constants as arguments. The kernel hands it the
// fp32 accumulator (PostInput = float), as ONNX and the CPU EP compute: v (+ b
// converted up), then max(s, s * alpha) for ReLU (alpha 0) and LeakyRelu with
// the fp32 alpha (winograd_act), rounded to half once. v is a float or a
// vec<float, N> and b a half or a vec<half, N>, so the body uses operations
// both support. Without a bias or an activation this is the plain half store of
// the accumulator.
struct winograd_rt_post {
  float alpha;
  int act;
  int bias;
  template <class T, class B> __device__ auto operator()(T v, B b) const {
    auto s = v;
    if (bias)
      s = v + convert<float>(b);
    if (act)
      s = winograd_act(s, alpha);
    return convert<half>(s);
  }
};

// The shape-class instances' bias and epilogue, without branches: the bias is
// always present, and the activation is always max(s, s * alpha), with
// alpha 1 for none (max(s, s) is s exactly), 0 for ReLU. A conv without a
// bias takes the general instance (a zero bias would turn -0 into +0).
template <class T> struct winograd_cls_bias {
  using type = T;
  const T *p;
  __device__ T operator[](array<index_int, 4> i) const { return p[i[1]]; }
};

struct winograd_cls_post {
  float alpha;
  template <class T, class B> __device__ auto operator()(T v, B b) const {
    auto s = v + convert<float>(b);
    s = winograd_act(s, alpha);
    return convert<half>(s);
  }
};

// The residual epilogue (RES instances): conv + bias, the activation before
// the add (alpha1), an optional scale, the residual add and the activation
// after it (alpha2), all in fp32 on the accumulator and rounded to half once.
// The identity values are exact: max(t, t * 1) is t and t * 1 is t.
struct winograd_res_post {
  float alpha1;
  float scale;
  float alpha2;
  template <class T, class B, class R>
  __device__ auto operator()(T v, B b, R r) const {
    auto t = v + convert<float>(b);
    t = winograd_act(t, alpha1);
    t = t * scale + convert<float>(r);
    t = winograd_act(t, alpha2);
    return convert<half>(t);
  }
};

// The residual [N, K, H, W], packed NCHW like the output, read at every
// output position. load_pair reads the pair at the output store's byte
// offsets (the packed stores), one 32-bit buffer load.
template <class T> struct winograd_res_view {
  using type = T;
  const T *p;
  index_int n, k, h, w;
  __device__ T operator[](array<index_int, 4> i) const {
    return p[((i[0] * k + i[1]) * h + i[2]) * w + i[3]];
  }
  __device__ vec<T, 2> load_pair(uint32_t voff, uint32_t soff) const {
    const auto rsrc = make_oob_buffer_rsrc(
        p, static_cast<uint32_t>(n * k * h * w * sizeof(T)));
    return __builtin_bit_cast(
        vec<T, 2>, __builtin_amdgcn_raw_buffer_load_b32(rsrc, voff, soff, 0));
  }
};

// The work-group size is fixed at NW * 32, which the register allocation
// depends on. CLS is the shape-class instance: an even H and W, K a multiple
// of 8, a bias (hip_winograd_shape_class), so the kernel's
// output bounds tests and the epilogue's branches fold away; with C16 (C a
// multiple of 16) also the channel test of the input load.
#define HIP_WINOGRAD_GLOBAL(NW)                                                \
  __global__ __attribute__((amdgpu_flat_work_group_size(NW * 32, NW * 32)))
template <index_int NW, bool FE, bool FT, bool CLS, bool C16>
HIP_WINOGRAD_GLOBAL(NW)
void hip_winograd_f23_conv_kernel(half *__restrict__ px, half *__restrict__ pu,
                                  const half *__restrict__ pb,
                                  half *__restrict__ py, index_int n,
                                  index_int c, index_int h, index_int w,
                                  index_int k, float alpha, int act) {
  // Device pass only: instantiating the template on the host makes the
  // Microsoft C++ ABI mangle __amdgpu_buffer_rsrc_t, which it cannot.
#if defined(__HIP_DEVICE_COMPILE__)
  constexpr index_int rows = FT ? 3 : 4;
  const winograd_rt_view<half> x{px,
                                 {array<index_int, 4>{n, c, h, w},
                                  array<index_int, 4>{c * h * w, h * w, w, 1}}};
  const winograd_rt_view<half> u{pu,
                                 {array<index_int, 4>{rows, 3, k, c},
                                  array<index_int, 4>{3 * k * c, k * c, c, 1}}};
  const winograd_rt_view<half> y{py,
                                 {array<index_int, 4>{n, k, h, w},
                                  array<index_int, 4>{k * h * w, h * w, w, 1}}};
  if constexpr (CLS) {
    (void)act;
    winograd_conv_f23_wmma<NW, FE, FT, true, C16>(
        winograd_cls_post{alpha}, y, x, u, winograd_cls_bias<half>{pb});
  } else {
    static_assert(!C16, "C16 is a shape-class flag");
    winograd_conv_f23_wmma<NW, FE, FT>(
        winograd_rt_post{alpha, act, pb != nullptr}, y, x, u,
        winograd_rt_bias<half>{pb, k});
  }
#else
  (void)px, (void)pu, (void)pb, (void)py, (void)n, (void)c, (void)h, (void)w,
      (void)k, (void)alpha, (void)act;
#endif
}

// The residual instance: the shape-class kernel (FULL_TILES, a bias; C16
// when C is a multiple of 16) with winograd_res_post and the residual as a
// second epilogue input. pr is never the output (the compiler gives the
// output its own buffer).
template <index_int NW, bool FE, bool FT, bool C16>
HIP_WINOGRAD_GLOBAL(NW)
void hip_winograd_f23_conv_res_kernel(
    half *__restrict__ px, half *__restrict__ pu, const half *__restrict__ pb,
    half *__restrict__ py, const half *__restrict__ pr, index_int n,
    index_int c, index_int h, index_int w, index_int k, float alpha1,
    float scale, float alpha2) {
#if defined(__HIP_DEVICE_COMPILE__)
  // An even W (the class) and a 4-byte aligned residual (the runtime checks
  // it) make the residual pair of each packed output store one 32-bit load.
  __builtin_assume((w & 1) == 0);
  constexpr index_int rows = FT ? 3 : 4;
  const winograd_rt_view<half> x{px,
                                 {array<index_int, 4>{n, c, h, w},
                                  array<index_int, 4>{c * h * w, h * w, w, 1}}};
  const winograd_rt_view<half> u{pu,
                                 {array<index_int, 4>{rows, 3, k, c},
                                  array<index_int, 4>{3 * k * c, k * c, c, 1}}};
  const winograd_rt_view<half> y{py,
                                 {array<index_int, 4>{n, k, h, w},
                                  array<index_int, 4>{k * h * w, h * w, w, 1}}};
  winograd_conv_f23_wmma<NW, FE, FT, true, C16>(
      winograd_res_post{alpha1, scale, alpha2}, y, x, u,
      winograd_cls_bias<half>{pb},
      winograd_res_view<half>{
          static_cast<const half *>(__builtin_assume_aligned(pr, 4)), n, k, h,
          w});
#else
  (void)px, (void)pu, (void)pb, (void)py, (void)pr, (void)n, (void)c, (void)h,
      (void)w, (void)k, (void)alpha1, (void)scale, (void)alpha2;
#endif
}

} // namespace hipdnn_ep::winograd

// The largest y of the launch grid: 65535 (the hardware limit), or for tests
// HIPDNN_EP_WINOGRAD_GRID_MAX_Y in [1, 65535], so that a small shape
// continues in z. Read at each launch (not cached): a test sets it per session.
static inline uint64_t hip_winograd_grid_max_y() {
#ifdef _WIN32
  // Static-CRT DLLs cannot see the host process environment through getenv;
  // go to Win32 directly (as elementwise_binary_kernel.hip).
  char buf[16];
  const unsigned long len = GetEnvironmentVariableA(
      "HIPDNN_EP_WINOGRAD_GRID_MAX_Y", buf, sizeof(buf));
  const char *env = len > 0 && len < sizeof(buf) ? buf : nullptr;
#else
  const char *env = std::getenv("HIPDNN_EP_WINOGRAD_GRID_MAX_Y");
#endif
  const long v = env ? std::strtol(env, nullptr, 10) : 0;
  return v >= 1 && v <= 65535 ? static_cast<uint64_t>(v) : uint64_t{65535};
}

// The launch grid of an NW-wave instance: x = K blocks of 16 output
// channels, y = groups of 16 * NW output tiles, continued in z past
// hip_winograd_grid_max_y() groups (the kernel takes t_block = y + grid_y *
// z). False when it is empty or too large.
template <unsigned NW>
static bool hip_winograd_grid(const HipWinogradArgs &a, dim3 &grid) {
  const uint64_t groupTiles = 16 * NW;
  const uint64_t tiles =
      static_cast<uint64_t>(a.n) * ((a.h + 1) / 2) * ((a.w + 1) / 2);
  const uint64_t kBlocks = (a.k + 15) / 16;
  const uint64_t tBlocks = (tiles + groupTiles - 1) / groupTiles;
  const uint64_t kMaxY = hip_winograd_grid_max_y();
  const uint64_t zBlocks = (tBlocks + kMaxY - 1) / kMaxY;
  if (kBlocks == 0 || tBlocks == 0 || kBlocks * tBlocks > 0x7fffffffu ||
      zBlocks > 65535)
    return false;
  grid = dim3(static_cast<unsigned>(kBlocks),
              static_cast<unsigned>(tBlocks < kMaxY ? tBlocks : kMaxY),
              static_cast<unsigned>(zBlocks));
  return true;
}

// The alpha of the branch-free epilogue: 1 (identity) without an activation.
static inline float hip_winograd_cls_alpha(const HipWinogradArgs &a) {
  return a.act ? a.alpha : 1.0f;
}

// Launches one instance. With CLS the caller has checked
// hip_winograd_shape_class, with C16 also C % 16 == 0.
template <unsigned NW, bool FE, bool FT, bool CLS = false, bool C16 = false>
static int hip_winograd_launch_instance(const HipWinogradArgs &a) {
  using hipdnn_ep::winograd::half;
  dim3 grid;
  if (!hip_winograd_grid<NW>(a, grid))
    return -3;
  (void)hipGetLastError();
  hipLaunchKernelGGL(
      (hipdnn_ep::winograd::hip_winograd_f23_conv_kernel<NW, FE, FT, CLS, C16>),
      grid, dim3(NW * 32), 0, static_cast<hipStream_t>(a.stream),
      static_cast<half *>(const_cast<void *>(a.x)),
      static_cast<half *>(const_cast<void *>(a.store)),
      static_cast<const half *>(a.bias), static_cast<half *>(a.y), a.n, a.c,
      a.h, a.w, a.k, CLS ? hip_winograd_cls_alpha(a) : a.alpha, a.act);
  return static_cast<int>(hipGetLastError());
}

// Launches one residual instance; the caller has checked
// hip_winograd_shape_class, a residual (and C % 16 == 0 for C16).
template <unsigned NW, bool FE, bool FT, bool C16>
static int hip_winograd_launch_res(const HipWinogradArgs &a) {
  using hipdnn_ep::winograd::half;
  dim3 grid;
  if (!hip_winograd_grid<NW>(a, grid))
    return -3;
  (void)hipGetLastError();
  hipLaunchKernelGGL(
      (hipdnn_ep::winograd::hip_winograd_f23_conv_res_kernel<NW, FE, FT, C16>),
      grid, dim3(NW * 32), 0, static_cast<hipStream_t>(a.stream),
      static_cast<half *>(const_cast<void *>(a.x)),
      static_cast<half *>(const_cast<void *>(a.store)),
      static_cast<const half *>(a.bias), static_cast<half *>(a.y),
      static_cast<const half *>(a.res), a.n, a.c, a.h, a.w, a.k,
      hip_winograd_cls_alpha(a), a.scale, a.alpha2);
  return static_cast<int>(hipGetLastError());
}
