/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- winograd_conv_impl.h - AOT Winograd F(2x2, 3x3) conv instances -----===//
//
// Device side of hip_winograd_f23_conv_f16 (winograd_conv_kernel.hip): the
// vendored MIGraphX template (third_party/migraphx winograd_conv.hpp)
// instantiated ahead of time with the shape as kernel arguments. N, C, H, W
// and K arrive at launch; the packed NCHW strides are rebuilt from them in the
// kernel, so the innermost stride stays the constant 1 and only the template's
// stride-1 paths are live. The bias, the activation and its slope are
// arguments too, so one instance serves every conv of its configuration.
//
// MIGraphX's flat work-group size attribute comes from MIGRAPHX_NLOCAL, a
// per-translation-unit define, so each waves-per-group value has its own TU
// (winograd_conv_nw<N>.hip) that defines it before including this header.
//
// The shape-specialized instances (hip_winograd_f23_conv_spec_kernel) take
// N, C, H, W and K as template parameters and read through MIGraphX
// compile-time tensor views, as MIGraphX's own per-shape build does; the
// build generates one TU per shape of the arch's Winograd table
// (cmake/winograd_spec.cmake), each ending in one HIP_WINOGRAD_SPEC line.
//
//===----------------------------------------------------------------------===//

#pragma once

// The HIP headers come first so that MIGRAPHX_WINOGRAD_GFX11 below reaches only
// the MIGraphX template.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hip/math_functions.h>

#include <cstdlib>

#include "winograd_conv.h"

#ifndef MIGRAPHX_NLOCAL
#error "define MIGRAPHX_NLOCAL (waves * 32) before including winograd_conv_impl.h"
#endif
#define MIGRAPHX_HAS_CONST_LOCAL 1
#define MIGRAPHX_WAVEFRONTSIZE 32
// The kernel reads up to 2 bytes before and 4 bytes after the input; this
// many guard bytes keep those loads inside its buffer descriptor (see "Guard
// bytes" in docs/design/winograd-conv.md). Equal to
// hipdnn::abi::kWinogradInputGuardBytes, which the compiler and the pool
// slack use.
#define MIGRAPHX_WINOGRAD_X_GUARD_BYTES 16
// A 2-D launch grid, (K blocks, tile groups) (hip_winograd_grid): the
// work-group ids replace the kernel's division by the K block count.
#define MIGRAPHX_WINOGRAD_GRID_2D 1
// Every gfx11 target takes the template's gfx11 WMMA operand path (gfx11
// generic code runs on gfx1100-gfx1153); the other path is gfx12's. Device
// pass only: the host pass parses the device functions but never runs them.
#if defined(__HIP_DEVICE_COMPILE__) && HIP_WINOGRAD_DEVICE_GFX11
#define MIGRAPHX_WINOGRAD_GFX11 1
#endif

#if HIP_WINOGRAD_DEVICE_ENABLED
// The MIGraphX headers rely on unannotated constexpr functions being
// __host__ __device__ (clang's default); the kernel library
// builds with -fno-cuda-host-device-constexpr (hip_utils.cmake), so restore
// that for these headers only.
#pragma clang force_cuda_host_device begin
#include <migraphx/kernels/winograd_conv.hpp>
#include <migraphx/kernels/integral_constant.hpp>
#include <migraphx/kernels/math.hpp>
#include <migraphx/kernels/ops.hpp>
#include <migraphx/kernels/shape.hpp>
#include <migraphx/kernels/tensor_view.hpp>
#include <migraphx/kernels/types.hpp>
#pragma clang force_cuda_host_device end

namespace migraphx {

struct winograd_rt_shape {
  array<index_int, 4> lens;
  array<index_int, 4> strides;
  __device__ index_int element_space() const {
    return strides[0] * (lens[0] - 1) + strides[1] * (lens[1] - 1) +
           strides[2] * (lens[2] - 1) + strides[3] * (lens[3] - 1) + 1;
  }
};

template <class T>
struct winograd_rt_view {
  using type = T;
  T *p;
  winograd_rt_shape s;
  __device__ winograd_rt_shape get_shape() const { return s; }
  __device__ T *data() const { return p; }
  __device__ T &operator[](array<index_int, 4> i) const {
    return p[i[0] * s.strides[0] + i[1] * s.strides[1] +
             i[2] * s.strides[2] + i[3] * s.strides[3]];
  }
};

// The [K] bias read at every (n, k, h, w) output position; 0 without a bias
// (the epilogue then skips the add).
template <class T>
struct winograd_rt_bias {
  using type = T;
  const T *p;
  __device__ T operator[](array<index_int, 4> i) const {
    return p ? p[i[1]] : static_cast<T>(0);
  }
};

// The fused epilogue with its constants as arguments. The kernel hands it the
// fp32 accumulator (PostInput = float), as ONNX and the CPU EP compute: v (+ b
// converted up), then max(s, s * alpha) for ReLU (alpha 0) and LeakyRelu with
// the fp32 alpha, rounded to half once. v is a float or a vec<float, N> and b
// a half or a vec<half, N>, so the body uses operations both support. Without
// a bias or an activation this is the plain half store of the accumulator.
struct winograd_rt_post {
  float alpha;
  int act;
  int bias;
  template <class T, class B>
  __device__ auto operator()(T v, B b) const {
    auto s = v;
    if (bias)
      s = v + migraphx::convert<float>(b);
    if (act)
      s = migraphx::max(s, s * alpha);
    return migraphx::convert<half>(s);
  }
};

// The shape-class instances' bias and epilogue, without branches: the bias is
// always present, and the activation is always max(s, s * alpha), with
// alpha 1 for none (max(s, s) is s exactly), 0 for ReLU. A conv without a
// bias takes the general instance (a zero bias would turn -0 into +0).
template <class T>
struct winograd_cls_bias {
  using type = T;
  const T *p;
  __device__ T operator[](array<index_int, 4> i) const { return p[i[1]]; }
};

struct winograd_cls_post {
  float alpha;
  template <class T, class B>
  __device__ auto operator()(T v, B b) const {
    auto s = v + migraphx::convert<float>(b);
    s = migraphx::max(s, s * alpha);
    return migraphx::convert<half>(s);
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
    auto t = v + migraphx::convert<float>(b);
    t = migraphx::max(t, t * alpha1);
    t = t * scale + migraphx::convert<float>(r);
    t = migraphx::max(t, t * alpha2);
    return migraphx::convert<half>(t);
  }
};

// The residual [N, K, H, W], packed NCHW like the output, read at every
// output position.
template <class T> struct winograd_res_view {
  using type = T;
  const T *p;
  index_int k, h, w;
  __device__ T operator[](array<index_int, 4> i) const {
    return p[((i[0] * k + i[1]) * h + i[2]) * w + i[3]];
  }
};

// MIGRAPHX_GLOBAL fixes the work-group size at MIGRAPHX_NLOCAL, as MIGraphX
// builds the kernel; the register allocation depends on it. CLS is the
// shape-class instance: an even H and W, K a multiple of 16 * KW and a bias
// (hip_winograd_shape_class), so the template's output bounds tests and the
// epilogue's branches fold away; with C16 (C a multiple of 16) also the
// channel test of the input load.
template <index_int NW, index_int KW, index_int SK, bool FE, bool FT, bool CLS,
          bool C16>
MIGRAPHX_GLOBAL void hip_winograd_f23_conv_kernel(half *__restrict__ px, half *__restrict__ pu,
                                 const half *__restrict__ pb,
                                 half *__restrict__ py, index_int n,
                                 index_int c, index_int h, index_int w,
                                 index_int k, float alpha, int act) {
  // Device pass only: instantiating the template on the host makes the
  // Microsoft C++ ABI mangle __amdgpu_buffer_rsrc_t, which it cannot.
#if defined(__HIP_DEVICE_COMPILE__)
  constexpr index_int rows = FT ? 3 : 4;
  const winograd_rt_view<half> x{
      px, {array<index_int, 4>{n, c, h, w},
           array<index_int, 4>{c * h * w, h * w, w, 1}}};
  const winograd_rt_view<half> u{
      pu, {array<index_int, 4>{rows, 3, k, c},
           array<index_int, 4>{3 * k * c, k * c, c, 1}}};
  const winograd_rt_view<half> y{
      py, {array<index_int, 4>{n, k, h, w},
           array<index_int, 4>{k * h * w, h * w, w, 1}}};
  if constexpr (CLS) {
    (void)act;
    winograd_conv_f23_wmma<NW, 16, KW, SK, FE, FT, false, float, true, C16>(
        winograd_cls_post{alpha}, y, x, u, winograd_cls_bias<half>{pb});
  } else {
    static_assert(!C16, "C16 is a shape-class flag");
    winograd_conv_f23_wmma<NW, 16, KW, SK, FE, FT, false, float>(
        winograd_rt_post{alpha, act, pb != nullptr}, y, x, u,
        winograd_rt_bias<half>{pb});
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
template <index_int NW, index_int KW, index_int SK, bool FE, bool FT, bool C16>
MIGRAPHX_GLOBAL void hip_winograd_f23_conv_res_kernel(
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
  winograd_conv_f23_wmma<NW, 16, KW, SK, FE, FT, false, float, true, C16>(
      winograd_res_post{alpha1, scale, alpha2}, y, x, u,
      winograd_cls_bias<half>{pb},
      winograd_res_view<half>{
          static_cast<const half *>(__builtin_assume_aligned(pr, 4)), k, h, w});
#else
  (void)px, (void)pu, (void)pb, (void)py, (void)pr, (void)n, (void)c, (void)h,
      (void)w, (void)k, (void)alpha1, (void)scale, (void)alpha2;
#endif
}

// The same kernel for one shape: N, C, H, W and K are compile-time constants,
// so the template's index arithmetic and bounds tests fold. It takes the
// shape-class epilogue (a bias, max(s, s * alpha)), so a conv without a bias
// runs a runtime-shape instance. Same arithmetic as the runtime-shape
// instances of the same configuration.
template <index_int NW, index_int KW, index_int SK, bool FE, bool FT,
          index_int N, index_int C, index_int H, index_int W, index_int K>
MIGRAPHX_GLOBAL void hip_winograd_f23_conv_spec_kernel(
    half *__restrict__ px, half *__restrict__ pu, const half *__restrict__ pb,
    half *__restrict__ py, float alpha) {
#if defined(__HIP_DEVICE_COMPILE__)
  constexpr index_int rows = FT ? 3 : 4;
  auto x = make_tensor_view(px, make_shape(index_ints<N, C, H, W>{},
                                           index_ints<C * H * W, H * W, W, 1>{}));
  auto u = make_tensor_view(pu, make_shape(index_ints<rows, 3, K, C>{},
                                           index_ints<3 * K * C, K * C, C, 1>{}));
  auto y = make_tensor_view(py, make_shape(index_ints<N, K, H, W>{},
                                           index_ints<K * H * W, H * W, W, 1>{}));
  winograd_conv_f23_wmma<NW, 16, KW, SK, FE, FT, false, float>(
      winograd_cls_post{alpha}, y, x, u, winograd_cls_bias<half>{pb});
#else
  (void)px, (void)pu, (void)pb, (void)py, (void)alpha;
#endif
}

} // namespace migraphx

// The largest y of the launch grid: 65535 (the hardware limit), or for tests
// HIPDNN_EP_WINOGRAD_GRID_MAX_Y in [1, 65535], so that a small shape
// continues in z. Read at each launch (not cached): a test sets it per session.
static inline uint64_t hip_winograd_grid_max_y() {
  const char *env = std::getenv("HIPDNN_EP_WINOGRAD_GRID_MAX_Y");
  const long v = env ? std::strtol(env, nullptr, 10) : 0;
  return v >= 1 && v <= 65535 ? static_cast<uint64_t>(v) : uint64_t{65535};
}

// The launch grid of a configuration (MIGRAPHX_WINOGRAD_GRID_2D): x = K
// blocks of 16 * KW output channels, y = groups of 16 * NW / SK output tiles,
// continued in z past hip_winograd_grid_max_y() groups (the kernel takes
// t_block = y + grid_y * z). False when it is empty or too large.
template <unsigned NW, unsigned KW, unsigned SK>
static bool hip_winograd_grid(const HipWinogradArgs &a, dim3 &grid) {
  const uint64_t groupTiles = 16 * (NW / SK);
  const uint64_t tiles = static_cast<uint64_t>(a.n) * ((a.h + 1) / 2) *
                         ((a.w + 1) / 2);
  const uint64_t kBlocks = (a.k + 16 * KW - 1) / (16 * KW);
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

// Launches one shape-specialized instance; -2 when `a` is another shape or
// has no bias.
template <unsigned NW, unsigned KW, unsigned SK, bool FE, bool FT, unsigned N,
          unsigned C, unsigned H, unsigned W, unsigned K>
static int hip_winograd_launch_spec(const HipWinogradArgs &a) {
  static_assert(NW * 32 == MIGRAPHX_NLOCAL, "instance waves != TU block size");
  if (a.n != N || a.c != C || a.h != H || a.w != W || a.k != K || !a.bias)
    return -2;
  dim3 grid;
  if (!hip_winograd_grid<NW, KW, SK>(a, grid))
    return -3;
  (void)hipGetLastError();
  hipLaunchKernelGGL(
      (migraphx::hip_winograd_f23_conv_spec_kernel<NW, KW, SK, FE, FT, N, C, H,
                                                   W, K>),
      grid, dim3(NW * 32), 0,
      static_cast<hipStream_t>(a.stream),
      static_cast<migraphx::half *>(const_cast<void *>(a.x)),
      static_cast<migraphx::half *>(const_cast<void *>(a.store)),
      static_cast<const migraphx::half *>(a.bias),
      static_cast<migraphx::half *>(a.y), hip_winograd_cls_alpha(a));
  return static_cast<int>(hipGetLastError());
}

// Launches one instance; NW must equal this TU's MIGRAPHX_NLOCAL / 32. With
// CLS the caller has checked hip_winograd_shape_class, with C16 also
// C % 16 == 0.
template <unsigned NW, unsigned KW, unsigned SK, bool FE, bool FT,
          bool CLS = false, bool C16 = false>
static int hip_winograd_launch_instance(const HipWinogradArgs &a) {
  static_assert(NW * 32 == MIGRAPHX_NLOCAL, "instance waves != TU block size");
  dim3 grid;
  if (!hip_winograd_grid<NW, KW, SK>(a, grid))
    return -3;
  (void)hipGetLastError();
  hipLaunchKernelGGL(
      (migraphx::hip_winograd_f23_conv_kernel<NW, KW, SK, FE, FT, CLS, C16>),
      grid, dim3(NW * 32), 0,
      static_cast<hipStream_t>(a.stream),
      static_cast<migraphx::half *>(const_cast<void *>(a.x)),
      static_cast<migraphx::half *>(const_cast<void *>(a.store)),
      static_cast<const migraphx::half *>(a.bias),
      static_cast<migraphx::half *>(a.y), a.n, a.c, a.h, a.w, a.k,
      CLS ? hip_winograd_cls_alpha(a) : a.alpha, a.act);
  return static_cast<int>(hipGetLastError());
}

// Launches one residual instance; the caller has checked
// hip_winograd_fused_class (and C % 16 == 0 for C16).
template <unsigned NW, unsigned KW, unsigned SK, bool FE, bool FT, bool C16>
static int hip_winograd_launch_res(const HipWinogradArgs &a) {
  static_assert(NW * 32 == MIGRAPHX_NLOCAL, "instance waves != TU block size");
  dim3 grid;
  if (!hip_winograd_grid<NW, KW, SK>(a, grid))
    return -3;
  (void)hipGetLastError();
  hipLaunchKernelGGL(
      (migraphx::hip_winograd_f23_conv_res_kernel<NW, KW, SK, FE, FT, C16>),
      grid, dim3(NW * 32), 0,
      static_cast<hipStream_t>(a.stream),
      static_cast<migraphx::half *>(const_cast<void *>(a.x)),
      static_cast<migraphx::half *>(const_cast<void *>(a.store)),
      static_cast<const migraphx::half *>(a.bias),
      static_cast<migraphx::half *>(a.y),
      static_cast<const migraphx::half *>(a.res), a.n, a.c, a.h, a.w, a.k,
      hip_winograd_cls_alpha(a), a.scale, a.alpha2);
  return static_cast<int>(hipGetLastError());
}
#endif // HIP_WINOGRAD_DEVICE_ENABLED

// One generated spec TU: defines NAME, the launcher of the instance with
// configuration (NW, KW, SK, FE, FT) for [N, C, H, W] -> [N, K, H, W].
#if HIP_WINOGRAD_DEVICE_ENABLED
#define HIP_WINOGRAD_SPEC(NAME, NW, KW, SK, FE, FT, N, C, H, W, K)             \
  int NAME(const HipWinogradArgs &a) {                                         \
    return hip_winograd_launch_spec<NW, KW, SK, FE, FT, N, C, H, W, K>(a);     \
  }
#else
#define HIP_WINOGRAD_SPEC(NAME, NW, KW, SK, FE, FT, N, C, H, W, K)             \
  int NAME(const HipWinogradArgs &a) {                                         \
    (void)a;                                                                   \
    return -2;                                                                 \
  }
#endif
