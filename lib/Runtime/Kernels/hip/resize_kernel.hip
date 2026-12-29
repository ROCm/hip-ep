/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip_custom_kernels.h"
#include "debug_log.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>
#include <cstdio>
#include <cmath>

// =============================================================================
// Resize (1D / 2D / 3D spatial)
// =============================================================================
//
// The caller packs a rank-r window as (O_1, O_2, O_3) with the unused
// trailing axes size 1. The host moves those unused axes to the front, so the
// output is row-major over (N, C, D, H, W) with W the innermost resized axis.
// Each thread writes VEC consecutive outputs of one or more W rows: it maps
// its VEC W coordinates once and each row's D and H coordinates once. The host
// picks the widest store of 16, 8, 4 or 2 bytes whose VEC divides the row
// length and whose width divides the output alignment, else VEC = 1. Nearest
// (mode=0) copies the selected sample; linear (mode=1) blends W, then H, then
// D, the same f32 order for every rank. (N, C) is pass-through. An axis
// samples with its ONNX scale when hip_resize_scaled supplies one (> 0), else
// with `out_dim / in_dim`.
//
// When the innermost axis passes through (equal extents and unit scale, as
// the channel axis of a channels-last tensor does), every coordinate
// transform maps it to itself. The pass-through kernels then load the VEC
// elements of each source sample as one vector and blend only the resized
// axes, instead of gathering and resampling the innermost axis per element.
//
// The source coordinate divides by the scale, as ONNX defines it. A multiply
// by a reciprocal moves exact boundaries: with scale 3, 3 * (1 / 3.0f) floors
// to 0, not 1.

namespace {

template <typename T> __device__ inline float to_float(T v);
template <> __device__ inline float to_float<float>(float v) { return v; }
template <> __device__ inline float to_float<__half>(__half v) {
  return __half2float(v);
}
template <> __device__ inline float to_float<hip_bfloat16>(hip_bfloat16 v) {
  return static_cast<float>(v);
}
template <> __device__ inline float to_float<double>(double v) {
  return static_cast<float>(v);
}

template <typename T> __device__ inline T from_float(float v);
template <> __device__ inline float from_float<float>(float v) { return v; }
template <> __device__ inline __half from_float<__half>(float v) {
  return __float2half(v);
}
template <> __device__ inline hip_bfloat16 from_float<hip_bfloat16>(float v) {
  return hip_bfloat16(v);
}
template <> __device__ inline double from_float<double>(float v) {
  return static_cast<double>(v);
}
// Integer linear interpolates the stored codes. A convex blend stays inside
// the input range, and the store truncates toward zero.
template <> __device__ inline float to_float<uint8_t>(uint8_t v) {
  return static_cast<float>(v);
}
template <> __device__ inline float to_float<int8_t>(int8_t v) {
  return static_cast<float>(v);
}
template <> __device__ inline uint8_t from_float<uint8_t>(float v) {
  return static_cast<uint8_t>(v);
}
template <> __device__ inline int8_t from_float<int8_t>(float v) {
  return static_cast<int8_t>(v);
}

// Map output coord -> continuous input coord per the chosen mode.
// `onnx_scale` is the supplied ONNX scale (output / input), or 0 to use
// out_dim / in_dim.
__device__ inline float coord_to_input(int o, int out_dim, int in_dim,
                                       int coord_transform, float onnx_scale) {
  float scale = onnx_scale > 0.0f
                    ? onnx_scale
                    : static_cast<float>(out_dim) / static_cast<float>(in_dim);
  switch (coord_transform) {
    case 0: { // half_pixel
      // x_original = (x_resized + 0.5) / scale - 0.5
      return (static_cast<float>(o) + 0.5f) / scale - 0.5f;
    }
    case 1: { // asymmetric
      return static_cast<float>(o) / scale;
    }
    case 2: { // align_corners
      if (out_dim == 1) return 0.0f;
      return static_cast<float>(o) *
             static_cast<float>(in_dim - 1) /
             static_cast<float>(out_dim - 1);
    }
    case 3: { // pytorch_half_pixel
      // Same map as half_pixel, except an output axis of length 1 samples
      // input coordinate 0.
      if (out_dim == 1)
        return 0.0f;
      return (static_cast<float>(o) + 0.5f) / scale - 0.5f;
    }
    default:
      return static_cast<float>(o);
  }
}

__device__ inline int nearest_round(float x, int nearest_mode) {
  // ONNX nearest_mode:
  //   0 = round_prefer_floor: ties go DOWN
  //   1 = round_prefer_ceil:  ties go UP
  //   2 = floor
  //   3 = ceil
  switch (nearest_mode) {
    case 1: return static_cast<int>(floorf(x + 0.5f));
    case 2: return static_cast<int>(floorf(x));
    case 3: return static_cast<int>(ceilf(x));
    case 0:
    default: return static_cast<int>(ceilf(x - 0.5f));
  }
}

__device__ inline int clamp_index(int i, int dim) {
  return i < 0 ? 0 : (i >= dim ? dim - 1 : i);
}

// The launcher keeps every window extent at or below kMaxSampledExtent, so the
// input coordinate, and the int it rounds to, stay well inside int range.
__device__ inline int nearest_index(int o, int out_dim, int in_dim,
                                    int coord_transform, int nearest_mode,
                                    float scale) {
  return clamp_index(
      nearest_round(coord_to_input(o, out_dim, in_dim, coord_transform, scale),
                    nearest_mode),
      in_dim);
}

struct LinearTap {
  int lo;
  int hi;
  float t;
};

__device__ inline LinearTap linear_tap(int o, int out_dim, int in_dim,
                                       int coord_transform, float scale) {
  float x = coord_to_input(o, out_dim, in_dim, coord_transform, scale);
  int lo = static_cast<int>(floorf(x));
  return {clamp_index(lo, in_dim), clamp_index(lo + 1, in_dim),
          x - static_cast<float>(lo)};
}

// One launch after the unused axes moved to the front. Every extent fits in
// int, and rows (N * C * out_d * out_h) fits in int.
struct RowShape {
  int in_d, in_h, in_w;
  int out_d, out_h, out_w;
  int rows;
  int lanes; // out_w / VEC
  float s_d, s_h, s_w;
};

template <typename T, int VEC> struct alignas(sizeof(T) * VEC) VecOf {
  T v[VEC];
};

// grid.x * blockDim.x and grid.y * blockDim.y must each fit in 32 bits, so
// the host caps both grid dimensions and the kernels loop over rows and over
// the lanes of a long row. The loop counters are 64-bit: rows and lanes may be
// as large as INT32_MAX, and adding a stride to the last one must not wrap.
__device__ inline void decode_row(const RowShape& s, int row, int& nc, int& od,
                                  int& oh) {
  oh = row % s.out_h;
  int t = row / s.out_h;
  od = t % s.out_d;
  nc = t / s.out_d;
}

__device__ inline int first_row() {
  return static_cast<int>(blockIdx.x * blockDim.y + threadIdx.y);
}

__device__ inline int row_stride() {
  return static_cast<int>(gridDim.x * blockDim.y);
}

__device__ inline int first_lane() {
  return static_cast<int>(blockIdx.y * blockDim.x + threadIdx.x);
}

__device__ inline int lane_stride() {
  return static_cast<int>(gridDim.y * blockDim.x);
}

template <typename T, int VEC>
__device__ __forceinline__ void
resize_nearest_rows_device(const T* __restrict__ input, T* __restrict__ output,
                           const RowShape& s, int coord_transform,
                           int nearest_mode) {
  // The W samples depend only on the lane, so a thread maps them once and
  // reuses them for each of its rows.
  for (int64_t lane = first_lane(); lane < s.lanes; lane += lane_stride()) {
    int w0 = static_cast<int>(lane) * VEC;
    int iw[VEC];
#pragma unroll
    for (int k = 0; k < VEC; ++k)
      iw[k] = nearest_index(w0 + k, s.out_w, s.in_w, coord_transform,
                            nearest_mode, s.s_w);
    for (int64_t row = first_row(); row < s.rows; row += row_stride()) {
      int nc, od, oh;
      decode_row(s, static_cast<int>(row), nc, od, oh);
      int id = nearest_index(od, s.out_d, s.in_d, coord_transform,
                             nearest_mode, s.s_d);
      int ih = nearest_index(oh, s.out_h, s.in_h, coord_transform,
                             nearest_mode, s.s_h);
      const T* src =
          input +
          ((static_cast<int64_t>(nc) * s.in_d + id) * s.in_h + ih) * s.in_w;
      T* dst = output + static_cast<int64_t>(row) * s.out_w;
      VecOf<T, VEC> out;
#pragma unroll
      for (int k = 0; k < VEC; ++k)
        out.v[k] = src[iw[k]];
      *reinterpret_cast<VecOf<T, VEC>*>(dst + w0) = out;
    }
  }
}

#if !defined(HIP_EP_DEVICE_ONLY)
template <typename T, int VEC>
__global__ void resize_nearest_rows_kernel(const T* __restrict__ input,
                                           T* __restrict__ output, RowShape s,
                                           int coord_transform,
                                           int nearest_mode) {
  resize_nearest_rows_device<T, VEC>(input, output, s, coord_transform,
                                     nearest_mode);
}
#endif // !defined(HIP_EP_DEVICE_ONLY)

// Every product and sum rounds to f32 on its own: with contraction, which
// product the compiler fuses into an FMA changes the last bit.
template <typename T>
__device__ inline float lerp_w(const T* row, const LinearTap& w) {
#pragma clang fp contract(off)
  return to_float<T>(row[w.lo]) * (1.0f - w.t) + to_float<T>(row[w.hi]) * w.t;
}

// Linear resampling with the innermost axis resized runs on one flat index
// over (row group, lane slot), with the coordinate transform a template
// parameter rather than a per-tap switch. A row has `lane_slots` slots, of
// which the first s.lanes write. The host picks the layout (see
// launch_linear_flat): when every axis grows or keeps its extent, slots equal
// lanes, so rows pack back to back and a block has no idle threads; when an
// axis shrinks, slots round up to a power of two (a multiple of 256 past 256)
// so waves and blocks stay on whole rows. A thread's rows are `row_step`
// apart: consecutive rows when the output grows, so they share input rows in
// cache, or one row group apart when it shrinks, so concurrently running waves
// read adjacent input rows.
//
// The host passes each axis's effective scale and, when the scale is a power
// of two, its reciprocal: the multiply is then exact, so the result matches
// the division bit for bit. The unused front axes (D below rank 3, H below
// rank 2) map to index 0 with weight 0, so the kernel skips them instead of
// blending a sample with itself.
struct LinearAxes {
  float scale[3]; // d, h, w
  float inv[3];   // 1 / scale when that is exact, else 0
};

template <int kCT>
__device__ inline float coord_ct(int o, int out_dim, int in_dim, float scale,
                                 float inv) {
  if constexpr (kCT == 2) { // align_corners
    if (out_dim == 1) return 0.0f;
    return static_cast<float>(o) * static_cast<float>(in_dim - 1) /
           static_cast<float>(out_dim - 1);
  } else {
    if constexpr (kCT == 3) // pytorch_half_pixel
      if (out_dim == 1) return 0.0f;
    const float x = kCT == 1 ? static_cast<float>(o)
                             : static_cast<float>(o) + 0.5f;
    const float m = inv > 0.0f ? x * inv : x / scale;
    return kCT == 1 ? m : m - 0.5f;
  }
}

template <int kCT>
__device__ inline LinearTap linear_tap_ct(int o, int out_dim, int in_dim,
                                          float scale, float inv) {
  float x = coord_ct<kCT>(o, out_dim, in_dim, scale, inv);
  int lo = static_cast<int>(floorf(x));
  return {clamp_index(lo, in_dim), clamp_index(lo + 1, in_dim),
          x - static_cast<float>(lo)};
}

template <typename T, int VEC, int kCT>
__device__ __forceinline__ void
resize_linear_flat_device(const T* __restrict__ input, T* __restrict__ output,
                          const RowShape& s, int spatial_rank,
                          const LinearAxes& ax, uint32_t lane_slots,
                          int rows_per_thread, int row_step, uint32_t items) {
  const int64_t plane = static_cast<int64_t>(s.in_h) * s.in_w;
  const uint32_t stride = gridDim.x * blockDim.x;
  for (uint32_t g = blockIdx.x * blockDim.x + threadIdx.x; g < items;
       g += stride) {
    const int lane = static_cast<int>(g % lane_slots);
    const int group = static_cast<int>(g / lane_slots);
    if (lane >= s.lanes) continue;
    const int w0 = lane * VEC;
    LinearTap tws[VEC];
#pragma unroll
    for (int k = 0; k < VEC; ++k)
      tws[k] = linear_tap_ct<kCT>(w0 + k, s.out_w, s.in_w, ax.scale[2],
                                  ax.inv[2]);
    // Unsigned: the step past the last row can exceed INT32_MAX.
    const unsigned rows = static_cast<unsigned>(s.rows);
    unsigned row = static_cast<unsigned>(group);
    unsigned row_end = rows;
    if (row_step == 1) {
      row *= static_cast<unsigned>(rows_per_thread);
      row_end = min(rows, row + static_cast<unsigned>(rows_per_thread));
    }
    for (; row < row_end; row += static_cast<unsigned>(row_step)) {
      int nc, od, oh;
      decode_row(s, static_cast<int>(row), nc, od, oh);
      LinearTap td = {0, 0, 0.0f};
      LinearTap th = {0, 0, 0.0f};
      if (spatial_rank >= 3)
        td = linear_tap_ct<kCT>(od, s.out_d, s.in_d, ax.scale[0], ax.inv[0]);
      if (spatial_rank >= 2)
        th = linear_tap_ct<kCT>(oh, s.out_h, s.in_h, ax.scale[1], ax.inv[1]);

      const T* base = input + static_cast<int64_t>(nc) * s.in_d * plane;
      const T* r00 =
          base + td.lo * plane + static_cast<int64_t>(th.lo) * s.in_w;
      const T* r01 =
          base + td.lo * plane + static_cast<int64_t>(th.hi) * s.in_w;
      const T* r10 =
          base + td.hi * plane + static_cast<int64_t>(th.lo) * s.in_w;
      const T* r11 =
          base + td.hi * plane + static_cast<int64_t>(th.hi) * s.in_w;

      T* dst = output + static_cast<int64_t>(row) * s.out_w;
      VecOf<T, VEC> out;
#pragma unroll
      for (int k = 0; k < VEC; ++k) {
#pragma clang fp contract(off)
        const LinearTap& tw = tws[k];
        float v = lerp_w(r00, tw);
        if (spatial_rank >= 2) {
          v = v * (1.0f - th.t) + lerp_w(r01, tw) * th.t;
          if (spatial_rank >= 3) {
            float v1 =
                lerp_w(r10, tw) * (1.0f - th.t) + lerp_w(r11, tw) * th.t;
            v = v * (1.0f - td.t) + v1 * td.t;
          }
        }
        out.v[k] = from_float<T>(v);
      }
      *reinterpret_cast<VecOf<T, VEC>*>(dst + w0) = out;
    }
  }
}

// Pass-through innermost axis: out_w == in_w and lane k of every output reads
// lane k of its source rows, so each source row is one aligned vector load.
template <typename T, int VEC>
__device__ inline VecOf<T, VEC> load_vec(const T* p) {
  return *reinterpret_cast<const VecOf<T, VEC>*>(p);
}

template <typename T, int VEC>
__device__ __forceinline__ void
resize_nearest_passthrough_device(const T* __restrict__ input,
                                  T* __restrict__ output, const RowShape& s,
                                  int coord_transform, int nearest_mode) {
  for (int64_t row = first_row(); row < s.rows; row += row_stride()) {
    int nc, od, oh;
    decode_row(s, static_cast<int>(row), nc, od, oh);
    int id = nearest_index(od, s.out_d, s.in_d, coord_transform, nearest_mode,
                           s.s_d);
    int ih = nearest_index(oh, s.out_h, s.in_h, coord_transform, nearest_mode,
                           s.s_h);
    const T* src =
        input +
        ((static_cast<int64_t>(nc) * s.in_d + id) * s.in_h + ih) * s.in_w;
    T* dst = output + static_cast<int64_t>(row) * s.out_w;
    for (int64_t lane = first_lane(); lane < s.lanes; lane += lane_stride()) {
      int w0 = static_cast<int>(lane) * VEC;
      *reinterpret_cast<VecOf<T, VEC>*>(dst + w0) = load_vec<T, VEC>(src + w0);
    }
  }
}

// Blends H, then D, in the same f32 order as resize_linear_flat_kernel; the
// skipped innermost blend has weight 0 there.
template <typename T, int VEC>
__device__ __forceinline__ void
resize_linear_passthrough_device(const T* __restrict__ input,
                                 T* __restrict__ output, const RowShape& s,
                                 int spatial_rank, int coord_transform) {
  const int64_t plane = static_cast<int64_t>(s.in_h) * s.in_w;
  for (int64_t row = first_row(); row < s.rows; row += row_stride()) {
    int nc, od, oh;
    decode_row(s, static_cast<int>(row), nc, od, oh);
    LinearTap td = {0, 0, 0.0f};
    if (spatial_rank >= 3)
      td = linear_tap(od, s.out_d, s.in_d, coord_transform, s.s_d);
    LinearTap th = linear_tap(oh, s.out_h, s.in_h, coord_transform, s.s_h);

    const T* base = input + static_cast<int64_t>(nc) * s.in_d * plane;
    const T* r00 = base + td.lo * plane + static_cast<int64_t>(th.lo) * s.in_w;
    const T* r01 = base + td.lo * plane + static_cast<int64_t>(th.hi) * s.in_w;
    const T* r10 = base + td.hi * plane + static_cast<int64_t>(th.lo) * s.in_w;
    const T* r11 = base + td.hi * plane + static_cast<int64_t>(th.hi) * s.in_w;
    T* dst = output + static_cast<int64_t>(row) * s.out_w;

    for (int64_t lane = first_lane(); lane < s.lanes; lane += lane_stride()) {
      int w0 = static_cast<int>(lane) * VEC;
      VecOf<T, VEC> a = load_vec<T, VEC>(r00 + w0);
      VecOf<T, VEC> b = load_vec<T, VEC>(r01 + w0);
      VecOf<T, VEC> c = a, d = b;
      if (spatial_rank >= 3) {
        c = load_vec<T, VEC>(r10 + w0);
        d = load_vec<T, VEC>(r11 + w0);
      }
      VecOf<T, VEC> out;
#pragma unroll
      for (int k = 0; k < VEC; ++k) {
#pragma clang fp contract(off)
        float v = to_float<T>(a.v[k]) * (1.0f - th.t) +
                  to_float<T>(b.v[k]) * th.t;
        if (spatial_rank >= 3) {
          float v1 = to_float<T>(c.v[k]) * (1.0f - th.t) +
                     to_float<T>(d.v[k]) * th.t;
          v = v * (1.0f - td.t) + v1 * td.t;
        }
        out.v[k] = from_float<T>(v);
      }
      *reinterpret_cast<VecOf<T, VEC>*>(dst + w0) = out;
    }
  }
}

#if defined(HIP_EP_DEVICE_ONLY)
} // namespace

#define HIPEP_NATIVE_RESIZE_NEAREST_VEC(bsuf, T, VEC)                          \
  extern "C" __global__ __launch_bounds__(256) void                            \
  hipep_native_resize_nearest_rows_##bsuf##_v##VEC(                            \
      const T* __restrict__ input, T* __restrict__ output, int in_d, int in_h, \
      int in_w, int out_d, int out_h, int out_w, int rows, int lanes,          \
      float s_d, float s_h, float s_w, int coord_transform,                    \
      int nearest_mode) {                                                      \
    RowShape s{in_d, in_h, in_w, out_d, out_h, out_w, rows, lanes, s_d, s_h,   \
               s_w};                                                           \
    resize_nearest_rows_device<T, VEC>(input, output, s, coord_transform,      \
                                       nearest_mode);                          \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(256) void                            \
  hipep_native_resize_nearest_pass_##bsuf##_v##VEC(                            \
      const T* __restrict__ input, T* __restrict__ output, int in_d, int in_h, \
      int in_w, int out_d, int out_h, int out_w, int rows, int lanes,          \
      float s_d, float s_h, float s_w, int coord_transform,                    \
      int nearest_mode) {                                                      \
    RowShape s{in_d, in_h, in_w, out_d, out_h, out_w, rows, lanes, s_d, s_h,   \
               s_w};                                                           \
    resize_nearest_passthrough_device<T, VEC>(input, output, s,                \
                                              coord_transform, nearest_mode);  \
  }

HIPEP_NATIVE_RESIZE_NEAREST_VEC(b1, uint8_t, 1)
HIPEP_NATIVE_RESIZE_NEAREST_VEC(b1, uint8_t, 2)
HIPEP_NATIVE_RESIZE_NEAREST_VEC(b1, uint8_t, 4)
HIPEP_NATIVE_RESIZE_NEAREST_VEC(b1, uint8_t, 8)
HIPEP_NATIVE_RESIZE_NEAREST_VEC(b1, uint8_t, 16)
HIPEP_NATIVE_RESIZE_NEAREST_VEC(b2, uint16_t, 1)
HIPEP_NATIVE_RESIZE_NEAREST_VEC(b2, uint16_t, 2)
HIPEP_NATIVE_RESIZE_NEAREST_VEC(b2, uint16_t, 4)
HIPEP_NATIVE_RESIZE_NEAREST_VEC(b2, uint16_t, 8)
HIPEP_NATIVE_RESIZE_NEAREST_VEC(b4, uint32_t, 1)
HIPEP_NATIVE_RESIZE_NEAREST_VEC(b4, uint32_t, 2)
HIPEP_NATIVE_RESIZE_NEAREST_VEC(b4, uint32_t, 4)
HIPEP_NATIVE_RESIZE_NEAREST_VEC(b8, uint64_t, 1)
HIPEP_NATIVE_RESIZE_NEAREST_VEC(b8, uint64_t, 2)

#define HIPEP_NATIVE_RESIZE_LINEAR_FLAT_CT(dsuf, T, VEC, CT)                   \
  extern "C" __global__ __launch_bounds__(256) void                            \
  hipep_native_resize_linear_flat_##dsuf##_v##VEC##_ct##CT(                    \
      const T* __restrict__ input, T* __restrict__ output, int in_d, int in_h, \
      int in_w, int out_d, int out_h, int out_w, int rows, int lanes,          \
      float s_d, float s_h, float s_w, int spatial_rank, float ax_sd,          \
      float ax_sh, float ax_sw, float ax_id, float ax_ih, float ax_iw,         \
      uint32_t lane_slots, int rows_per_thread, int row_step,                  \
      uint32_t items) {                                                        \
    RowShape s{in_d, in_h, in_w, out_d, out_h, out_w, rows, lanes, s_d, s_h,   \
               s_w};                                                           \
    LinearAxes ax{{ax_sd, ax_sh, ax_sw}, {ax_id, ax_ih, ax_iw}};               \
    resize_linear_flat_device<T, VEC, CT>(input, output, s, spatial_rank, ax,  \
                                          lane_slots, rows_per_thread,         \
                                          row_step, items);                    \
  }

#define HIPEP_NATIVE_RESIZE_LINEAR_VEC(dsuf, T, VEC)                           \
  HIPEP_NATIVE_RESIZE_LINEAR_FLAT_CT(dsuf, T, VEC, 0)                          \
  HIPEP_NATIVE_RESIZE_LINEAR_FLAT_CT(dsuf, T, VEC, 1)                          \
  HIPEP_NATIVE_RESIZE_LINEAR_FLAT_CT(dsuf, T, VEC, 2)                          \
  HIPEP_NATIVE_RESIZE_LINEAR_FLAT_CT(dsuf, T, VEC, 3)                          \
  extern "C" __global__ __launch_bounds__(256) void                            \
  hipep_native_resize_linear_pass_##dsuf##_v##VEC(                             \
      const T* __restrict__ input, T* __restrict__ output, int in_d, int in_h, \
      int in_w, int out_d, int out_h, int out_w, int rows, int lanes,          \
      float s_d, float s_h, float s_w, int spatial_rank,                       \
      int coord_transform) {                                                   \
    RowShape s{in_d, in_h, in_w, out_d, out_h, out_w, rows, lanes, s_d, s_h,   \
               s_w};                                                           \
    resize_linear_passthrough_device<T, VEC>(input, output, s, spatial_rank,   \
                                             coord_transform);                 \
  }

HIPEP_NATIVE_RESIZE_LINEAR_VEC(f16, __half, 1)
HIPEP_NATIVE_RESIZE_LINEAR_VEC(f16, __half, 2)
HIPEP_NATIVE_RESIZE_LINEAR_VEC(f16, __half, 4)
HIPEP_NATIVE_RESIZE_LINEAR_VEC(f16, __half, 8)
HIPEP_NATIVE_RESIZE_LINEAR_VEC(bf16, hip_bfloat16, 1)
HIPEP_NATIVE_RESIZE_LINEAR_VEC(bf16, hip_bfloat16, 2)
HIPEP_NATIVE_RESIZE_LINEAR_VEC(bf16, hip_bfloat16, 4)
HIPEP_NATIVE_RESIZE_LINEAR_VEC(bf16, hip_bfloat16, 8)
HIPEP_NATIVE_RESIZE_LINEAR_VEC(f32, float, 1)
HIPEP_NATIVE_RESIZE_LINEAR_VEC(f32, float, 2)
HIPEP_NATIVE_RESIZE_LINEAR_VEC(f32, float, 4)

#undef HIPEP_NATIVE_RESIZE_LINEAR_VEC
#undef HIPEP_NATIVE_RESIZE_LINEAR_FLAT_CT
#undef HIPEP_NATIVE_RESIZE_NEAREST_VEC

#else // !defined(HIP_EP_DEVICE_ONLY)

template <typename T, int VEC, int kCT>
__global__ void __launch_bounds__(256)
resize_linear_flat_kernel(const T* __restrict__ input, T* __restrict__ output,
                          RowShape s, int spatial_rank, LinearAxes ax,
                          uint32_t lane_slots, int rows_per_thread,
                          int row_step, uint32_t items) {
  resize_linear_flat_device<T, VEC, kCT>(input, output, s, spatial_rank, ax,
                                         lane_slots, rows_per_thread, row_step,
                                         items);
}

template <typename T, int VEC>
__global__ void resize_nearest_passthrough_kernel(const T* __restrict__ input,
                                                  T* __restrict__ output,
                                                  RowShape s,
                                                  int coord_transform,
                                                  int nearest_mode) {
  resize_nearest_passthrough_device<T, VEC>(input, output, s, coord_transform,
                                            nearest_mode);
}

template <typename T, int VEC>
__global__ void resize_linear_passthrough_kernel(const T* __restrict__ input,
                                                 T* __restrict__ output,
                                                 RowShape s, int spatial_rank,
                                                 int coord_transform) {
  resize_linear_passthrough_device<T, VEC>(input, output, s, spatial_rank,
                                           coord_transform);
}

// a * b into out; false when the product overflows int64.
static bool checked_mul(int64_t a, int64_t b, int64_t& out) {
  return !__builtin_mul_overflow(a, b, &out);
}

// A float input coordinate addresses every index only up to 2^24; beyond that
// the sampled pixel would already be wrong. Rejecting larger window extents
// also keeps the per-output tap math in int.
constexpr int64_t kMaxSampledExtent = int64_t{1} << 24;

// Moves the unused trailing axes of a rank-r window to the front, so
// (d0, .., d_{r-1}, 1, ..) becomes (1, .., d0, .., d_{r-1}) with W last.
static bool make_row_shape(int spatial_rank, int64_t N, int64_t C,
                           const int64_t in[3], const int64_t out[3],
                           const float scales[3], int vec, RowShape& s) {
  int shift = 3 - spatial_rank;
  int64_t din[3], dout[3];
  float sc[3];
  for (int i = 0; i < 3; ++i) {
    din[i] = i < shift ? 1 : in[i - shift];
    dout[i] = i < shift ? 1 : out[i - shift];
    sc[i] = i < shift ? 0.0f : scales[i - shift];
    if (din[i] > kMaxSampledExtent || dout[i] > kMaxSampledExtent)
      return false;
  }
  int64_t rows = 1;
  for (int64_t extent : {N, C, dout[0], dout[1]})
    if (!checked_mul(rows, extent, rows))
      return false;
  if (rows > INT32_MAX)
    return false;
  s = {static_cast<int>(din[0]),  static_cast<int>(din[1]),
       static_cast<int>(din[2]),  static_cast<int>(dout[0]),
       static_cast<int>(dout[1]), static_cast<int>(dout[2]),
       static_cast<int>(rows),    static_cast<int>(dout[2] / vec),
       sc[0],                     sc[1],
       sc[2]};
  return true;
}

// A smaller cap lets a test cover the row and lane loops with small tensors.
#ifndef HIP_RESIZE_MAX_GRID
#define HIP_RESIZE_MAX_GRID 65535u
#endif

// The block spans the row's lanes (up to 256 threads) and packs several rows
// when a row needs fewer lanes. Short rows (a channels-last pixel) pack rows
// below wave width, so adjacent rows, which are adjacent in memory, share a
// wave instead of leaving its threads idle.
//
// The nearest row kernel reuses a lane's W samples across its rows, so when
// there are rows to spare each thread takes up to kRowsPerThread of them while
// the launch keeps at least kMinRowBlocks blocks to fill the GPU.
constexpr unsigned kRowsPerThread = 4;
constexpr unsigned kMinRowBlocks = 512;

static void row_launch_config(const RowShape& s, bool share_taps, dim3& grid,
                              dim3& block) {
  unsigned bx = 1;
  while (bx < static_cast<unsigned>(s.lanes) && bx < 256)
    bx *= 2;
  unsigned by = 256 / bx;
  unsigned row_blocks = (static_cast<unsigned>(s.rows) + by - 1) / by;
  if (share_taps) {
    unsigned shared = (row_blocks + kRowsPerThread - 1) / kRowsPerThread;
    row_blocks = shared > kMinRowBlocks ? shared
                 : row_blocks > kMinRowBlocks ? kMinRowBlocks
                                              : row_blocks;
  }
  unsigned lane_blocks = (static_cast<unsigned>(s.lanes) + bx - 1) / bx;
  block = dim3(bx, by);
  grid = dim3(row_blocks < HIP_RESIZE_MAX_GRID ? row_blocks
                                               : HIP_RESIZE_MAX_GRID,
              lane_blocks < HIP_RESIZE_MAX_GRID ? lane_blocks
                                                : HIP_RESIZE_MAX_GRID);
}

// The widest access of 16, 8, 4 or 2 bytes that tiles the row and keeps every
// row start aligned; else one element per access. `input` is null unless the
// pass-through kernels also load vectors from it; its rows are out_w long.
template <typename T>
static int pick_vec(int64_t out_w, const void* output, const void* input) {
  for (int bytes = 16; bytes >= 2; bytes /= 2) {
    if (bytes < static_cast<int>(sizeof(T)))
      break;
    int vec = bytes / static_cast<int>(sizeof(T));
    if (vec > 1 && out_w % vec == 0 &&
        reinterpret_cast<uintptr_t>(output) % bytes == 0 &&
        reinterpret_cast<uintptr_t>(input) % bytes == 0)
      return vec;
  }
  return 1;
}

// Launches the <T, VEC> instantiation that matches `vec`, a power of two up
// to 16 bytes. A linear resize of the innermost axis goes through
// launch_linear_flat instead.
template <typename T, bool kLinear, bool kPassthrough, int VEC>
static void launch_vec(int vec, dim3 grid, dim3 block, hipStream_t stream,
                       const T* x, T* y, const RowShape& s, int spatial_rank,
                       int coord_transform, int nearest_mode) {
  static_assert(kPassthrough || !kLinear,
                "linear row resampling uses resize_linear_flat_kernel");
  if constexpr (VEC > 1) {
    if (vec != VEC) {
      launch_vec<T, kLinear, kPassthrough, VEC / 2>(
          vec, grid, block, stream, x, y, s, spatial_rank, coord_transform,
          nearest_mode);
      return;
    }
  }
  if constexpr (kLinear)
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(resize_linear_passthrough_kernel<T, VEC>), grid, block,
        0, stream, x, y, s, spatial_rank, coord_transform);
  else if constexpr (kPassthrough)
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(resize_nearest_passthrough_kernel<T, VEC>), grid,
        block, 0, stream, x, y, s, coord_transform, nearest_mode);
  else
    hipLaunchKernelGGL(HIP_KERNEL_NAME(resize_nearest_rows_kernel<T, VEC>),
                       grid, block, 0, stream, x, y, s, coord_transform,
                       nearest_mode);
}

// The scale the kernels sample an axis with (see coord_to_input), and its
// reciprocal when that is a power of two so the multiply is exact.
static void linear_axis(int out_dim, int in_dim, float onnx_scale, float& scale,
                        float& inv) {
  scale = onnx_scale > 0.0f
              ? onnx_scale
              : static_cast<float>(out_dim) / static_cast<float>(in_dim);
  int exp = 0;
  inv = (std::isfinite(scale) && scale > 0.0f &&
         std::frexp(scale, &exp) == 0.5f)
            ? 1.0f / scale
            : 0.0f;
}

struct FlatLaunch {
  dim3 grid;
  uint32_t lane_slots;
  int rows_per_thread;
  int row_step;
  uint32_t items;
};

#define HIP_RESIZE_LAUNCH_FLAT(CT)                                            \
  hipLaunchKernelGGL(HIP_KERNEL_NAME(resize_linear_flat_kernel<T, VEC, CT>), \
                     f.grid, dim3(256), 0, stream, x, y, s, spatial_rank, ax, \
                     f.lane_slots, f.rows_per_thread, f.row_step, f.items)

template <typename T, int VEC>
static void launch_linear_flat_vec(int vec, int coord_transform,
                                   hipStream_t stream, const T* x, T* y,
                                   const RowShape& s, int spatial_rank,
                                   const LinearAxes& ax, const FlatLaunch& f) {
  if constexpr (VEC > 1) {
    if (vec != VEC) {
      launch_linear_flat_vec<T, VEC / 2>(vec, coord_transform, stream, x, y, s,
                                         spatial_rank, ax, f);
      return;
    }
  }
  switch (coord_transform) {
    case 0: HIP_RESIZE_LAUNCH_FLAT(0); break;
    case 1: HIP_RESIZE_LAUNCH_FLAT(1); break;
    case 2: HIP_RESIZE_LAUNCH_FLAT(2); break;
    default: HIP_RESIZE_LAUNCH_FLAT(3); break;
  }
}

#undef HIP_RESIZE_LAUNCH_FLAT

// When every axis grows or keeps its extent, the slots of a row equal its
// lanes, so rows pack back to back, and a thread takes consecutive rows, which
// read the same input rows from cache. When an axis shrinks, every output row
// reads input rows no other row reads and the kernel is bound by memory
// bandwidth: slots round up to a power of two, or past 256 to a multiple of
// 256, so each wave and block stays on whole rows, and a thread's rows are one
// row group apart, so concurrently running waves read adjacent input rows.
// Up to kRowsPerThread rows share a lane's W taps while the launch keeps at
// least kMinRowBlocks blocks of 256 threads; a larger tensor takes more rows
// per thread to keep the flat index within 32 bits. Returns false for a
// coordinate transform with no template instantiation.
template <typename T>
static bool launch_linear_flat(hipStream_t stream, const T* input, T* output,
                               const RowShape& s, int spatial_rank, int vec,
                               int coord_transform) {
  if (coord_transform < 0 || coord_transform > 3) return false;
  LinearAxes ax;
  linear_axis(s.out_d, s.in_d, s.s_d, ax.scale[0], ax.inv[0]);
  linear_axis(s.out_h, s.in_h, s.s_h, ax.scale[1], ax.inv[1]);
  linear_axis(s.out_w, s.in_w, s.s_w, ax.scale[2], ax.inv[2]);
  const bool shrinks =
      s.out_d < s.in_d || s.out_h < s.in_h || s.out_w < s.in_w;
  int64_t slots = s.lanes;
  if (shrinks) {
    int64_t p = 1;
    while (p < s.lanes && p < 256) p *= 2;
    p = (s.lanes + p - 1) / p * p;
    if (p <= INT32_MAX) slots = p;
  }
  const int64_t rows = s.rows;
  const int64_t min_items = static_cast<int64_t>(kMinRowBlocks) * 256;
  int64_t groups = (rows + kRowsPerThread - 1) / kRowsPerThread;
  if (slots * groups < min_items) {
    const int64_t want = (min_items + slots - 1) / slots;
    groups = want < rows ? want : rows;
  }
  while (slots * groups > INT32_MAX) groups = (groups + 1) / 2;
  const int64_t rpt = (rows + groups - 1) / groups;
  const int64_t items = slots * groups;
  const int64_t blocks = (items + 255) / 256;
  FlatLaunch f;
  f.grid = dim3(static_cast<unsigned>(blocks < HIP_RESIZE_MAX_GRID * 64ll
                                          ? blocks
                                          : HIP_RESIZE_MAX_GRID * 64ll));
  f.lane_slots = static_cast<uint32_t>(slots);
  f.rows_per_thread = static_cast<int>(rpt);
  f.row_step = shrinks && groups > 1 ? static_cast<int>(groups) : 1;
  f.items = static_cast<uint32_t>(items);
  launch_linear_flat_vec<T, 16 / sizeof(T)>(vec, coord_transform, stream,
                                            input, output, s, spatial_rank,
                                            ax, f);
  return true;
}

template <typename T, bool kLinear>
static int launch_rows(hipStream_t stream, const void* input, void* output,
                       int spatial_rank, int64_t N, int64_t C,
                       int64_t in0, int64_t in1, int64_t in2,
                       int64_t out0, int64_t out1, int64_t out2,
                       int coord_transform, int nearest_mode,
                       float s0, float s1, float s2) {
  int64_t elements = 1;
  for (int64_t extent : {N, C, out0, out1, out2}) {
    if (!checked_mul(elements, extent, elements)) {
      fprintf(stderr,
              "[custom_kernels] hip_resize: the output element count overflows "
              "int64\n");
      return -1;
    }
  }
  if (elements <= 0) return 0;
  const int64_t in[3] = {in0, in1, in2};
  const int64_t out[3] = {out0, out1, out2};
  const float scales[3] = {s0, s1, s2};
  // A rank-1 window has no resized axis left once the innermost one passes
  // through, so it keeps the general kernel.
  const int last = spatial_rank - 1;
  const bool passthrough = spatial_rank >= 2 && in[last] == out[last] &&
                           (scales[last] == 0.0f || scales[last] == 1.0f);
  int vec = pick_vec<T>(out[last], output, passthrough ? input : nullptr);
  RowShape s;
  if (!make_row_shape(spatial_rank, N, C, in, out, scales, vec, s)) {
    fprintf(stderr,
            "[custom_kernels] hip_resize: a window extent exceeds 2^24 or the "
            "output row count N*C*D*H exceeds INT32_MAX\n");
    return -1;
  }
  const T* x = static_cast<const T*>(input);
  T* y = static_cast<T*>(output);
  dim3 grid, block;
  row_launch_config(s, !passthrough, grid, block);

  (void)hipGetLastError();
  if (passthrough) {
    launch_vec<T, kLinear, true, 16 / sizeof(T)>(
        vec, grid, block, stream, x, y, s, spatial_rank, coord_transform,
        nearest_mode);
  } else if constexpr (kLinear) {
    if (!launch_linear_flat<T>(stream, x, y, s, spatial_rank, vec,
                               coord_transform)) {
      fprintf(stderr,
              "[custom_kernels] hip_resize: bad coord_transform=%d\n",
              coord_transform);
      return -1;
    }
  } else {
    launch_vec<T, false, false, 16 / sizeof(T)>(
        vec, grid, block, stream, x, y, s, spatial_rank, coord_transform,
        nearest_mode);
  }
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_resize launch failed: %s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}

template <typename T>
static int launch_nearest(hipStream_t stream, const void* input, void* output,
                          int spatial_rank, int64_t N, int64_t C,
                          int64_t in0, int64_t in1, int64_t in2,
                          int64_t out0, int64_t out1, int64_t out2,
                          int coord_transform, int nearest_mode,
                          float s0, float s1, float s2) {
  return launch_rows<T, false>(stream, input, output, spatial_rank, N, C, in0,
                               in1, in2, out0, out1, out2, coord_transform,
                               nearest_mode, s0, s1, s2);
}

template <typename T>
static int launch(hipStream_t stream, const void* input, void* output,
                  int spatial_rank, int64_t N, int64_t C,
                  int64_t in0, int64_t in1, int64_t in2,
                  int64_t out0, int64_t out1, int64_t out2,
                  int mode, int coord_transform, int nearest_mode,
                  float s0, float s1, float s2) {
  if (mode == 0)
    return launch_nearest<T>(stream, input, output, spatial_rank, N, C, in0,
                             in1, in2, out0, out1, out2, coord_transform,
                             nearest_mode, s0, s1, s2);
  return launch_rows<T, true>(stream, input, output, spatial_rank, N, C, in0,
                              in1, in2, out0, out1, out2, coord_transform,
                              nearest_mode, s0, s1, s2);
}

static int resize_dispatch(void* stream, const void* input, void* output,
                           int hip_dtype, int spatial_rank, int64_t N,
                           int64_t C, int64_t in_d0, int64_t in_d1,
                           int64_t in_d2, int64_t out_d0, int64_t out_d1,
                           int64_t out_d2, int mode, int coord_transform,
                           int nearest_mode, float s0, float s1, float s2) {
  if (spatial_rank < 1 || spatial_rank > 3) {
    fprintf(stderr,
            "[custom_kernels] hip_resize: unsupported spatial_rank=%d\n",
            spatial_rank);
    return -1;
  }
  if (mode != 0 && mode != 1) {
    fprintf(stderr, "[custom_kernels] hip_resize: bad mode=%d\n", mode);
    return -1;
  }

  hipStream_t hip_stream = static_cast<hipStream_t>(stream);

  CUSTOM_KERNELS_DEBUG_LOG(
      "[custom_kernels] hip_resize: dtype=%d spatial_rank=%d N=%lld C=%lld "
      "in=[%lld,%lld,%lld] out=[%lld,%lld,%lld] mode=%d ct=%d nearest=%d "
      "scales=[%g,%g,%g]\n",
      hip_dtype, spatial_rank, (long long)N, (long long)C,
      (long long)in_d0, (long long)in_d1, (long long)in_d2,
      (long long)out_d0, (long long)out_d1, (long long)out_d2,
      mode, coord_transform, nearest_mode, s0, s1, s2);

  switch (hip_dtype) {
    case HIP_DTYPE_FLOAT32:
      return launch<float>(hip_stream, input, output, spatial_rank, N, C,
                           in_d0, in_d1, in_d2, out_d0, out_d1, out_d2,
                           mode, coord_transform, nearest_mode, s0, s1, s2);
    case HIP_DTYPE_FLOAT16:
      return launch<__half>(hip_stream, input, output, spatial_rank, N, C,
                            in_d0, in_d1, in_d2, out_d0, out_d1, out_d2,
                            mode, coord_transform, nearest_mode, s0, s1, s2);
    case HIP_DTYPE_BFLOAT16:
      return launch<hip_bfloat16>(hip_stream, input, output, spatial_rank,
                                  N, C, in_d0, in_d1, in_d2,
                                  out_d0, out_d1, out_d2,
                                  mode, coord_transform, nearest_mode,
                                  s0, s1, s2);
    case HIP_DTYPE_FLOAT64:
      return launch<double>(hip_stream, input, output, spatial_rank, N, C,
                            in_d0, in_d1, in_d2, out_d0, out_d1, out_d2,
                            mode, coord_transform, nearest_mode, s0, s1, s2);
    case HIP_DTYPE_INT8:
      return launch<int8_t>(hip_stream, input, output, spatial_rank, N, C,
                            in_d0, in_d1, in_d2, out_d0, out_d1, out_d2,
                            mode, coord_transform, nearest_mode, s0, s1, s2);
    case HIP_DTYPE_UINT8:
      return launch<uint8_t>(hip_stream, input, output, spatial_rank, N, C,
                             in_d0, in_d1, in_d2, out_d0, out_d1, out_d2,
                             mode, coord_transform, nearest_mode, s0, s1, s2);
    default:
      fprintf(stderr,
              "[custom_kernels] hip_resize: unsupported dtype=%d\n",
              hip_dtype);
      return -1;
  }
}

} // namespace

extern "C" int hip_resize(void* stream,
                          const void* input,
                          void* output,
                          int hip_dtype,
                          int spatial_rank,
                          int64_t N, int64_t C,
                          int64_t in_d0, int64_t in_d1, int64_t in_d2,
                          int64_t out_d0, int64_t out_d1, int64_t out_d2,
                          int mode,
                          int coord_transform,
                          int nearest_mode) {
  return resize_dispatch(stream, input, output, hip_dtype, spatial_rank, N, C,
                         in_d0, in_d1, in_d2, out_d0, out_d1, out_d2, mode,
                         coord_transform, nearest_mode, 0.0f, 0.0f, 0.0f);
}

extern "C" int hip_resize_scaled(void* stream,
                                 const void* input,
                                 void* output,
                                 int hip_dtype,
                                 int spatial_rank,
                                 int64_t N, int64_t C,
                                 int64_t in_d0, int64_t in_d1, int64_t in_d2,
                                 int64_t out_d0, int64_t out_d1,
                                 int64_t out_d2,
                                 int mode,
                                 int coord_transform,
                                 int nearest_mode,
                                 float scale0, float scale1, float scale2) {
  return resize_dispatch(stream, input, output, hip_dtype, spatial_rank, N, C,
                         in_d0, in_d1, in_d2, out_d0, out_d1, out_d2, mode,
                         coord_transform, nearest_mode, scale0, scale1,
                         scale2);
}
#endif // !defined(HIP_EP_DEVICE_ONLY)
