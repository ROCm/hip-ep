/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Derived from the Winograd F(2x2, 3x3) WMMA kernel of AMD MIGraphX
 * (src/targets/gpu/kernels/include/migraphx/kernels/winograd_conv.hpp), which
 * carries this notice:
 *
 * Copyright (c) 2015-2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */
//===- winograd_f23_wmma.h - fp16 Winograd F(2x2, 3x3) WMMA conv ----------===//
//
// The device template of the AOT Winograd conv (winograd_conv_impl.h
// instantiates it): stride 1, pad 1, packed NCHW fp16, one 16-channel block
// per WMMA K step, one 16-wide output-channel block per work group, the
// filter staged in LDS, an fp32 accumulator and a fused epilogue. See
// docs/design/winograd-conv.md.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>
#include <utility>

#include "hip_custom_kernels.h"
#include "winograd_conv.h"

// The WMMA operand format of the device target, by the WMMA generation and
// not by the gfx11/gfx12 name: gfx1170-gfx1172 (gfx11-7-generic) are gfx11
// parts with the gfx12 WMMA format. HIP_WINOGRAD_GFX11 is 1 in the device pass
// of a target with the gfx11 format: the gfx11 WMMA operand layout (vec16
// fragments, permlanex16). Otherwise gfx12's (also what the host pass parses;
// it never runs the device functions).
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx1170__) || defined(__gfx1171__) || defined(__gfx1172__) ||    \
    defined(__gfx11_7_generic__)
#define HIP_WINOGRAD_WMMA_GFX11 0
#elif defined(__GFX11__)
#define HIP_WINOGRAD_WMMA_GFX11 1
#else
#define HIP_WINOGRAD_WMMA_GFX11 0
#endif
// The build selects the same format for the slice (HIP_WINOGRAD_DEVICE_GFX11,
// lib/Runtime/Kernels/CMakeLists.txt); a mismatch is a build error, not a
// wrong operand layout at run time.
#if HIP_WINOGRAD_DEVICE_ENABLED &&                                             \
    HIP_WINOGRAD_DEVICE_GFX11 != HIP_WINOGRAD_WMMA_GFX11
#error "HIP_WINOGRAD_DEVICE_GFX11 does not match the WMMA format of the target"
#endif
#define HIP_WINOGRAD_GFX11 HIP_WINOGRAD_WMMA_GFX11
#else
#define HIP_WINOGRAD_GFX11 0
#endif

namespace hipdnn_ep::winograd {

using index_int = uint32_t;
using diff_int = int32_t;
using half = _Float16;
template <class T, index_int N>
using vec = T __attribute__((ext_vector_type(N)));

// ---- Support: the integral, array, vector and index helpers it uses -------

template <bool B, class T = void> using enable_if_t = std::enable_if_t<B, T>;
#define HIP_WINOGRAD_REQUIRES(...) enable_if_t<__VA_ARGS__, int> = 0

template <class T, T V> struct integral_constant {
  static constexpr T value = V;
  using value_type = T;
  using type = integral_constant;
  constexpr operator value_type() const noexcept { return value; }
};

#define HIP_WINOGRAD_IC_BINARY_OP(op)                                          \
  template <class T, T V, class U, U w>                                        \
  constexpr inline integral_constant<decltype(V op w), (V op w)> operator op(  \
      integral_constant<T, V>, integral_constant<U, w>) noexcept {             \
    return {};                                                                 \
  }
HIP_WINOGRAD_IC_BINARY_OP(+)
HIP_WINOGRAD_IC_BINARY_OP(-)
HIP_WINOGRAD_IC_BINARY_OP(/)
HIP_WINOGRAD_IC_BINARY_OP(>)
#undef HIP_WINOGRAD_IC_BINARY_OP

template <index_int N> using index_constant = integral_constant<index_int, N>;
template <auto V>
static constexpr auto _c = integral_constant<decltype(V), V>{}; // NOLINT

struct swallow {
  template <class... Ts> constexpr swallow(Ts &&...) {}
};

template <index_int...> struct seq {
  using type = seq;
};
template <class, class> struct merge_seq;
template <index_int... Xs, index_int... Ys>
struct merge_seq<seq<Xs...>, seq<Ys...>> : seq<Xs..., (sizeof...(Xs) + Ys)...> {
};
template <index_int N>
struct gens
    : merge_seq<typename gens<N / 2>::type, typename gens<N - N / 2>::type> {};
template <> struct gens<0> : seq<> {};
template <> struct gens<1> : seq<0> {};

template <class F, index_int... Ns>
constexpr auto sequence_c_impl(F &&f, seq<Ns...>) {
  return f(index_constant<Ns>{}...);
}
template <index_int N, class F> constexpr auto sequence_c(F &&f) {
  return sequence_c_impl(f, gens<N>{});
}

template <class F, class... Ts> constexpr void each_args(F f, Ts &&...xs) {
  swallow{(f(static_cast<Ts &&>(xs)), 0)...};
}
template <class F> constexpr void each_args(F) {}

// f(_c<0>), ..., f(_c<N - 1>), unrolled.
template <index_int N, class F> constexpr void repeat_c(F &&f) {
  sequence_c<N>([&](auto... xs) { each_args(f, xs...); });
}

template <class F, class T> constexpr auto fold_impl(F &&, T &&x) {
  return static_cast<T &&>(x);
}
template <class F, class T, class U, class... Ts>
constexpr auto fold_impl(F &&f, T &&x, U &&y, Ts &&...xs) {
  return fold_impl(f, f(static_cast<T &&>(x), static_cast<U &&>(y)),
                   static_cast<Ts &&>(xs)...);
}
template <class F> constexpr auto fold(F f) {
  return [=](auto &&...xs) {
    return fold_impl(f, static_cast<decltype(xs) &&>(xs)...);
  };
}

template <class T, index_int N> struct array {
  using value_type = T;
  T d[N] = {{}};

  constexpr array() = default;
  template <class... Ts,
            HIP_WINOGRAD_REQUIRES(sizeof...(Ts) == N &&
                                  (std::is_convertible<Ts, T>{} && ...))>
  constexpr array(Ts... xs) : d{static_cast<value_type>(xs)...} {}

  constexpr T &operator[](index_int i) { return d[i]; }
  constexpr const T &operator[](index_int i) const { return d[i]; }
  constexpr T *data() { return d; }
  constexpr const T *data() const { return d; }
  constexpr index_constant<N> size() const { return {}; }

  // The multi-dimensional index of linear index idx (last dimension fastest).
  constexpr array multi(T idx) const {
    array result;
    index_int tidx = idx;
    for (diff_int is = result.size() - 1; is > 0; is--) {
      result[is] = tidx % d[is];
      tidx = tidx / d[is];
    }
    result[0] = tidx;
    return result;
  }
};

template <class T> constexpr auto vec_size(T, ...) { // NOLINT
  return index_constant<0>{};
}
template <class T, index_int N> constexpr auto vec_size(vec<T, N>) {
  return index_constant<N>{};
}
template <class T> constexpr auto vec_size() {
  return decltype(vec_size(std::declval<T>())){};
}
template <class... Ts> constexpr auto is_any_vec() {
  if constexpr (sizeof...(Ts) == 0)
    return std::false_type{};
  else
    return std::bool_constant<((vec_size<Ts>() + ...) > 0)>{};
}
template <class T, class I> constexpr auto vec_at(T x, I i) {
  if constexpr (vec_size<T>() == 0)
    return x;
  else
    return x[i];
}
template <class... Ts> constexpr auto common_vec_size() {
  return fold([](auto x, auto y) {
    if constexpr (x > y)
      return x;
    else
      return y;
  })(vec_size<Ts>()...);
}
template <class T, index_int N>
using safe_vec =
    vec<std::conditional_t<std::is_same<T, bool>{}, uint8_t, T>, N>;

// f applied to each element of the vector arguments (or to the scalars).
template <class... Ts> constexpr auto vec_transform(Ts... xs) {
  return [=](auto f) {
    if constexpr (is_any_vec<Ts...>()) {
      using type = decltype(f(vec_at(xs, 0)...));
      constexpr auto size = common_vec_size<Ts...>();
      safe_vec<type, size> result = {0};
      for (int i = 0; i < size; i++)
        result[i] = f(vec_at(xs, i)...);
      return result;
    } else {
      return f(xs...);
    }
  };
}

template <class To, class From> constexpr auto bit_cast(From fr) noexcept {
  return vec_transform(fr)([](auto x) -> To {
    static_assert(sizeof(To) == sizeof(decltype(x)));
    return __builtin_bit_cast(To, x);
  });
}

template <index_int N, class T> __device__ __host__ auto as_vec(T *x) {
  if constexpr (N < 2)
    return x;
  else
    return reinterpret_cast<vec<T, N> *>(x);
}
template <index_int N, class T> __device__ __host__ auto as_vec(const T *x) {
  if constexpr (N < 2)
    return x;
  else
    return reinterpret_cast<const vec<T, N> *>(x);
}

// A buffer descriptor over [p, p + byte_count): raw buffer loads at an offset
// past the end return 0, so bounds tests become an offset select.
template <class T>
__device__ inline __amdgpu_buffer_rsrc_t make_oob_buffer_rsrc(const T *p,
                                                              uint32_t bytes) {
  auto *base = const_cast<T *>(p);
  return __builtin_amdgcn_make_buffer_rsrc(base, 0, bytes, 0x31004000);
}

// Raw buffer load of one 2-byte T; an out-of-range offset reads 0.
template <class T>
__device__ inline T buffer_load(__amdgpu_buffer_rsrc_t rsrc, int byte_offset) {
  static_assert(sizeof(T) == 2, "buffer_load element must be 2 bytes");
  return bit_cast<T>(
      __builtin_amdgcn_raw_buffer_load_b16(rsrc, byte_offset, 0, 0));
}

template <typename T, index_int N, index_int Align = alignof(T)>
struct uninitialized_buffer {
  alignas(Align) char storage[sizeof(T) * N];
  __device__ T *data() { return reinterpret_cast<T *>(storage); }
  __device__ T &operator[](index_int i) { return data()[i]; }
};

// The work item: its local and group ids, and a loop over tasks strided by
// the work-group size NLocal.
template <index_int NLocal> struct index {
  index_int local = 0;
  index_int group = 0;

  constexpr index_constant<NLocal> nlocal() const { return {}; }

  template <class N, class Stride>
  static constexpr auto max_stride_iterations(N n, Stride stride) {
    return (n - _c<1>) / stride + _c<1>;
  }

  // N and Stride are compile-time constants here, with N <= Stride (one task
  // per work item at most).
  template <class F, class N, class Stride>
  static constexpr void for_stride(index_int start, N n, Stride stride, F f) {
    static_assert(max_stride_iterations(n, stride) == 1,
                  "one task per work item at most");
    if constexpr (stride > n) {
      if (start < n)
        f(start);
    } else {
      f(start);
    }
  }

  template <class F, class N> __device__ void local_stride(N n, F f) const {
    for_stride(local, n, nlocal(), f);
  }
};

template <index_int NLocal>
inline __device__ __attribute__((const)) index<NLocal> make_index() {
  return index<NLocal>{threadIdx.x, blockIdx.x}; // NOLINT
}

// Work-group barrier that orders LDS only: the release/acquire fences are
// scoped to the "local" (LDS) address space, so unlike __syncthreads() it
// does not invalidate the vector L0 cache (buffer_gl0_inv), which the
// work group's waves share for their global reads. The kernel's barriers
// order its LDS staging only; its global reads are of read-only buffers.
__device__ inline void winograd_lds_barrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

#if HIP_WINOGRAD_GFX11
// Exchange one 32-bit word with the peer half-wave lane (lane ^ 16) using
// v_permlanex16_b32 (1-cycle VALU) instead of ds_swizzle (LDS pipe + lgkmcnt
// wait). The old value is an undefined register and fi (fetch inactive) is
// set, so the result never reads it: the destination is not tied to w, which
// stays live as the lane's own word, and needs no copy of w first. The empty
// volatile asm gives each exchange its own undefined register (a shared one
// would be tied again); __builtin_nondeterministic_value does the same but
// spills the 8-wave fold-at-end instances.
__device__ inline uint32_t permlanex16_word_gfx1151(uint32_t w) {
  uint32_t old;
  asm volatile("" : "=v"(old));
  return __builtin_amdgcn_permlanex16(old, w, 0x76543210u, 0xfedcba98u, true,
                                      false);
}

__device__ inline vec<half, 8> permlanex16_swap_gfx1151(vec<half, 8> x) {
  auto words = __builtin_bit_cast(vec<uint32_t, 4>, x);
  repeat_c<4>([&](auto i) {
    words[index_int{i}] = permlanex16_word_gfx1151(words[index_int{i}]);
  });
  return __builtin_bit_cast(vec<half, 8>, words);
}

// Build the gfx11 vec16 operand fragment from two 8-c halves, own-half chunk
// first. The resulting pair-interleaved order is a per-half-wave permutation
// of the contraction axis; applied identically to the A and B operands it
// leaves the WMMA result unchanged. Register-naming only -- no VALU.
__device__ inline vec<half, 16>
interleave_wmma_fragment_gfx1151(vec<half, 8> own, vec<half, 8> peer) {
  return __builtin_shufflevector(own, peer, 0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12,
                                 13, 6, 7, 14, 15);
}

__device__ inline vec<half, 16> pack_wmma_fragment_gfx1151(vec<half, 8> x) {
  return interleave_wmma_fragment_gfx1151(x, permlanex16_swap_gfx1151(x));
}

// Regroup the D fragment's K interleave for the channels-last writeback: on
// input lane l holds the 8 values at k = 2 * i + l / 16 of a 16-K block; on
// output it holds the contiguous k = (l / 16) * 8 + i, so the store is one
// b128 instead of 8 b16. The lane pair (l, l ^ 16) covers the same output
// pixel: each lane sends the peer the half of its values that falls in the
// peer's contiguous range, then interleaves even and odd k with v_perm. The
// exchange is a cross-lane operation: both lanes of a pair must reach it.
template <class T>
__device__ inline vec<T, 8> regroup_wmma_k_rows_gfx1151(vec<T, 8> h, bool low) {
  static_assert(sizeof(T) == 2, "regroup operates on 16-bit output types");
  const auto hw = __builtin_bit_cast(vec<uint32_t, 4>, h);
  const uint32_t p0 = permlanex16_word_gfx1151(low ? hw[2] : hw[0]);
  const uint32_t p1 = permlanex16_word_gfx1151(low ? hw[3] : hw[1]);
  const uint32_t e0 = low ? hw[0] : p0;
  const uint32_t e1 = low ? hw[1] : p1;
  const uint32_t o0 = low ? p0 : hw[2];
  const uint32_t o1 = low ? p1 : hw[3];
  vec<uint32_t, 4> r;
  r[0] = __builtin_amdgcn_perm(o0, e0, 0x05040100u);
  r[1] = __builtin_amdgcn_perm(o0, e0, 0x07060302u);
  r[2] = __builtin_amdgcn_perm(o1, e1, 0x05040100u);
  r[3] = __builtin_amdgcn_perm(o1, e1, 0x07060302u);
  return __builtin_bit_cast(vec<T, 8>, r);
}

// The same regrouping of the fp32 accumulator (one value per word, so the
// exchange alone, no v_perm): the lane sends the peer the 4 values of its own
// rows that fall in the peer's contiguous range. For a store whose epilogue
// reads an input stored like the output (the residual): the epilogue then
// runs on the contiguous rows, on the same values per (k, pixel).
__device__ inline vec<float, 8> regroup_wmma_k_rows_f32_gfx1151(vec<float, 8> v,
                                                                bool low) {
  const auto w = __builtin_bit_cast(vec<uint32_t, 8>, v);
  vec<uint32_t, 8> r;
  repeat_c<4>([&](auto i_val) {
    constexpr index_int i = i_val;
    const uint32_t p = permlanex16_word_gfx1151(low ? w[4 + i] : w[i]);
    r[2 * i] = low ? w[i] : p;
    r[2 * i + 1] = low ? p : w[4 + i];
  });
  return __builtin_bit_cast(vec<float, 8>, r);
}

// A operand already in the native vec16 layout (read pre-arranged from LDS);
// only the B operand needs the cross-lane pack.
__device__ inline vec<float, 8> wmma_gfx1151(vec<half, 16> a, vec<half, 8> b,
                                             vec<float, 8> c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
      a, pack_wmma_fragment_gfx1151(b), c);
}

#endif

// Quad of WMMAs in a single inline-asm block. Forces the compiler to issue
// them back-to-back (each is 8-cycle wait state but to a DIFFERENT
// accumulator, so the next can issue ~1 cycle later). The compiler is then
// free to schedule the alpha-fold v_add_f32 ops *outside* this block, which
// gives them a continuous block of VALU cycles to fill while the matrix pipe
// processes the WMMAs.
// On gfx1151 the A operand type is either vec<half, 8> (packed per call) or
// the native vec<half, 16> fragment (pre-arranged, e.g. read from LDS); other
// targets always instantiate A = vec<half, 8>.
template <class A>
// NOLINTNEXTLINE(readability-function-size): fixed 4-way WMMA unroll, one asm
// block
__device__ inline void
wmma_quad_asm(A a0, vec<half, 8> b0, A a1, vec<half, 8> b1, A a2,
              vec<half, 8> b2, A a3, vec<half, 8> b3, vec<float, 8> &m0,
              vec<float, 8> &m1, vec<float, 8> &m2, vec<float, 8> &m3) {
#if HIP_WINOGRAD_GFX11
  m0 = wmma_gfx1151(a0, b0, m0);
  m1 = wmma_gfx1151(a1, b1, m1);
  m2 = wmma_gfx1151(a2, b2, m2);
  m3 = wmma_gfx1151(a3, b3, m3);
#else
  asm volatile("v_wmma_f32_16x16x16_f16 %0, %4, %5, %0\n\t"
               "v_wmma_f32_16x16x16_f16 %1, %6, %7, %1\n\t"
               "v_wmma_f32_16x16x16_f16 %2, %8, %9, %2\n\t"
               "v_wmma_f32_16x16x16_f16 %3, %10, %11, %3"
               : "+v"(m0), "+v"(m1), "+v"(m2), "+v"(m3)
               : "v"(a0), "v"(b0), "v"(a1), "v"(b1), "v"(a2), "v"(b2), "v"(a3),
                 "v"(b3));
#endif
}

// F(2x2, 3x3) Winograd transforms used inline by the WMMA path.
// B^T (input):  | 1  0 -1  0 |     A^T (output): | 1  1  1  0 |
//               | 0  1  1  0 |                   | 0  1 -1 -1 |
//               | 0 -1  1  0 |
//               | 0  1  0 -1 |
//
// Value range. A transformed input value is a sum of up to four inputs and a
// transformed filter value 2.25 times a weight, both formed in fp16 (the WMMA
// operands), so the plain transforms would round to infinity for finite
// inputs or weights whose direct conv is finite. The kernel therefore works
// on scaled operands: the input transform returns V / 4 and the filter store
// holds the filter scaled by 1 / 4 (HIP_WINOGRAD_FILTER_SCALE), so no
// transformed value or partial sum exceeds the largest input or weight, and
// the output transform multiplies the fp32 accumulators by 16
// (winograd_output_scale). The scalings are by powers of two, so they are exact
// and the result is that of the unscaled transforms, except where a scaled
// value is subnormal (below 2^-14: an input or weight below 2^-12), which is
// then held to an absolute 2^-25.
constexpr float winograd_input_scale = 0.25f;
constexpr float winograd_output_scale =
    1.0f / (winograd_input_scale * HIP_WINOGRAD_FILTER_SCALE);

// The first pass of the input transform on one column, scaled by
// winograd_input_scale: t = q * (B^T d).
//   t0 = q d0 - q d2;  t1 = q d1 + q d2;  t2 = q d2 - q d1;  t3 = q d1 - q d3
// Two forms, with the same values except for a subnormal q d:
// - PRE false: the scale is folded into the pass. q d1 and q d2 are formed
//   once and the two differences with d0 and d3 are one fma each, so the pass
//   costs two multiplies more than the unscaled one, and no partial value is
//   larger than an input. It keeps q d1 and q d2 live next to the inputs.
// - PRE true: the caller has scaled the inputs (one multiply per value, in
//   place), and this is the unscaled pass. For the general instances, whose
//   register allocation has no room for the two extra values.
// Contraction is off so that the compiler keeps the form written here (the
// register allocation of the instances depends on it).
template <bool PRE, class T>
__device__ inline void winograd_input_rows_f23(T d0, T d1, T d2, T d3, T &t0,
                                               T &t1, T &t2, T &t3) {
#pragma clang fp contract(off)
  if constexpr (PRE) {
    t0 = d0 - d2;
    t1 = d1 + d2;
    t2 = d2 - d1;
    t3 = d1 - d3;
  } else {
    const half q = winograd_input_scale;
    const T h1 = d1 * q;
    const T h2 = d2 * q;
    t0 = __builtin_elementwise_fma(d0, T(q), -h2);
    t1 = h1 + h2;
    t2 = h2 - h1;
    t3 = __builtin_elementwise_fma(-d3, T(q), h1);
  }
}

__device__ inline array<half, 16>
winograd_input_transform_f23(const array<half, 16> &d_arr) {
  using h2 = vec<half, 2>;
  // First pass q B^T d: per-row sub/add of 4 columns. All 4 columns are
  // independent so we express each row as TWO packed half2 ops --
  // generates v_pk_add_f16 / v_pk_sub_f16.
  const h2 *dp = as_vec<2>(d_arr.data());
  h2 t0_lo, t1_lo, t2_lo, t3_lo;
  h2 t0_hi, t1_hi, t2_hi, t3_hi;
  winograd_input_rows_f23<false>(dp[0], dp[2], dp[4], dp[6], t0_lo, t1_lo,
                                 t2_lo, t3_lo);
  winograd_input_rows_f23<false>(dp[1], dp[3], dp[5], dp[7], t0_hi, t1_hi,
                                 t2_hi, t3_hi);

  // Second pass d B: V[i,j] in terms of t[i,*].
  //   V[i,0] = t[i,0] - t[i,2]
  //   V[i,1] = t[i,1] + t[i,2]
  //   V[i,2] = t[i,2] - t[i,1]
  //   V[i,3] = t[i,1] - t[i,3]
  array<half, 16> v;
  auto fill = [&](int row, h2 t_lo, h2 t_hi) {
    v[row * 4 + 0] = t_lo.x - t_hi.x;
    v[row * 4 + 1] = t_lo.y + t_hi.x;
    v[row * 4 + 2] = t_hi.x - t_lo.y;
    v[row * 4 + 3] = t_lo.y - t_hi.y;
  };
  fill(0, t0_lo, t0_hi);
  fill(1, t1_lo, t1_hi);
  fill(2, t2_lo, t2_hi);
  fill(3, t3_lo, t3_hi);
  return v;
}

// Element-generic input transform q B^T d B: same math as above over an
// element type T. The packed input path runs it on channel-pair words
// (T = vec<half, 2>), so each half sees the operands of the single-channel
// transform. With PRE, d is already q d (winograd_input_rows_f23).
template <bool PRE, class T>
__device__ inline void winograd_input_transform_f23_vec(const array<T, 16> &d,
                                                        array<T, 16> &v) {
  array<T, 16> t;
  repeat_c<4>([&](auto j) {
    winograd_input_rows_f23<PRE>(d[0 * 4 + j], d[1 * 4 + j], d[2 * 4 + j],
                                 d[3 * 4 + j], t[0 * 4 + j], t[1 * 4 + j],
                                 t[2 * 4 + j], t[3 * 4 + j]);
  });
  repeat_c<4>([&](auto i) {
    v[i * 4 + 0] = t[i * 4 + 0] - t[i * 4 + 2];
    v[i * 4 + 1] = t[i * 4 + 1] + t[i * 4 + 2];
    v[i * 4 + 2] = t[i * 4 + 2] - t[i * 4 + 1];
    v[i * 4 + 3] = t[i * 4 + 1] - t[i * 4 + 3];
  });
}

// An extra epilogue input with a load_pair(voffset, soffset) member (an input
// laid out like the output, such as the residual) reads the pair of a packed
// store at the store's offsets; another input is indexed at both positions.
struct winograd_pair_any {};
struct winograd_pair_member : winograd_pair_any {};

template <class In, class Idx>
__device__ auto winograd_input_pair(winograd_pair_member, const In &in, Idx,
                                    Idx, uint32_t voff, uint32_t soff)
    -> decltype(in.load_pair(voff, soff)) {
  return in.load_pair(voff, soff);
}

template <class In, class Idx>
__device__ auto winograd_input_pair(winograd_pair_any, const In &in, Idx idx0,
                                    Idx idx1, uint32_t, uint32_t) {
  return vec<std::remove_reference_t<decltype(in[idx0])>, 2>{in[idx0],
                                                             in[idx1]};
}

// The same for the channels-last store of a lane's 8 contiguous K rows
// (k0 .. k0 + 7 of one output pixel): an input with a
// load_vec8(voffset, soffset) member (stored [N, H, W, K] like the output,
// such as the residual) reads them as one vector at the store's offsets;
// another input (the bias) is read per K row.
template <class In>
__device__ auto winograd_input_vec8(winograd_pair_member, const In &in,
                                    index_int, uint32_t voff, uint32_t soff)
    -> decltype(in.load_vec8(voff, soff)) {
  return in.load_vec8(voff, soff);
}

template <class In>
__device__ auto winograd_input_vec8(winograd_pair_any, const In &in,
                                    index_int k0, uint32_t, uint32_t) {
  static_assert(In::per_k_row, "an input of the channels-last store is read "
                               "per K row or as a vector of 8 K rows");
  vec<std::remove_reference_t<decltype(in[array<index_int, 4>{}])>, 8> iv;
  repeat_c<8>([&](auto ki) {
    iv[index_int{ki}] = in[array<index_int, 4>{0, k0 + index_int{ki}, 0, 0}];
  });
  return iv;
}

// FULL_TILES writeback: whether row ki of a lane's D fragment (K row k) is
// in K. The K block is whole (k_whole) or, with K a multiple of 8, its first
// 8 rows. On gfx11 a lane holds rows 2 * ki + lane / 16 of the block, so the
// first half is ki < 4 on every lane: a test on the uniform k_whole only, and
// none for ki < 4. On gfx12 a lane holds rows (lane / 16) * 8 + ki.
template <class Ki>
__device__ inline bool winograd_full_tiles_k_in(bool k_whole, Ki ki,
                                                index_int k, index_int out_c) {
#if HIP_WINOGRAD_GFX11
  (void)k;
  (void)out_c;
  if constexpr (Ki::value < 4)
    return true;
  else
    return k_whole;
#else
  (void)ki;
  return k_whole or k < out_c;
#endif
}

// The kernel. Per WMMA call (16x16x16 fp16 -> fp32), gfx12 layout:
//   A operand: lane l holds A[m=l%16, k=(l/16)*8 + i] for i in 0..7  (V8h)
//   B operand: lane l holds B[k=l%16, n=(l/16)*8 + i] for i in 0..7  (V8h)
//   D output : lane l holds D[m=(l/16)*8 + i, n=l%16] for i in 0..7  (V8f)
// (gfx11: A and B are vec16 fragments; a lane holds D rows 2 * i + l / 16.)
//
// Block organization:
//   - work group = NW waves * 32 lanes (wave32), one 16-wide K block (WMMA M)
//   - the waves split the output tiles, 16 per wave (WMMA N)
//   - per wave: 16 K x 16 tiles per Winograd position wp = 8 values per lane
//   - the output transform runs per WMMA (streamed) or, with FE, once after
//     the channel loop on 16 live accumulators
//
// The launch grid is (K blocks, tile groups), the tile groups continued in z
// past the grid's y size (t_block = y + grid_y * z); the work groups that the
// z rounding adds return at once.
//
// FT: the filter store is the raw g (3 x 3 per (k, c)) and the kernel applies
// G g; otherwise it is T = G g (4 x 3). The store is blocked by 16 K x 16 C
// (winograd_weight_kernel.hip), so a work group's step over one channel block
// reads one contiguous run; the loads of the C-innermost layout touched one
// 32-byte piece per (row, column, k), which cost more than the WMMAs at a
// large C. U is staged in LDS per channel block.
//
// FULL_TILES and C16 promise a shape class so that the bounds tests fold away
// (the caller checks the shape): FULL_TILES, a packed NCHW output with an even
// H and W and K a multiple of 8, so every output tile is whole and every K
// block whole or its first half (a work-group-uniform test); C16, C a
// multiple of 16, so every channel block is whole. Both false is the general
// kernel. IN_NHWC (shape class only): the input is stored [N, H, W, C]
// (x's strides say so) with C a multiple of 8. IN_VIEW (shape class only):
// the input [N, C, H, W] is a view of a packed source of half the height and
// width, read in place: 1, the DepthToSpace (blocksize 2, DCR) of a source
// [N, 4 C, H / 2, W / 2]; 2, the nearest 2x upsample of a source
// [N, C, H / 2, W / 2]. x's lens stay [N, C, H, W]; its strides are the
// source's (image, plane, row, 1). IN_VIEW 1 with IN_NHWC: the DepthToSpace
// source is stored [N, H / 2, W / 2, 4 C] (strides image, 1, row, pixel) and
// C is a multiple of 8. ODD (with FULL_TILES, no view): the shape class
// without the even H and W: the tiles of the last row or column of an odd H
// or W are partial. Their loads outside the input return 0 as in the general
// kernel, and their stores outside the output go to the descriptor's
// out-of-range offset, which drops them: no branch per lane.
//
// f is the epilogue, called on the fp32 accumulator (PostInput: a float or a
// vec<float, 2> pair) and the extra inputs at the position; it returns the
// half output. Every output store goes through a buffer descriptor with a
// 32-bit per-lane offset and a uniform soffset: the output must be smaller
// than 4 GiB.
//
// The input descriptor is widened by HIP_WINOGRAD_X_GUARD_BYTES on both sides
// (the first and last tiles' row loads reach 2 bytes before and 4 bytes after
// the input). The caller keeps that memory readable.
//
// CB (channels per WMMA K step), KW (output blocks per group) and SK (waves
// that split the channel sum) are fixed at the compiled configuration; the
// index math keeps their general form, which the measured register
// allocation depends on.
template <index_int NW, bool FE, bool FT, bool FULL_TILES = false,
          bool C16 = false, bool OUT_NHWC = false, bool IN_NHWC = false,
          index_int IN_VIEW = 0, bool ODD = false, class F, class Output,
          class Input, class Weights, class... Inputs>
__device__ void winograd_conv_f23_wmma(F f, Output output, Input x, Weights u,
                                       Inputs... inputs) {
  constexpr index_int CB = 16;
  constexpr index_int KW = 1;
  constexpr index_int SK = 1;
  using PostInput = float;
  static_assert(CB % 16 == 0, "CB must be a multiple of WMMA K (16)");
  static_assert(not ODD or (FULL_TILES and IN_VIEW == 0),
                "ODD is a shape-class flag, without a view read");
  static_assert(KW >= 1, "KW must be >= 1");
  constexpr int32_t x_guard = HIP_WINOGRAD_X_GUARD_BYTES;
  static_assert(x_guard == 0 or (x_guard >= 4 and x_guard % 2 == 0),
                "HIP_WINOGRAD_X_GUARD_BYTES must be 0, or even and at least 4");
  static_assert(SK >= 1 and SK <= NW and (NW % SK) == 0,
                "SK must divide NW evenly");
  // FE = fold-at-end: all 16 M_wp accumulators stay live across the cb loop
  // (128 VGPRs).
  static_assert(not FE or KW == 1, "fold-at-end requires KW == 1");
  static_assert(SK == 1 or KW == 1, "SK>1 currently requires KW==1");
  constexpr index_int bk = 16;
  constexpr index_int bt_per_wave = 16;
  constexpr index_int nt_groups = NW / SK;
  constexpr index_int bt = bt_per_wave * nt_groups;
  constexpr index_int bk_wg = bk * KW;

  auto idx = make_index<NW * 32>();

  auto out_shape = output.get_shape();
  auto x_shape = x.get_shape();

  const auto n = out_shape.lens[0];
  const auto out_c = out_shape.lens[1];
  const auto out_h = out_shape.lens[2];
  const auto out_w = out_shape.lens[3];
  const auto in_c = x_shape.lens[1];
  const auto in_h = x_shape.lens[2];
  const auto in_w = x_shape.lens[3];

  const auto tiles_w = (out_w + 1) / 2;
  const auto tiles_h = (out_h + 1) / 2;
  const auto tiles_per_img = tiles_h * tiles_w;
  const auto nt_total = n * tiles_per_img;

  // Each workgroup covers KW consecutive K_blocks for one t_block. The V
  // transform is shared across all KW k_blocks, so we only pay the
  // V-transform cost once per (t_block, c_block) instead of KW times.
  const index_int k_wg_block = idx.group;
  const index_int wg_z = __builtin_amdgcn_workgroup_id_z();
  const index_int t_block =
      __builtin_amdgcn_workgroup_id_y() +
      (wg_z == 0 ? index_int{0} : wg_z * index_int(gridDim.y));
  const auto k_base = k_wg_block * bk_wg;
  const auto t_base = t_block * bt;
  // The z continuation rounds the grid up: surplus work groups have no tiles.
  if (t_base >= nt_total)
    return;

  const auto lane = idx.local % 32;
  const auto wave_id = idx.local / 32;

  // With SK = 1, wave_sk_part is always 0 and wave_nt_idx == wave_id.
  const index_int wave_nt_idx = wave_id / SK;
  const index_int wave_sk_part = wave_id % SK;

  // ---- V layout (REGISTER-RESIDENT) ----
  // V values are kept in per-lane registers instead of LDS. The lane
  // assignment is chosen so that each lane already holds the exact 8 fp16
  // values that the WMMA B operand expects.
  //   nt_lane = (wave_nt_idx*bt_per_wave) + lane%16  (1 nt per lane)
  //   c_lane in c_off + 0..7  with c_off = (lane/16)*8   (8 c per lane)
  static_assert(CB == 16 or CB == 32, "DPP V path supports CB=16 or CB=32");
  constexpr index_int v_chunks = CB / 16;
  constexpr index_int wp_count = 16;
  // U weight staging: every wave of the work group reads the same U (same
  // K block) at every cb iteration, so the waves load it cooperatively into
  // LDS (one shared load served by NW waves' worth of LDS reads).
  constexpr bool u_via_lds = (SK == 1);
  constexpr index_int u_slots = u_via_lds ? KW : 1;
  constexpr index_int u_slot_len = 16 * bk * CB;
  constexpr index_int u_smem_len = u_via_lds ? u_slots * u_slot_len : 1;
  __shared__ uninitialized_buffer<half, u_smem_len> u_smem;

  auto u_cache_idx = [&](index_int slot, index_int wp, index_int k,
                         index_int c) {
    return slot * u_slot_len + wp * bk * CB + k * CB + c;
  };

  // alpha[wp,r,c] = A^T[r, wp/4] * A[wp%4, c]
  constexpr array<array<float, 4>, 2> at = {
      array<float, 4>{1.f, 1.f, 1.f, 0.f},
      array<float, 4>{0.f, 1.f, -1.f, -1.f}};

  // Y[k_idx][r*2+c] running accumulator, one vec<float,8> per output
  // position (8 K rows per lane). KW * 4 outputs. Using vec (the native
  // WMMA accumulator type) instead of array lets the output transform fold
  // run as packed vec adds rather than per-lane scalar extraction.
  array<array<vec<float, 8>, 4>, KW> y{};

  // FE: the 16 M_wp accumulators (m_acc[wp_i*4 + wp_col]) stay live across
  // the whole cb loop and the A^T M A fold runs once after it -- the fold is
  // linear, so folding the summed M equals summing per-iteration folds.
  // Sized to 1 element when FE is off so the allocation stays trivial.
  array<vec<float, 8>, FE ? 16 : 1> m_acc{};

  // Row-sum alpha fold: take 4 wp (one full wp_i row of M) and apply the
  // A^T M A output transform via S0/S1 row sums into y[k_idx].
  auto fold_row = [&](auto k_idx_val, auto wp_i_val, const vec<float, 8> &m0,
                      const vec<float, 8> &m1, const vec<float, 8> &m2,
                      const vec<float, 8> &m3) {
    // M*A column transform for this row i (= wp_i): produce the two
    // output-column partials as packed vec<float,8> over the 8 K rows.
    const vec<float, 8> s0 = m0 + m1 + m2;
    const vec<float, 8> s1 = m1 - m2 - m3;
    // A^T left multiply, accumulated incrementally into y. The
    // coefficients at[r][wp_i] are exactly 0 / +1 / -1, times
    // winograd_output_scale (the M here are those of the scaled operands, so
    // y is the conv result), so the whole 8-row update is one fma per value.
    // y[r*2+0] takes output column c=0 (s0), y[r*2+1] takes column c=1 (s1).
    repeat_c<2>([&](auto r) {
      constexpr float coef_r = at[r][wp_i_val] * winograd_output_scale;
      if constexpr (coef_r != 0.f) {
        y[k_idx_val][r * 2 + 0] = y[k_idx_val][r * 2 + 0] + coef_r * s0;
        y[k_idx_val][r * 2 + 1] = y[k_idx_val][r * 2 + 1] + coef_r * s1;
      }
    });
  };

  // Buffer descriptors for X (input) and U (weights). raw_buffer_load
  // returns 0 for OOB byte offsets so we don't need explicit bounds checks.
  const auto x_sh = x_shape.strides;
  const auto *x_data = x.data() - x_guard / static_cast<int32_t>(sizeof(half));
  // A view's source has N images of x_sh[0] elements.
  const uint32_t x_byte_count =
      static_cast<uint32_t>(IN_VIEW != 0 ? n * x_sh[0]
                                         : x_shape.element_space()) *
          sizeof(half) +
      2 * x_guard;
  auto x_rsrc = make_oob_buffer_rsrc(x_data, x_byte_count);

  // U layout: [Kp/16, Cp/16, rows * 3, 16 k, 16 c], rows the 4 or 3 of u's
  // first dimension.
  const auto *u_data = u.data();
  const index_int u_rows3 = u.get_shape().lens[0] * 3;
  const index_int u_cbn = (in_c + 15) / 16;
  const uint32_t u_byte_count = static_cast<uint32_t>(
      u_rows3 * ((out_c + 15) / 16) * u_cbn * 256 * sizeof(half));
  auto u_rsrc = make_oob_buffer_rsrc(u_data, u_byte_count);

  const auto cblocks = (in_c + CB - 1) / CB;

  // V-in-registers storage: v_pair[c_chunk][pair][wp], the lane's 8 c
  // values of a c-chunk as 4 channel pairs (c_in_chunk 2 * pair, + 1), one
  // 32-bit word each: exactly the words of the WMMA B operand.
  // For CB=16: v_chunks=1. For CB=32: v_chunks=2 (two c-chunks).
  array<array<array<vec<half, 2>, wp_count>, 4>, v_chunks> v_pair;

  // Cached per-wave / per-lane geometry. With SK>1 each NT-group occupies
  // SK consecutive waves that all map to the SAME nt range, so we use
  // wave_nt_idx (not raw wave_id) to compute the NT base.
  const index_int wave_nt_base_in_block = wave_nt_idx * bt_per_wave;
  const index_int m_in_wave = lane % 16;
  const index_int c_off = (lane / 16) * 8;
  const index_int nt_slot = wave_nt_base_in_block + m_in_wave;
  const index_int nt_global = t_base + nt_slot;

  // Lane's tile (n, th, tw). Same for all c (only c changes per tile_idx).
  // Decompose the linear nt index over the {n, tiles_h, tiles_w} extents.
  const bool nt_active = (nt_global < nt_total);
  const auto tile_idx =
      nt_active ? array<index_int, 3>{n, tiles_h, tiles_w}.multi(nt_global)
                : array<index_int, 3>{};
  const index_int n_idx = tile_idx[0];
  const index_int th_idx = tile_idx[1];
  const index_int tw_idx = tile_idx[2];
  const int h0 = static_cast<int>(2 * th_idx) - 1;
  const int w0 = static_cast<int>(2 * tw_idx) - 1;
  const int32_t n_off = static_cast<int32_t>(n_idx * x_sh[0]) * sizeof(half);
  const int32_t sh_b = static_cast<int32_t>(x_sh[2] * sizeof(half));
  const int32_t sw_b = static_cast<int32_t>(x_sh[3] * sizeof(half));
  // Per-lane H/W bounds for the V load. The X buffer descriptor only
  // checks [0, byte_count), so without these the boundary tiles silently
  // wrap into adjacent rows/channels. Precomputed once per lane (h0/w0 are
  // tile-fixed); also pre-evaluate the 4 per-i and 4 per-j masks so the cb
  // loop's per-(i, j) check is a single AND instead of two compares.
  const int v_i0 = -h0;
  const int v_i1 = static_cast<int>(in_h) - h0;
  const int v_j0 = -w0;
  const int v_j1 = static_cast<int>(in_w) - w0;
  const int32_t hw_off = h0 * sh_b + w0 * sw_b + x_guard;
  const bool v_hok0 = (0 >= v_i0 and 0 < v_i1);
  const bool v_hok1 = (1 >= v_i0 and 1 < v_i1);
  const bool v_hok2 = (2 >= v_i0 and 2 < v_i1);
  const bool v_hok3 = (3 >= v_i0 and 3 < v_i1);
  const bool v_wok0 = (0 >= v_j0 and 0 < v_j1);
  const bool v_wok1 = (1 >= v_j0 and 1 < v_j1);
  const bool v_wok2 = (2 >= v_j0 and 2 < v_j1);
  const bool v_wok3 = (3 >= v_j0 and 3 < v_j1);

  // OUT_NHWC: the byte offset of the lane's tile in the output, the one
  // per-lane value the store after the channel loop needs. Formed here, it
  // is the only tile value that stays live across the loop for the store
  // (formed at the store, n_idx, th_idx and tw_idx would all stay live).
  uint32_t out_tile_off = 0;
  if constexpr (OUT_NHWC)
    out_tile_off =
        (n_idx * out_shape.strides[0] + 2 * th_idx * out_shape.strides[2] +
         2 * tw_idx * out_shape.strides[3]) *
        sizeof(typename Output::type);

  // c-block range for this wave (= [0, cblocks) when SK=1; partitioned
  // round-robin across the SK waves of an NT-group when SK>1).
  const index_int cb_per_part = (cblocks + SK - 1) / SK;
  const index_int cb_start =
      (SK == 1) ? index_int{0} : wave_sk_part * cb_per_part;
  const index_int cb_end_raw = (SK == 1) ? cblocks : (cb_start + cb_per_part);
  const index_int cb_end = (cb_end_raw < cblocks) ? cb_end_raw : cblocks;

  // Loop-invariant across the cb loop below: the OOB sentinel offset, the
  // fp16 zero, and the per-lane H/W in-bounds masks (h0/w0 are tile-fixed).
  const int32_t oob_byte = static_cast<int32_t>(x_byte_count);
  const array<bool, 4> hi = {v_hok0, v_hok1, v_hok2, v_hok3};
  const array<bool, 4> wj = {v_wok0, v_wok1, v_wok2, v_wok3};

  // The W bounds of the NCHW b64 row loads below as two AND masks over a
  // row's 4 halves (0 for a column outside W), instead of a select per half:
  // the same values (+0 for a masked column), with no 16-bit unpacking.
  // The same rows as channel pairs: v_perm_b32 builds the word (column j
  // of channel c, column j of channel c + 1) from the two channels' row
  // words, with byte selector 0x0c (byte 0x00) for a column outside W.
  // Column 1 (w = 2 * tw_idx < out_w = in_w) is always inside W, and with
  // FULL_TILES (an even W) so is column 2 (w = 2 * tw_idx + 1): constant
  // selectors, as many VGPRs as the two masks they replace.
  const array<uint32_t, 4> w_pair_sel = {
      v_wok0 ? 0x05040100u : 0x0c0c0c0cu, 0x07060302u,
      ((FULL_TILES and not ODD) or v_wok2) ? 0x05040100u : 0x0c0c0c0cu,
      v_wok3 ? 0x07060302u : 0x0c0c0c0cu};

  // The lane's part of the offsets of the channels-first row loads (the
  // packed path in the loop): its image, tile and tile row i, and the first
  // channel of its half-wave in a block; the OOB offset for a row outside H
  // or an inactive lane. It is never negative for a row that is loaded (the
  // guard covers column -1; row -1 is outside H), as the descriptor's range
  // check needs. A load of a channel past C adds that channel's plane, which
  // can lie past the end of the buffer, to the OOB offset; the range check
  // covers the sum of both offsets, without wrap-around, so it returns 0.
  array<int32_t, 4> x_row_off{};
  if constexpr (IN_VIEW == 0 and not IN_NHWC)
    repeat_c<4>([&](auto i) {
      x_row_off[i] =
          (nt_active and hi[i])
              ? n_off + hw_off +
                    static_cast<int32_t>(c_off * x_sh[1]) * sizeof(half) +
                    static_cast<int>(i) * sh_b
              : oob_byte;
    });

  for (index_int cb = cb_start; cb < cb_end; ++cb) {
    const index_int c_base = cb * CB;

    // ---- Per-lane V compute into registers ----
    // Each lane processes its own 8 c values (per v_chunk). The natural
    // lane mapping (lane%16 -> nt, lane/16*8 -> c_chunk_start) places the
    // V values right where the WMMA B operand expects them — no LDS round
    // trip and no cross-lane permute.
    //
    // Two-phase to expose load/transform overlap: issue every (vc, ci)
    // tile's d-load first (all into d_buf, constexpr-indexed so it stays
    // register-resident), then run the input transform on each. This
    // lets the global d-loads stay in flight while the transforms of
    // earlier tiles compute, hiding the load latency. The X buffer
    // descriptor only enforces a single [0, byte_count) extent — h-OOB
    // silently wraps into the next channel, w-OOB into the next row. For
    // sw_b == 2 we keep the fast b64 load and post-mask the w-OOB
    // columns; the per-element fallback handles other strides. Inactive
    // lanes have `off == x_byte_count`, so every load returns 0.
    {
      // The form of the scaled input transform (the value range note): the
      // odd class takes the general kernel's (its channels-first load has a
      // third W selector live in the loop, like the general kernel, and no
      // room for the other form), in every layout, so that each odd-class
      // instance is bit-identical to the general instance it replaces.
      constexpr bool pre_scale = not FULL_TILES or ODD;
      auto channel_off = [&](index_int vc, index_int ci) {
        const index_int c_in_block = vc * 16 + c_off + ci;
        const index_int c = c_base + c_in_block;
        const bool active = nt_active and (C16 or c < in_c);
        const int32_t base_off =
            n_off + static_cast<int32_t>(c * x_sh[1]) * sizeof(half);
        return active ? (base_off + hw_off) : oob_byte;
      };
      if constexpr (IN_VIEW != 0 and not IN_NHWC) {
        // The input is a 2x view of a packed source S (x_sh are S's
        // strides). The tile's rows 2 th - 1 .. 2 th + 2 are S's rows
        // th - 1, th, th, th + 1 and its columns S's columns tw - 1, tw, tw,
        // tw + 1, so the loads start at S's (th - 1, tw - 1). The words are
        // built per channel pair as in the packed path below, from the same
        // values, so V is bit-identical to that of the materialised view.
        // Rows 0 and 3 and columns 0 and 3 can be outside the input (hi,
        // wj): such a row loads at the OOB offset (0), such a column takes
        // the zero byte selector.
        static_assert(FULL_TILES, "IN_VIEW is a shape-class flag");
        static_assert(IN_VIEW == 1 or IN_VIEW == 2, "unknown IN_VIEW");
        (void)channel_off;
        (void)hw_off;
        (void)sw_b;
        const int32_t src_off = n_off + x_guard +
                                (static_cast<int>(th_idx) - 1) * sh_b +
                                (static_cast<int>(tw_idx) - 1) * 2;
        constexpr array<index_int, 4> src_row = {0, 1, 1, 2};
        constexpr uint32_t sel_lo = 0x05040100u, sel_hi = 0x07060302u,
                           sel_zero = 0x0c0c0c0cu;
        if constexpr (IN_VIEW == 2) {
          // Nearest 2x: X[c, y, x] = S[c, y / 2, x / 2]. Three b64 row loads
          // per channel (S's columns tw - 1 .. tw + 2; the last is unused).
          array<array<array<vec<uint32_t, 2>, 3>, 8>, v_chunks> raw;
          repeat_c<v_chunks>([&](auto vc_val) {
            constexpr index_int vc = vc_val;
            repeat_c<8>([&](auto ci_val) {
              const index_int c = c_base + vc * 16 + c_off + ci_val;
              const bool active = nt_active and (C16 or c < in_c);
              const int32_t off =
                  src_off + static_cast<int32_t>(c * x_sh[1]) * sizeof(half);
              repeat_c<3>([&](auto r) {
                constexpr index_int row = r;
                const bool ok =
                    active and (row == 0 ? hi[0] : (row == 2 ? hi[3] : true));
                const int32_t row_off =
                    ok ? off + static_cast<int>(r) * sh_b : oob_byte;
                raw[vc][ci_val][r] =
                    __builtin_amdgcn_raw_buffer_load_b64(x_rsrc, row_off, 0, 0);
              });
            });
          });
          // Column j is half {0, 1, 1, 2} of the row.
          const array<uint32_t, 4> sel = {wj[0] ? sel_lo : sel_zero, sel_hi,
                                          sel_hi, wj[3] ? sel_lo : sel_zero};
          repeat_c<v_chunks>([&](auto vc_val) {
            constexpr index_int vc = vc_val;
            repeat_c<4>([&](auto pr_val) {
              constexpr index_int pr = pr_val;
              array<vec<half, 2>, 16> d;
              repeat_c<4>([&](auto i) {
                repeat_c<4>([&](auto j) {
                  constexpr index_int word = index_int{j} == 3 ? 1 : 0;
                  d[i * 4 + j] = __builtin_bit_cast(
                      vec<half, 2>,
                      __builtin_amdgcn_perm(
                          raw[vc][2 * pr + 1][src_row[i]][word],
                          raw[vc][2 * pr][src_row[i]][word], sel[j]));
                });
              });
              array<vec<half, 2>, 16> v;
              winograd_input_transform_f23_vec<false>(d, v);
              repeat_c<16>([&](auto wp) { v_pair[vc][pr][wp] = v[wp]; });
            });
          });
        } else {
          // DepthToSpace, blocksize 2, DCR:
          // X[c, y, x] = S[((y & 1) * 2 + (x & 1)) * C + c, y / 2, x / 2].
          // Tile row i has y phase (i + 1) & 1; its columns 0 and 2 (x
          // phase 1) are S's columns tw - 1 and tw of plane 1 of that row
          // phase, its columns 1 and 3 (x phase 0) S's columns tw and
          // tw + 1 of plane 0: one b32 per plane, row and channel, 32 loads
          // per chunk as in the packed path.
          //
          // The offset of a load is the lane's part (its tile, its first
          // channel of the chunk and the tile row: 4 values) plus a part
          // that is the same on every lane (the phase's plane block, the
          // channel within the chunk, the column), passed as the load's
          // scalar offset: the 64 loads need no per-lane offset of their
          // own. A lane offset that is loaded is never negative (the guard
          // covers column tw - 1 = -1; row th - 1 = -1 is outside H), as
          // the range check of the descriptor needs.
          array<array<array<array<uint32_t, 2>, 4>, 8>, v_chunks> raw;
          repeat_c<v_chunks>([&](auto vc_val) {
            constexpr index_int vc = vc_val;
            const index_int c0 = c_base + vc * 16 + c_off;
            const int32_t lane_off =
                src_off + static_cast<int32_t>(c0 * x_sh[1]) * sizeof(half);
            // The channels of the chunk below C: ci < c_left.
            const int32_t c_left =
                static_cast<int32_t>(in_c) - static_cast<int32_t>(c0);
            array<int32_t, 4> row_off;
            repeat_c<4>([&](auto i) {
              row_off[i] = (nt_active and hi[i])
                               ? lane_off + static_cast<int>(src_row[i]) * sh_b
                               : oob_byte;
            });
            repeat_c<8>([&](auto ci_val) {
              constexpr int32_t ci = ci_val;
              const bool active = C16 or ci < c_left;
              repeat_c<4>([&](auto i) {
                constexpr index_int y_phase = (index_int{i} + 1) & 1;
                repeat_c<2>([&](auto x_phase) {
                  const index_int plane =
                      (y_phase * 2 + index_int{x_phase}) * in_c + ci;
                  const int32_t plane_off =
                      static_cast<int32_t>(plane * x_sh[1]) * sizeof(half) +
                      (index_int{x_phase} == 0 ? 2 : 0);
                  raw[vc][ci_val][i][x_phase] =
                      __builtin_amdgcn_raw_buffer_load_b32(
                          x_rsrc, active ? row_off[i] : oob_byte, plane_off, 0);
                });
              });
            });
          });
          // Column j: x phase 1, 0, 1, 0 and half 0, 0, 1, 1 of its load.
          const array<uint32_t, 4> sel = {wj[0] ? sel_lo : sel_zero, sel_lo,
                                          sel_hi, wj[3] ? sel_hi : sel_zero};
          repeat_c<v_chunks>([&](auto vc_val) {
            constexpr index_int vc = vc_val;
            repeat_c<4>([&](auto pr_val) {
              constexpr index_int pr = pr_val;
              array<vec<half, 2>, 16> d;
              repeat_c<4>([&](auto i) {
                repeat_c<4>([&](auto j) {
                  constexpr index_int x_phase = (index_int{j} + 1) & 1;
                  d[i * 4 + j] = __builtin_bit_cast(
                      vec<half, 2>, __builtin_amdgcn_perm(
                                        raw[vc][2 * pr + 1][i][x_phase],
                                        raw[vc][2 * pr][i][x_phase], sel[j]));
                });
              });
              array<vec<half, 2>, 16> v;
              winograd_input_transform_f23_vec<false>(d, v);
              repeat_c<16>([&](auto wp) { v_pair[vc][pr][wp] = v[wp]; });
            });
          });
        }
      } else if constexpr (IN_NHWC) {
        // The input is stored [N, H, W, C]: the lane's 8 channels of a tile
        // position are one b128, so 16 loads per chunk instead of the 32
        // b64 row loads of the packed NCHW path. Word pr of a load is the
        // channel pair (2 * pr, 2 * pr + 1): the same (c, c + 1) words the
        // NCHW path builds with v_perm_b32, so the transform sees the same
        // operands and V is bit-identical. A position outside H or W, an
        // inactive lane and (without C16) a chunk past C load at the OOB
        // offset (0); C is a multiple of 8, so a chunk is whole or empty.
        //
        // With IN_VIEW 1 the input is the DepthToSpace (blocksize 2, DCR) of
        // a channels-last source S [N, H / 2, W / 2, 4 C]:
        // X[y, x, c] = S[y / 2, x / 2, ((y & 1) * 2 + (x & 1)) * C + c], so
        // the 8 channels of a tile position are still one b128, at S's pixel
        // (th - 1 + {0, 1, 1, 2}[i], tw - 1 + {0, 1, 1, 2}[j]) and channel
        // block (i + 1) & 1, (j + 1) & 1: the same values as on the stored
        // view, with a quarter of the loads of the packed source.
        static_assert(FULL_TILES, "IN_NHWC is a shape-class flag");
        static_assert(IN_VIEW == 0 or IN_VIEW == 1,
                      "only the DepthToSpace view has a channels-last source");
        (void)channel_off;
        constexpr array<index_int, 4> view_step = {0, 1, 1, 2};
        array<array<vec<half, 8>, 16>, v_chunks> raw;
        repeat_c<v_chunks>([&](auto vc_val) {
          constexpr index_int vc = vc_val;
          const index_int c = c_base + vc * 16 + c_off;
          const bool active = nt_active and (C16 or c < in_c);
          // IN_VIEW: S's pixel (th - 1, tw - 1), else the tile's first.
          const int32_t off =
              (IN_VIEW == 1
                   ? n_off + x_guard + (static_cast<int>(th_idx) - 1) * sh_b +
                         (static_cast<int>(tw_idx) - 1) * sw_b
                   : n_off + hw_off) +
              static_cast<int32_t>(c * x_sh[1]) * sizeof(half);
          repeat_c<4>([&](auto i) {
            repeat_c<4>([&](auto j) {
              constexpr index_int phase =
                  ((index_int{i} + 1) & 1) * 2 + ((index_int{j} + 1) & 1);
              const int32_t pos_off =
                  IN_VIEW == 1
                      ? static_cast<int>(view_step[i]) * sh_b +
                            static_cast<int>(view_step[j]) * sw_b +
                            static_cast<int32_t>(phase * in_c) *
                                static_cast<int32_t>(sizeof(half))
                      : static_cast<int>(i) * sh_b + static_cast<int>(j) * sw_b;
              const int32_t e_off =
                  (active and hi[i] and wj[j]) ? off + pos_off : oob_byte;
              auto word =
                  __builtin_amdgcn_raw_buffer_load_b128(x_rsrc, e_off, 0, 0);
              raw[vc][i * 4 + j] = bit_cast<vec<half, 8>>(word);
            });
          });
        });
        repeat_c<v_chunks>([&](auto vc_val) {
          constexpr index_int vc = vc_val;
          repeat_c<4>([&](auto pr_val) {
            constexpr index_int pr = pr_val;
            array<vec<half, 2>, 16> d;
            repeat_c<16>([&](auto e) {
              const vec<half, 8> h = raw[vc][e];
              d[e] = __builtin_shufflevector(h, h, 2 * pr, 2 * pr + 1);
              if constexpr (pre_scale)
                d[e] = d[e] * half(winograd_input_scale);
            });
            array<vec<half, 2>, 16> v;
            winograd_input_transform_f23_vec<pre_scale>(d, v);
            repeat_c<16>([&](auto wp) { v_pair[vc][pr][wp] = v[wp]; });
          });
        });
      } else if (sw_b == 2) {
        // One b64 per row (4 columns) and channel, H-OOB rows and
        // inactive channels at the OOB offset (0). Then per channel
        // pair and row, 4 v_perm_b32 build the (c, c + 1) words of
        // the 4 columns, masked in W by the selectors, and the
        // transform runs on those words: each half sees the same
        // operands as the single-channel transform (bit-identical),
        // and its outputs are the B operand words.
        //
        // The offset of a load is the lane's part (its tile, the tile row
        // and its half-wave's first channel of the block: x_row_off, the
        // same in every block) plus the channel's plane, which is the same
        // on every lane and goes in the load's scalar offset: the 32 loads
        // need no per-lane offset of their own. A row outside H or an
        // inactive lane has the OOB offset as its lane part; without C16 a
        // channel past C takes it per load.
        (void)channel_off;
        array<array<array<vec<uint32_t, 2>, 4>, 8>, v_chunks> raw;
        repeat_c<v_chunks>([&](auto vc_val) {
          constexpr index_int vc = vc_val;
          const index_int c0 = c_base + vc * 16;
          // The channels of the lane's chunk below C: ci < c_left.
          const int32_t c_left =
              static_cast<int32_t>(in_c) - static_cast<int32_t>(c0 + c_off);
          repeat_c<8>([&](auto ci_val) {
            constexpr int32_t ci = ci_val;
            const bool active = C16 or ci < c_left;
            const int32_t plane_off =
                static_cast<int32_t>((c0 + index_int{ci_val}) * x_sh[1]) *
                sizeof(half);
            repeat_c<4>([&](auto i) {
              raw[vc][ci_val][i] = __builtin_amdgcn_raw_buffer_load_b64(
                  x_rsrc, active ? x_row_off[i] : oob_byte, plane_off, 0);
            });
            // Keep the loads in channel order: a channel's 4 rows are
            // adjacent in memory, the planes are far apart. Without the
            // empty statement the compiler groups the loads by lane offset,
            // that is by row across the channels, which is slower on large
            // planes (timed on gfx1151).
            asm volatile("");
          });
        });
        repeat_c<v_chunks>([&](auto vc_val) {
          constexpr index_int vc = vc_val;
          repeat_c<4>([&](auto pr_val) {
            constexpr index_int pr = pr_val;
            array<vec<half, 2>, 16> d;
            repeat_c<4>([&](auto i) {
              repeat_c<4>([&](auto j) {
                constexpr index_int word = index_int{j} / 2;
                d[i * 4 + j] = __builtin_bit_cast(
                    vec<half, 2>, __builtin_amdgcn_perm(
                                      raw[vc][2 * pr + 1][i][word],
                                      raw[vc][2 * pr][i][word], w_pair_sel[j]));
                // The general instances scale the words here, in place (the
                // value range note at the input transform).
                if constexpr (pre_scale)
                  d[i * 4 + j] = d[i * 4 + j] * half(winograd_input_scale);
              });
            });
            array<vec<half, 2>, 16> v;
            winograd_input_transform_f23_vec<pre_scale>(d, v);
            repeat_c<16>([&](auto wp) { v_pair[vc][pr][wp] = v[wp]; });
          });
        });
      } else {
        auto load_d = [&](index_int vc, index_int ci) {
          const int32_t off = channel_off(vc, ci);
          array<half, 16> d;
          repeat_c<4>([&](auto i) {
            repeat_c<4>([&](auto j) {
              const int32_t e_off = (hi[i] and wj[j])
                                        ? off + static_cast<int>(i) * sh_b +
                                              static_cast<int>(j) * sw_b
                                        : oob_byte;
              d[i * 4 + j] = buffer_load<half>(x_rsrc, e_off);
            });
          });
          return d;
        };
        array<array<array<half, 16>, 8>, v_chunks> d_buf;
        repeat_c<v_chunks>([&](auto vc_val) {
          constexpr index_int vc = vc_val;
          repeat_c<8>(
              [&](auto ci_val) { d_buf[vc][ci_val] = load_d(vc, ci_val); });
        });
        repeat_c<v_chunks>([&](auto vc_val) {
          constexpr index_int vc = vc_val;
          repeat_c<4>([&](auto pr_val) {
            constexpr index_int pr = pr_val;
            auto v0 = winograd_input_transform_f23(d_buf[vc][2 * pr]);
            auto v1 = winograd_input_transform_f23(d_buf[vc][2 * pr + 1]);
            repeat_c<16>([&](auto wp) {
              v_pair[vc][pr][wp] = vec<half, 2>{v0[wp], v1[wp]};
            });
          });
        });
      }
    }

    // ---- weight loader (dual mode) ----
    // FT (full transform): the weight is the raw filter g (9 halves per
    // (k, c)); load_trows loads it and applies the row transform T = G*g on
    // the fly. !FT: the weight is the half-transformed T (12 halves) and
    // load_trows just loads the 4 T rows. In
    // both cases apply_gt then finishes the column transform U = T*G^T at
    // the WMMA dispatch.
    //   T[0,j]=g0; T[1,j]=.5(g0+g1+g2); T[2,j]=.5(g0-g1+g2); T[3,j]=g2  (FT)
    //   U[i,0]=T0; U[i,1]=.5(T0+T2)+.5 T1; U[i,2]=.5(T0+T2)-.5 T1; U[i,3]=T2
    // Both stores are scaled by HIP_WINOGRAD_FILTER_SCALE, and the T store
    // holds its middle column halved (.5 T1), so that no partial sum here is
    // larger than a weight (the value range note at the input transform).
    // t_off computes the byte offset of (row i_g, column j_g, k, c_abs) in
    // the blocked store, load_t does one b128 (8 fp16) load.
    static_assert(CB % 8 == 0, "CB must be a multiple of 8 for b128 U loads");
    auto t_off = [&](index_int i_g, index_int j_g, index_int k,
                     index_int c_abs) {
      return static_cast<int32_t>(
          ((((k / 16) * u_cbn + c_abs / 16) * u_rows3 + i_g * 3 + j_g) * 256 +
           (k % 16) * 16 + c_abs % 16) *
          sizeof(half));
    };
    auto load_t = [&](int32_t off) {
      auto raw = __builtin_amdgcn_raw_buffer_load_b128(u_rsrc, off, 0, 0);
      return bit_cast<vec<half, 8>>(raw);
    };
    struct u_row {
      vec<half, 8> u0, u1, u2, u3;
    };
#if HIP_WINOGRAD_GFX11
    // gfx11 A operand rows in the native vec16 fragment layout.
    struct u_row16 {
      vec<half, 16> u0, u1, u2, u3;
    };
#endif
    // One row of the row-transformed filter T = G*g: 3 columns.
    struct t_triple {
      vec<half, 8> t0, t1, t2;
    };
    auto apply_gt = [&](vec<half, 8> t0, vec<half, 8> t1h,
                        vec<half, 8> t2) -> u_row {
      const half half_c = 0.5f;
      // t1h = 0.5 * t1. u0 = t0; u3 = t2; u1 = 0.5*(t0+t2) + t1h;
      // u2 = 0.5*(t0+t2) - t1h
      vec<half, 8> s = (t0 + t2) * half_c;
      return u_row{t0, s + t1h, s - t1h, t2};
    };
    // Return the 4 rows of T (each = 3 columns of 8 c values) for (k,
    // c_abs). FT loads the raw 3x3 g (9 b128 loads) and applies the row
    // transform G*; !FT loads the 4 stored T rows directly (12 loads). An
    // OOB k (>= K) reads zeros via the buffer descriptor.
    auto load_trows = [&](index_int k, index_int c_abs) {
      auto ld = [&](index_int i, index_int j) {
        const int32_t off = (k < out_c) ? t_off(i, j, k, c_abs)
                                        : static_cast<int32_t>(u_byte_count);
        return load_t(off);
      };
      array<t_triple, 4> r;
      {
        const vec<half, 8> g00 = ld(0, 0);
        const vec<half, 8> g01 = ld(0, 1);
        const vec<half, 8> g02 = ld(0, 2);
        const vec<half, 8> g10 = ld(1, 0);
        const vec<half, 8> g11 = ld(1, 1);
        const vec<half, 8> g12 = ld(1, 2);
        const vec<half, 8> g20 = ld(2, 0);
        const vec<half, 8> g21 = ld(2, 1);
        const vec<half, 8> g22 = ld(2, 2);
        const half hc = 0.5f;
        // The middle column halved (t1h of apply_gt).
        const vec<half, 8> h01 = g01 * hc;
        const vec<half, 8> h11 = g11 * hc;
        const vec<half, 8> h21 = g21 * hc;
        r[0] = t_triple{g00, h01, g02};
        r[1] = t_triple{(g00 + g10 + g20) * hc, (h01 + h11 + h21) * hc,
                        (g02 + g12 + g22) * hc};
        r[2] = t_triple{(g00 - g10 + g20) * hc, (h01 - h11 + h21) * hc,
                        (g02 - g12 + g22) * hc};
        r[3] = t_triple{g20, h21, g22};
      }
      return r;
    };
    // Cooperative U -> LDS load (every wave reads the same U).
    {
      if constexpr (FT) {
        // g storage: one task per (k_idx, k_in_block, c_chunk) -- load
        // the raw 3x3 g once and write the full 4x4 U into LDS.
        constexpr index_int u_tasks = KW * bk * (CB / 8);
        idx.local_stride(_c<u_tasks>, [&](auto task) {
          // task decomposes over {KW, bk, CB/8} -> (k_idx, k_in_block, c_half).
          const auto t3 = array<index_int, 3>{KW, bk, CB / 8}.multi(task);
          const index_int k_idx = t3[0];
          const index_int k_in_block = t3[1];
          const index_int c_in_block = t3[2] * 8;
          const index_int k = k_base + k_idx * bk + k_in_block;
          auto trows = load_trows(k, c_base + c_in_block);
          repeat_c<4>([&](auto i_t_val) {
            const index_int i_t = i_t_val;
            auto ur = apply_gt(trows[i_t].t0, trows[i_t].t1, trows[i_t].t2);
            *as_vec<8>(&u_smem[u_cache_idx(k_idx, i_t * 4 + 0, k_in_block,
                                           c_in_block)]) = ur.u0;
            *as_vec<8>(&u_smem[u_cache_idx(k_idx, i_t * 4 + 1, k_in_block,
                                           c_in_block)]) = ur.u1;
            *as_vec<8>(&u_smem[u_cache_idx(k_idx, i_t * 4 + 2, k_in_block,
                                           c_in_block)]) = ur.u2;
            *as_vec<8>(&u_smem[u_cache_idx(k_idx, i_t * 4 + 3, k_in_block,
                                           c_in_block)]) = ur.u3;
          });
        });
      } else {
        // T storage: one task per (i_t, k_idx, k_in_block, c_chunk) --
        // load one T row's 3 columns and write its 4 U columns. The
        // extra i_t parallelism keeps more lanes issuing loads.
        constexpr index_int u_tasks = KW * 4 * bk * (CB / 8);
        idx.local_stride(_c<u_tasks>, [&](auto task) {
          // task decomposes over {KW, 4, bk, CB/8} -> (k_idx, i_t, k_in_block,
          // c_half).
          const auto t4 = array<index_int, 4>{KW, 4, bk, CB / 8}.multi(task);
          const index_int k_idx = t4[0];
          const index_int i_t = t4[1];
          const index_int k_in_block = t4[2];
          const index_int c_in_block = t4[3] * 8;
          const index_int k = k_base + k_idx * bk + k_in_block;
          vec<half, 8> t0;
          vec<half, 8> t1;
          vec<half, 8> t2;
          if (k < out_c) {
            t0 = load_t(t_off(i_t, 0, k, c_base + c_in_block));
            t1 = load_t(t_off(i_t, 1, k, c_base + c_in_block));
            t2 = load_t(t_off(i_t, 2, k, c_base + c_in_block));
          } else {
            t0 = vec<half, 8>{0};
            t1 = vec<half, 8>{0};
            t2 = vec<half, 8>{0};
          }
          auto ur = apply_gt(t0, t1, t2);
          *as_vec<8>(&u_smem[u_cache_idx(k_idx, i_t * 4 + 0, k_in_block,
                                         c_in_block)]) = ur.u0;
          *as_vec<8>(&u_smem[u_cache_idx(k_idx, i_t * 4 + 1, k_in_block,
                                         c_in_block)]) = ur.u1;
          *as_vec<8>(&u_smem[u_cache_idx(k_idx, i_t * 4 + 2, k_in_block,
                                         c_in_block)]) = ur.u2;
          *as_vec<8>(&u_smem[u_cache_idx(k_idx, i_t * 4 + 3, k_in_block,
                                         c_in_block)]) = ur.u3;
        });
      }
      // Workgroup barrier so every wave sees the cooperative writes
      // before reading them for WMMA. NW==1 has only one wave so the
      // s_wait_dscnt the compiler inserts before the LDS read suffices.
      if constexpr (NW > 1)
        winograd_lds_barrier();
    }

    // ---- WMMA with fused (or FE-deferred) output transform ----
    constexpr index_int wmma_chunks = CB / 16;

    // Construct V[wp] for this lane from register-resident v_pair.
    // c_offset selects which c-chunk (0 for CB=16; 0 or 16 for CB=32).
    // The 8 fp16 values are the 4 words v_pair[vc][0..3][wp], vc = c_offset/16.
    auto load_v = [&](index_int wp, index_int c_offset) {
      const index_int vc = c_offset / 16;
      return __builtin_bit_cast(
          vec<half, 8>,
          vec<uint32_t, 4>{__builtin_bit_cast(uint32_t, v_pair[vc][0][wp]),
                           __builtin_bit_cast(uint32_t, v_pair[vc][1][wp]),
                           __builtin_bit_cast(uint32_t, v_pair[vc][2][wp]),
                           __builtin_bit_cast(uint32_t, v_pair[vc][3][wp])});
    };
    // A operand row wp_i, from LDS.
    auto load_u_row = [&](index_int k_idx, index_int wp_i, index_int c_offset) {
      {
#if HIP_WINOGRAD_GFX11
        // gfx11 A operand in the native layout: read the lane's
        // own-half 8-c chunk and the peer half's chunk straight from
        // LDS (lanes l and l^16 read the same k row, so the peer chunk
        // is just the other 8-c read -- no cross-lane exchange). The
        // own-first interleave reproduces pack_wmma_fragment's
        // per-half k order bit-for-bit, so it stays consistent with
        // the B operand pack.
        {
          const index_int peer_off = 8 - c_off;
          auto rd = [&](index_int r_i, index_int co) {
            return *as_vec<8>(&u_smem[u_cache_idx(k_idx, wp_i * 4 + r_i,
                                                  m_in_wave, c_offset + co)]);
          };
          u_row16 r;
          r.u0 =
              interleave_wmma_fragment_gfx1151(rd(0, c_off), rd(0, peer_off));
          r.u1 =
              interleave_wmma_fragment_gfx1151(rd(1, c_off), rd(1, peer_off));
          r.u2 =
              interleave_wmma_fragment_gfx1151(rd(2, c_off), rd(2, peer_off));
          r.u3 =
              interleave_wmma_fragment_gfx1151(rd(3, c_off), rd(3, peer_off));
          return r;
        }
#else
        u_row r;
        r.u0 = *as_vec<8>(&u_smem[u_cache_idx(k_idx, wp_i * 4 + 0, m_in_wave,
                                              c_offset + c_off)]);
        r.u1 = *as_vec<8>(&u_smem[u_cache_idx(k_idx, wp_i * 4 + 1, m_in_wave,
                                              c_offset + c_off)]);
        r.u2 = *as_vec<8>(&u_smem[u_cache_idx(k_idx, wp_i * 4 + 2, m_in_wave,
                                              c_offset + c_off)]);
        r.u3 = *as_vec<8>(&u_smem[u_cache_idx(k_idx, wp_i * 4 + 3, m_in_wave,
                                              c_offset + c_off)]);
        return r;
#endif
      }
    };

    repeat_c<KW>([&](auto k_idx_val) {
      constexpr int k_idx = k_idx_val;

      auto get_ur = [&](auto wp_i_val, index_int c_offset) {
        constexpr int wp_i = wp_i_val;
        { return load_u_row(k_idx, wp_i, c_offset); }
      };
      repeat_c<4>([&](auto wp_i_val) {
        constexpr int wp_i = wp_i_val;
        vec<float, 8> m0{};
        vec<float, 8> m1{};
        vec<float, 8> m2{};
        vec<float, 8> m3{};
        // FE: continue the persistent accumulators (same registers
        // after coalescing) instead of folding into y this iteration.
        if constexpr (FE) {
          m0 = m_acc[wp_i * 4 + 0];
          m1 = m_acc[wp_i * 4 + 1];
          m2 = m_acc[wp_i * 4 + 2];
          m3 = m_acc[wp_i * 4 + 3];
        }
        {
          for (index_int ck = 0; ck < wmma_chunks; ++ck) {
            const index_int c_offset = ck * 16;
            auto ur = get_ur(wp_i_val, c_offset);
            auto b0 = load_v(wp_i * 4 + 0, c_offset);
            auto b1 = load_v(wp_i * 4 + 1, c_offset);
            auto b2 = load_v(wp_i * 4 + 2, c_offset);
            auto b3 = load_v(wp_i * 4 + 3, c_offset);
            wmma_quad_asm(ur.u0, b0, ur.u1, b1, ur.u2, b2, ur.u3, b3, m0, m1,
                          m2, m3);
          }
        }
        if constexpr (FE) {
          m_acc[wp_i * 4 + 0] = m0;
          m_acc[wp_i * 4 + 1] = m1;
          m_acc[wp_i * 4 + 2] = m2;
          m_acc[wp_i * 4 + 3] = m3;
        } else {
          fold_row(_c<k_idx>, _c<wp_i>, m0, m1, m2, m3);
        }
      });
    });

    // End-of-cb barrier: the next iteration overwrites the shared U
    // slots, so all waves must finish their WMMA reads first.
    if constexpr (u_via_lds and NW > 1)
      winograd_lds_barrier();
  }

  // FE: run the deferred output transform once, now that the c contraction
  // is summed in m_acc (the fold is linear).
  if constexpr (FE) {
    repeat_c<4>([&](auto wp_i_val) {
      fold_row(_c<0>, wp_i_val, m_acc[index_int{wp_i_val} * 4 + 0],
               m_acc[index_int{wp_i_val} * 4 + 1],
               m_acc[index_int{wp_i_val} * 4 + 2],
               m_acc[index_int{wp_i_val} * 4 + 3]);
    });
  }

  // ---- Output writeback for each k_block this workgroup covered ----
  // Reuse the per-lane (n_idx, th_idx, tw_idx) computed up at V-load setup.
  using out_type = typename Output::type;
#if HIP_WINOGRAD_GFX11
  const index_int k_row_offset = lane / 16;
  constexpr index_int k_row_stride = 2; // Alternating K rows per lane
#else
  const index_int k_row_offset = c_off;
  constexpr index_int k_row_stride = 1;
#endif
  if (not nt_active)
    return;

  const auto sn = out_shape.strides[0];
  const auto sk = out_shape.strides[1];
  const auto sh = out_shape.strides[2];
  const auto sw = out_shape.strides[3];
  auto *out_data = output.data();

  // The epilogue: apply f(y_val, inputs[multi_idx]...) at each output
  // position (winograd_conv_impl.h supplies f; the extra inputs, such as the
  // residual, are indexed at the same (n, k, h_out, w_out) position as the
  // output).
  //
  // The (j=0, j=1) outputs of each 2x2 winograd tile pack into a
  // vec<out_type, 2> written by one b32 store. Without this the compiler
  // emits two narrow stores per pair when f is non-trivial (it stops packing
  // the converted j=0/j=1 store pair), doubling the global_store count.

  static_assert(sizeof(out_type) == 2, "the stores are of 2-byte outputs");
  static_assert(not OUT_NHWC or (FULL_TILES and KW == 1),
                "the channels-last store is a shape-class store");
  if constexpr (OUT_NHWC) {
    // Channels-last output (the K stride is one element): the 8 K values a
    // lane stores for an output pixel are contiguous, one b128 store per
    // pixel. The epilogue runs on the lane's own K rows (the extra inputs
    // are read at those rows) before the rows are regrouped, so it computes
    // exactly what the channels-first store computes. With K a multiple of 8
    // the block is whole or its first half: the regrouped lane's 8 rows are
    // all in K or all outside.
    const uint32_t out_bytes =
        static_cast<uint32_t>(out_shape.element_space()) * sizeof(out_type);
    const auto out_rsrc = make_oob_buffer_rsrc(out_data, out_bytes);
    const index_int k_own = k_base + k_row_offset;
#if HIP_WINOGRAD_GFX11
    const index_int k_cont = k_base + (lane / 16) * 8;
#else
    const index_int k_cont = k_own;
#endif
    const bool k_ok = k_cont < out_c;
    // The extra inputs of this store are read per K row (the bias) or at
    // the store's own offsets (the residual), so no tile value but
    // out_tile_off is needed here.
    // The lane's 8 K values of the tile's first pixel; pixel (i, j) is a
    // step that is the same on every lane, the store's scalar offset.
    const uint32_t voff = out_tile_off + k_cont * sk * sizeof(out_type);
    // ODD: pixel (i, j) of a partial tile is outside the output for i = 1
    // past an odd H or j = 1 past an odd W (the input rows and columns
    // 2 of the tile: hi[2], wj[2]); such a store takes the out-of-range
    // offset. The same for a lane whose K rows are past K.
    auto pixel_voff = [&](index_int i, index_int j) {
      const bool in = k_ok and (i == 0 or hi[2]) and (j == 0 or wj[2]);
      return in ? voff : out_bytes;
    };
    constexpr bool own_rows =
        (std::remove_reference_t<Inputs>::per_k_row and ...);
    if constexpr (not own_rows) {
      // An extra input is stored like the output (the residual): regroup the
      // accumulator first and run the epilogue on the lane's contiguous K
      // rows, with that input's 8 values of the pixel as one load. The
      // epilogue is per value, so each (k, pixel) is computed from the same
      // operands as in the channels-first store.
      static_assert(not ODD, "no partial-tile store with a residual");
      // A lane past K reads valid bias rows; never stored.
      const index_int k_in = k_ok ? k_cont : index_int{0};
      repeat_c<2>([&](auto i) {
        repeat_c<2>([&](auto j) {
          const uint32_t soff =
              (index_int{i} * sh + index_int{j} * sw) * sizeof(out_type);
#if HIP_WINOGRAD_GFX11
          const vec<PostInput, 8> yv = regroup_wmma_k_rows_f32_gfx1151(
              y[0][index_int{i} * 2 + index_int{j}], lane < 16);
#else
          const vec<PostInput, 8> yv = y[0][index_int{i} * 2 + index_int{j}];
#endif
          const vec<out_type, 8> rows =
              f(yv, winograd_input_vec8(winograd_pair_member{}, inputs, k_in,
                                        voff, soff)...);
          if (k_ok)
            __builtin_amdgcn_raw_buffer_store_b128(
                __builtin_bit_cast(vec<uint32_t, 4>, rows), out_rsrc, voff,
                soff, 0);
        });
      });
      return;
    }
    repeat_c<2>([&](auto i) {
      repeat_c<2>([&](auto j) {
        auto in_vec8 = [&](const auto &inp) {
          vec<std::remove_reference_t<decltype(inp[array<index_int, 4>{}])>, 8>
              iv;
          repeat_c<8>([&](auto ki) {
            index_int k = k_own + index_int{ki} * k_row_stride;
            // Rows past K (a half block) read a valid row; never stored.
            if (k >= out_c)
              k = out_c - 1;
            iv[index_int{ki}] = inp[array<index_int, 4>{0, k, 0, 0}];
          });
          return iv;
        };
        const vec<PostInput, 8> yv = y[0][index_int{i} * 2 + index_int{j}];
        const vec<out_type, 8> packed = f(yv, in_vec8(inputs)...);
#if HIP_WINOGRAD_GFX11
        const vec<out_type, 8> rows =
            regroup_wmma_k_rows_gfx1151(packed, lane < 16);
#else
        const vec<out_type, 8> rows = packed;
#endif
        const uint32_t soff =
            (index_int{i} * sh + index_int{j} * sw) * sizeof(out_type);
        if constexpr (ODD) {
          __builtin_amdgcn_raw_buffer_store_b128(
              __builtin_bit_cast(vec<uint32_t, 4>, rows), out_rsrc,
              pixel_voff(i, j), soff, 0);
        } else if (k_ok) {
          __builtin_amdgcn_raw_buffer_store_b128(
              __builtin_bit_cast(vec<uint32_t, 4>, rows), out_rsrc, voff, soff,
              0);
        }
      });
    });
    return;
  }
  if constexpr (FULL_TILES) {
    // Every lane stores whole (j = 0, 1) pairs of its tile: one per K row
    // and output row, at voff (the lane's tile, first K row) + soff (the
    // K-row and H-row step, the same for all lanes).
    const uint32_t out_bytes =
        static_cast<uint32_t>(out_shape.element_space()) * sizeof(out_type);
    const auto out_rsrc = make_oob_buffer_rsrc(out_data, out_bytes);
    repeat_c<KW>([&](auto k_idx_val) {
      constexpr int k_idx = k_idx_val;
      const index_int k_row = k_base + k_idx * bk + k_row_offset;
      const uint32_t voff =
          (n_idx * sn + k_row * sk + (2 * th_idx) * sh + (2 * tw_idx) * sw) *
          sizeof(out_type);
      const bool k_whole = k_base + k_idx * bk + bk <= out_c;
      // ODD: the pair (j = 0, 1) of output row i is whole when the row is in
      // H (i = 0, or hi[2]) and column 1 in W (wj[2]); past an odd W only
      // j = 0 is stored, as a 16-bit store. Each lane issues both stores,
      // the one that does not apply at the out-of-range offset.
      const array<uint32_t, 2> voff_pair = {
          wj[2] ? voff : out_bytes, (hi[2] and wj[2]) ? voff : out_bytes};
      const array<uint32_t, 2> voff_single = {
          wj[2] ? out_bytes : voff, (hi[2] and not wj[2]) ? voff : out_bytes};
      auto store_row = [&](auto ki) {
        const index_int k = k_row + index_int{ki} * k_row_stride;
        repeat_c<2>([&](auto i) {
          const uint32_t soff =
              (index_int{ki} * k_row_stride * sk + index_int{i} * sh) *
              sizeof(out_type);
          const index_int h_out = 2 * th_idx + i;
          const array<index_int, 4> idx0{n_idx, k, h_out, 2 * tw_idx};
          const array<index_int, 4> idx1{n_idx, k, h_out, 2 * tw_idx + 1};
          vec<PostInput, 2> y_pair{
              static_cast<PostInput>(y[k_idx][i * 2 + 0][index_int{ki}]),
              static_cast<PostInput>(y[k_idx][i * 2 + 1][index_int{ki}])};
          const vec<out_type, 2> r =
              f(y_pair, winograd_input_pair(winograd_pair_member{}, inputs,
                                            idx0, idx1, voff, soff)...);
          if constexpr (ODD) {
            __builtin_amdgcn_raw_buffer_store_b32(
                __builtin_bit_cast(uint32_t, r), out_rsrc, voff_pair[i], soff,
                0);
            __builtin_amdgcn_raw_buffer_store_b16(
                __builtin_bit_cast(uint16_t, r[0]), out_rsrc, voff_single[i],
                soff, 0);
            return;
          }
          __builtin_amdgcn_raw_buffer_store_b32(__builtin_bit_cast(uint32_t, r),
                                                out_rsrc, voff, soff, 0);
        });
      };
#if HIP_WINOGRAD_GFX11
      // Rows ki < 4 are in the first half of the K block on every lane
      // (winograd_full_tiles_k_in); one uniform branch for the rest.
      repeat_c<4>(store_row);
      if (k_whole)
        repeat_c<4>([&](auto kj) { store_row(_c<decltype(kj)::value + 4>); });
#else
      repeat_c<8>([&](auto ki) {
        if (winograd_full_tiles_k_in(
                k_whole, ki, k_row + index_int{ki} * k_row_stride, out_c))
          store_row(ki);
      });
#endif
    });
    return;
  }
  // The bounded writeback (the general kernel) stores through a buffer
  // descriptor too: a 32-bit per-lane offset (base_offset) and the K-row /
  // H-row / W step in soffset.
  const auto out_rsrc_b = make_oob_buffer_rsrc(
      out_data,
      static_cast<uint32_t>(out_shape.element_space()) * sizeof(out_type));
  repeat_c<KW>([&](auto k_idx_val) {
    constexpr int k_idx = k_idx_val;
    const index_int base_offset = n_idx * sn +
                                  (k_base + k_idx * bk + k_row_offset) * sk +
                                  (2 * th_idx) * sh + (2 * tw_idx) * sw;
    const bool w_pair_in = 2 * tw_idx + 1 < out_w;
    repeat_c<8>([&](auto ki) {
      const index_int k =
          k_base + k_idx * bk + k_row_offset + index_int{ki} * k_row_stride;
      if (k < out_c) {
        repeat_c<2>([&](auto i) {
          const index_int h_out = 2 * th_idx + i;
          if (h_out < out_h) {
            // Both W in bounds: pack the two j outputs into one store.
            if (w_pair_in) {
              const index_int w_out0 = 2 * tw_idx;
              const index_int w_out1 = w_out0 + 1;
              const array<index_int, 4> idx0{n_idx, k, h_out, w_out0};
              const array<index_int, 4> idx1{n_idx, k, h_out, w_out1};
              // Pack the j=0 / j=1 pair into vec<out_type, 2> and call f
              // once on the packed value. The epilogue f is templated on
              // input types; invoking it with packed vecs lets the fused ops
              // (add, mul, max) emit v_pk_* packed ops instead of two scalar
              // ones. Each extra input is packed at its OWN element type --
              // not forced to the output type -- so f sees exactly what it
              // sees in the per-j path. f converts the result to out_type,
              // yielding vec<out_type, 2> for one packed store.
              vec<PostInput, 2> y_pair{
                  static_cast<PostInput>(y[k_idx][i * 2 + 0][index_int{ki}]),
                  static_cast<PostInput>(y[k_idx][i * 2 + 1][index_int{ki}])};
              const vec<out_type, 2> r =
                  f(y_pair,
                    vec<std::remove_reference_t<decltype(inputs[idx0])>, 2>{
                        inputs[idx0], inputs[idx1]}...);
              __builtin_amdgcn_raw_buffer_store_b32(
                  __builtin_bit_cast(uint32_t, r), out_rsrc_b,
                  base_offset * sizeof(out_type),
                  (index_int{ki} * k_row_stride * sk + i * sh) *
                      sizeof(out_type),
                  0);
              return;
            }
            // Otherwise a 2-byte store per in-bounds j.
            repeat_c<2>([&](auto j) {
              const index_int w_out = 2 * tw_idx + j;
              if (w_out < out_w) {
                const array<index_int, 4> out_idx{n_idx, k, h_out, w_out};
                const out_type r = static_cast<out_type>(f(
                    static_cast<PostInput>(y[k_idx][i * 2 + j][index_int{ki}]),
                    inputs[out_idx]...));
                __builtin_amdgcn_raw_buffer_store_b16(
                    __builtin_bit_cast(uint16_t, r), out_rsrc_b,
                    base_offset * sizeof(out_type),
                    (index_int{ki} * k_row_stride * sk + i * sh + j * sw) *
                        sizeof(out_type),
                    0);
              }
            });
          }
        });
      }
    });
  });
}

} // namespace hipdnn_ep::winograd
