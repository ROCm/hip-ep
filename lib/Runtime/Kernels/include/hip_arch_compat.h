/*
 * Copyright (C) 2023 - 2025 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Wavefront-size / matrix-intrinsic portability shim.
 *
 * The custom kernels were originally written for RDNA3/RDNA4 (gfx11xx/gfx12xx),
 * which run wave32 and expose the WMMA matrix intrinsics
 * (__builtin_amdgcn_wmma_*). CDNA (gfx9xx, e.g. MI300/MI350) runs wave64 and has
 * no WMMA -- it uses MFMA instead. This header lets the shared kernel sources
 * compile for both families:
 *
 *   HIPDNN_WAVE_SIZE  compile-time wavefront size in the *device* pass
 *                     (64 on CDNA/gfx9xx, 32 on RDNA/gfx10xx+). Used to make
 *                     warp-shuffle reductions span the whole wave correctly.
 *   HIPDNN_HAS_WMMA   1 only in a device pass for an arch that has one of the
 *                     WMMA f16 16x16x16 builtins below (RDNA3/RDNA3.5/RDNA4).
 *                     0 on CDNA and in the host pass, so WMMA code paths
 *                     compile away (and are never launched -- the host
 *                     dispatch checks the device warpSize at runtime).
 *   HIPDNN_WMMA_GFX12 1 when only the newer, gfx12-style WMMA encoding is
 *                     available (see below). Selects the fragment layout the
 *                     kernels must use.
 *
 * ROCm 7.x no longer defines __AMDGCN_WAVEFRONT_SIZE[_], so we key off the
 * clang-provided GPU-family macros (__GFX8__, __GFX9__, __GFX11__, __GFX12__)
 * for the wave size. WMMA support/layout, however, is NOT reliably keyed off
 * those family macros: gfx1170 ("RDNA 4m") is numbered under the gfx11 family
 * (__GFX11__ is defined, __GFX12__ is not) but its hardware does not implement
 * the original gfx11 WMMA encoding (WMMA256bInsts) at all -- only the newer,
 * unified encoding introduced for gfx12 (WMMA128bInsts). Concretely, on this
 * target __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32) is false
 * and __has_builtin(..._w32_gfx12) is true, even though __GFX11__ is set.
 * Verified by compiling a probe for each target with AMD clang 23.0.0git:
 *   gfx1100/1102/1150/1151/gfx11-generic -> old builtin only, __GFX11__
 *   gfx1170                              -> new (_gfx12) builtin only, __GFX11__
 *   gfx1200/1201/gfx12-generic           -> new (_gfx12) builtin only, __GFX12__
 * So WMMA capability/layout must be probed via __has_builtin against the
 * *builtin names*, not the family macros -- that automatically resolves per
 * the actual -offload-arch of each object in a multi-arch build, which is
 * exactly the "pick the right code per machine" behavior HIP's fat-binary
 * loader then dispatches at load time.
 *
 * The two encodings differ in exactly three ways (see gemm_wmma_kernel.hip /
 * gqa_kernel.hip for the empirically-verified per-lane formulas):
 *   - fragment width: 16 elements/lane (gfx11, K replicated across lane/16)
 *     vs 8 elements/lane (gfx12-style, K split by lane/16, no replication)
 *   - the builtin itself (plain vs "_gfx12" suffix)
 *   - accumulator row mapping: e*2+pair (gfx11, interleaved) vs pair*8+e
 *     (gfx12-style, blocked). The M/N<->lane mapping (row=lane%16 for A,
 *     col=lane%16 for B/output) is identical between the two encodings.
 */
#ifndef HIP_ARCH_COMPAT_H
#define HIP_ARCH_COMPAT_H

#if defined(__HIP_DEVICE_COMPILE__)
#  if defined(__GFX8__) || defined(__GFX9__)
#    define HIPDNN_WAVE_SIZE 64
#  else
#    define HIPDNN_WAVE_SIZE 32
#  endif
#else
/* Host pass: value is unused inside __global__ bodies, but must be a valid
 * compile-time constant for shared-memory sizing etc. */
#  define HIPDNN_WAVE_SIZE 32
#endif

#if defined(__HIP_DEVICE_COMPILE__) &&                                        \
    __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32)
#  define HIPDNN_HAS_WMMA 1
#  define HIPDNN_WMMA_GFX12 0
#elif defined(__HIP_DEVICE_COMPILE__) &&                                      \
    __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12)
#  define HIPDNN_HAS_WMMA 1
#  define HIPDNN_WMMA_GFX12 1
#else
#  define HIPDNN_HAS_WMMA 0
#  define HIPDNN_WMMA_GFX12 0
#endif

/* Fragment element count for one A/B operand of the f16 16x16x16 WMMA op:
 * the whole K=16 (replicated across the wave's two lane-halves) on gfx11, or
 * half of K=16 (no replication, split by lane/16) on the gfx12-style
 * encoding. The accumulator is always 8 elements/lane in both encodings. */
#define HIPDNN_WMMA_FRAG_ELEMS (HIPDNN_WMMA_GFX12 ? 8 : 16)

/* Wave32 VGPRs per SIMD on the arch this device pass compiles for: 1536 on
 * gfx1100, gfx1101, gfx1151, gfx1200 and gfx1201, 1024 on the other gfx11
 * parts, on gfx1170, and on gfx11-generic, which must fit its smallest member.
 * amdgpu_waves_per_eu(N) is a budget of HIPDNN_VGPRS_PER_SIMD / N registers,
 * so a register tile sized for one file can spill on the other. Unlisted archs
 * get 1024, the smaller budget. */
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1151__) ||    \
    defined(__gfx1200__) || defined(__gfx1201__)
#  define HIPDNN_VGPRS_PER_SIMD 1536
#else
#  define HIPDNN_VGPRS_PER_SIMD 1024
#endif

/* The occupancy that gives a kernel R VGPRs on this target. A wave count
 * worked out for gfx1151's file grants a third fewer registers on the
 * gfx11-generic binary gfx1150 / 1151 / 1152 run, so a kernel that needs R
 * registers asks for amdgpu_waves_per_eu(HIPDNN_WAVES_FOR_VGPRS(R)) instead.
 * The 1024 fallback for unlisted archs can only make the request more
 * generous (fewer waves, more registers), never cause a spill. */
#define HIPDNN_WAVES_FOR_VGPRS(R) (HIPDNN_VGPRS_PER_SIMD / (R))

#if HIPDNN_WMMA_GFX12
#  define HIPDNN_WMMA_F32_16X16X16_F16(a, b, c)                               \
     __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12((a), (b), (c))
#else
#  define HIPDNN_WMMA_F32_16X16X16_F16(a, b, c)                               \
     __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((a), (b), (c))
#endif

/* LDS-only workgroup barrier.
 *
 * __syncthreads() is a full workgroup fence: on RDNA it emits s_waitcnt for both
 * counters, s_barrier, AND buffer_gl0_inv, because a workgroup can span the two
 * CUs of a WGP and global-memory coherence between them requires invalidating
 * the per-CU L0. A loop that only ever synchronizes shared memory -- its global
 * loads private to the thread that issues them, its global stores never read
 * back by the workgroup -- pays for the store drain and the L0 flush on every
 * step, and loses any L0 hits the next step's loads might have had.
 *
 * The "memory" clobber is what keeps the compiler from moving LDS accesses
 * across the barrier; without it the raw s_barrier intrinsic is IntrNoMem and
 * reordering is legal.
 *
 * The standalone s_barrier instruction is provided by the gfx9, gfx10 and
 * gfx11 families. gfx12 replaced it with the s_barrier_signal/s_barrier_wait
 * pair and split the wait counters, so it gets its own sequence: drain only
 * the LDS counter (dscnt) and signal/wait on the workgroup barrier (-1).
 * __syncthreads() there waits on loadcnt as well, which drains every
 * in-flight global prefetch at each barrier, and adds a global_inv. Later
 * architectures fall back to __syncthreads(), which is always correct (a
 * strictly stronger full-workgroup fence); it only reintroduces the redundant
 * drain and L0 flush the raw asm skips. */
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__) &&                   \
    (defined(__GFX9__) || defined(__GFX10__) || defined(__GFX11__))
#define HIPDNN_LDS_BARRIER()                                                    \
    __asm__ __volatile__("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory")
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__) &&                 \
    defined(__GFX12__)
#define HIPDNN_LDS_BARRIER()                                                    \
    __asm__ __volatile__(                                                       \
        "s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" :::      \
            "memory")
#else
#define HIPDNN_LDS_BARRIER() __syncthreads()
#endif

/* bf16 16x16x16 WMMA: same gfx11 vs gfx12-style split as f16. gfx1151
 * (RDNA 3.5) exposes the original encoding. */
#if defined(__HIP_DEVICE_COMPILE__) &&                                        \
    __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32)
#  define HIPDNN_HAS_WMMA_BF16 1
#  define HIPDNN_WMMA_F32_16X16X16_BF16(a, b, c)                              \
     __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32((a), (b), (c))
#elif defined(__HIP_DEVICE_COMPILE__) &&                                      \
    __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12)
#  define HIPDNN_HAS_WMMA_BF16 1
#  define HIPDNN_WMMA_F32_16X16X16_BF16(a, b, c)                              \
     __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12((a), (b), (c))
#else
#  define HIPDNN_HAS_WMMA_BF16 0
#endif

#if defined(__HIPCC__)
/* __device__/__forceinline__ come from hip_runtime.h; some callers (e.g.
 * matmul_nbits_kernel.hip) include this header before it, so pull it in here
 * too rather than depending on include order. */
#include <hip/hip_runtime.h>
/* K-axis base offset (within a 16-wide K tile) that a fragment load must add
 * for this lane's pair-half (pair = lane/16). Zero on gfx11 (each lane loads
 * the whole 16-wide K range); pair*8 on the gfx12-style encoding (each lane
 * loads only its half). */
__device__ __forceinline__ int hipdnn_wmma_k_off(int pair) {
#if HIPDNN_WMMA_GFX12
  return pair * 8;
#else
  (void)pair;
  return 0;
#endif
}

/* Row contributed by accumulator element `e` (0..7) for this lane's pair-half
 * (pair = lane/16): interleaved (e*2+pair) on gfx11, blocked (pair*8+e) on
 * the gfx12-style encoding. col is lane%16 in both encodings (unchanged). */
__device__ __forceinline__ int hipdnn_wmma_acc_row(int pair, int e) {
#if HIPDNN_WMMA_GFX12
  return pair * 8 + e;
#else
  return e * 2 + pair;
#endif
}
#endif  /* __HIPCC__ */

/* Portable 4x8-bit integer dot-product with i32 accumulate (a signed, b treated
 * as small non-negative bytes -- e.g. unpacked 4-bit weight nibbles 0..15, or
 * the 0x01010101 mask used to sum a quantized activation vector).
 *
 * RDNA3/RDNA4 (gfx11xx/gfx12xx) expose the mixed-sign v_dot4_i32_iu8 via
 * __builtin_amdgcn_sudot4 (dot8-insts). CDNA (gfx9xx, e.g. MI300/MI350) has no
 * dot8-insts but does provide the signed v_dot4_i32_i8
 * (__builtin_amdgcn_sdot4). Because every `b` operand here is a byte in [0,127],
 * the signed and unsigned interpretations are numerically identical, so the CDNA
 * signed intrinsic is a drop-in. The scalar branch keeps the host pass (and any
 * arch without dot instructions) compilable; it is never used for codegen on the
 * supported GPUs. Only defined in a HIP translation unit. */
#if defined(__HIPCC__)
__device__ static inline int hipdnn_sudot4(int a, int b, int acc) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
  return __builtin_amdgcn_sudot4(true, a, false, b, acc, false);
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
  return __builtin_amdgcn_sdot4(a, b, acc, false);
#else
  int r = acc;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int av = static_cast<int>(static_cast<signed char>((a >> (i * 8)) & 0xFF));
    const int bv = static_cast<int>(static_cast<unsigned char>((b >> (i * 8)) & 0xFF));
    r += av * bv;
  }
  return r;
#endif
}
#endif  /* __HIPCC__ */

/* Portable 4x8-bit integer dot-product with i32 accumulate where BOTH operand
 * signednesses are chosen by the caller. hipdnn_sudot4 above hard-codes
 * "signed a, non-negative b", which does not cover an i8 x i8 or ui8 x ui8
 * quantized GEMM.
 *
 * The intrinsic's sign flags must be compile-time constants, hence template
 * parameters rather than runtime bools.
 *
 * RDNA3/RDNA4 (gfx11xx/gfx12xx) take both flags directly on the mixed-sign
 * v_dot4_i32_iu8. CDNA (gfx9xx) has only the uniformly-signed v_dot4_i32_i8 and
 * uniformly-unsigned v_dot4_i32_u8, so a mixed-sign pair there falls through to
 * the scalar branch. The scalar branch also keeps the host pass (and any arch
 * without dot instructions) compilable. Only defined in a HIP translation
 * unit. */
#if defined(__HIPCC__)
template <bool ASigned, bool BSigned>
__device__ static inline int hipdnn_dot4(int a, int b, int acc) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
  return __builtin_amdgcn_sudot4(ASigned, a, BSigned, b, acc, false);
#else
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
  if constexpr (ASigned && BSigned)
    return __builtin_amdgcn_sdot4(a, b, acc, false);
  else if constexpr (!ASigned && !BSigned)
    return static_cast<int>(__builtin_amdgcn_udot4(
        static_cast<unsigned>(a), static_cast<unsigned>(b),
        static_cast<unsigned>(acc), false));
#endif
  int r = acc;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int a_byte = (a >> (i * 8)) & 0xFF;
    const int b_byte = (b >> (i * 8)) & 0xFF;
    const int av =
        ASigned ? static_cast<int>(static_cast<signed char>(a_byte)) : a_byte;
    const int bv =
        BSigned ? static_cast<int>(static_cast<signed char>(b_byte)) : b_byte;
    r += av * bv;
  }
  return r;
#endif
}
#endif  /* __HIPCC__ */

/* Host-side runtime probe for the wavefront size of the *currently selected*
 * device. Used by the host dispatch to avoid launching WMMA kernels on CDNA
 * (where they compile to a trap) and to size blocks as whole waves.
 *
 * The result is cached per device ordinal rather than once per process: a host
 * may drive several GPUs of different families (e.g. a gfx1151 APU alongside a
 * discrete card), and a single cached answer would then be applied to the wrong
 * device after hipSetDevice. Query failure yields 32, the RDNA/WMMA-capable
 * default, so dispatch decisions stay as they were before CDNA support. A failed
 * query also clears the error it leaves, so a later hipGetLastError() after a
 * kernel launch does not report it. */
#ifdef __cplusplus
#include <cstring>
#include <hip/hip_runtime.h>
static inline int hipdnn_device_wave_size() {
  constexpr int kMaxCachedDevices = 16;
  // Zero-initialized (0 == not probed yet), so no thread-safe-statics guard is
  // emitted; concurrent probes race only to write the same value.
  static int cached[kMaxCachedDevices] = {};

  auto probe = [](int d) {
    hipDeviceProp_t p;
    if (hipGetDeviceProperties(&p, d) != hipSuccess) {
      (void)hipGetLastError();
      return 32;
    }
    return p.warpSize >= 64 ? 64 : 32;
  };

  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0) {
    (void)hipGetLastError();
    return 32;
  }
  if (dev >= kMaxCachedDevices)
    return probe(dev);

  int w = cached[dev];
  if (w == 0) {
    w = probe(dev);
    cached[dev] = w;
  }
  return w;
}

static inline bool hipdnn_device_is_wave64() {
  return hipdnn_device_wave_size() >= 64;
}

/* Whether a target named by gcnArchName has the WMMA matrix instructions, which
 * gfx11 and gfx12 have and every earlier family lacks. Wave size does not
 * decide this: gfx10 is wave32 without them. Only the families known to lack
 * WMMA are excluded, so an empty or unrecognised name (gcnArchName has been
 * seen empty on some Windows builds) keeps the dispatch it had before. Feature
 * suffixes such as ":xnack-" do not matter to a prefix test. */
static inline bool hipdnn_arch_has_wmma(const char *gcnArchName) {
  static const char *const kWithoutWmma[] = {"gfx8", "gfx9", "gfx10"};
  for (const char *family : kWithoutWmma) {
    if (std::strncmp(gcnArchName, family, std::strlen(family)) == 0)
      return false;
  }
  return true;
}

/* Host-side probe for whether the currently selected device can run the WMMA
 * kernels, which compile to a trap on a target without the instructions. Cached
 * per device ordinal for the same reason as hipdnn_device_wave_size(). A failed
 * query reports no WMMA, because the scalar kernels run everywhere and the WMMA
 * ones trap where the instructions are missing. The failure is not cached, so
 * the next call probes again. It also clears the error the failed query left,
 * so a later hipGetLastError() after a kernel launch does not report it. */
static inline bool hipdnn_device_has_wmma() {
  if (hipdnn_device_is_wave64())
    return false;

  constexpr int kMaxCachedDevices = 16;
  // 0 == not probed yet, 1 == has WMMA, 2 == does not.
  static int cached[kMaxCachedDevices] = {};

  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0) {
    (void)hipGetLastError();
    return false;
  }
  if (dev < kMaxCachedDevices && cached[dev] != 0)
    return cached[dev] == 1;

  hipDeviceProp_t p;
  if (hipGetDeviceProperties(&p, dev) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  const bool hasWmma = hipdnn_arch_has_wmma(p.gcnArchName);
  if (dev < kMaxCachedDevices)
    cached[dev] = hasWmma ? 1 : 2;
  return hasWmma;
}
#endif

#endif  /* HIP_ARCH_COMPAT_H */
