/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- winograd_conv_kernel.hip - AOT Winograd F(2x2, 3x3) conv entry -----===//
//
// hip_winograd_f23_conv_f16 picks the compiled instance for a configuration
// and launches it. The instances live in winograd_conv_nw<waves>.hip, one
// table each; the shape rule (pickWinogradInstance in
// lib/Compiler/WinogradKernel.cpp) only assigns configurations from them.
// A slice without Winograd code (HIP_WINOGRAD_NO_INSTANCES) does not compile
// those units, and the entry returns -2.
// hip_winograd_f23_conv_f16_last_config reads back the instance that ran.
//
//===----------------------------------------------------------------------===//

#include <hip/hip_runtime.h>

#include <cstdint>

#include "hip_custom_kernels.h"
#include "winograd_conv.h"

#if !HIP_WINOGRAD_NO_INSTANCES
namespace {

// The instance of (waves, fold_at_end, full_transform, kind), or null.
HipWinogradLaunch findInstance(int waves, bool fe, bool ft,
                               HipWinogradKind kind) {
  HipWinogradTable table;
  switch (waves) {
  case 4:
    table = hip_winograd_table_nw4();
    break;
  case 8:
    table = hip_winograd_table_nw8();
    break;
  default:
    return nullptr;
  }
  for (size_t i = 0; i < table.size; ++i) {
    const HipWinogradInstance &in = table.instances[i];
    if (in.foldAtEnd == fe && in.fullTransform == ft && in.kind == kind)
      return in.launch;
  }
  return nullptr;
}

// The instance of the last launch on this host thread that returned 0, for
// hip_winograd_f23_conv_f16_last_config.
struct LastConfig {
  int waves, foldAtEnd, fullTransform, kind;
};
thread_local LastConfig lastConfig{};
thread_local bool lastConfigValid = false;

int launchInstance(HipWinogradLaunch launch, const HipWinogradArgs &a,
                   int waves, bool fe, bool ft, HipWinogradKind kind) {
  const int status = launch(a);
  if (status == 0) {
    lastConfig = {waves, fe, ft, static_cast<int>(kind)};
    lastConfigValid = true;
  }
  return status;
}

} // namespace
#endif

extern "C" int hip_winograd_f23_conv_f16_last_config(int *waves,
                                                     int *fold_at_end,
                                                     int *full_transform,
                                                     int *kind) {
#if HIP_WINOGRAD_NO_INSTANCES
  (void)waves, (void)fold_at_end, (void)full_transform, (void)kind;
  return -2;
#else
  if (!waves || !fold_at_end || !full_transform || !kind || !lastConfigValid)
    return -1;
  *waves = lastConfig.waves;
  *fold_at_end = lastConfig.foldAtEnd;
  *full_transform = lastConfig.fullTransform;
  *kind = lastConfig.kind;
  return 0;
#endif
}

extern "C" int hip_winograd_f23_conv_f16(
    void *stream, const void *x, const void *store, const void *bias,
    const void *residual, void *y, int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t K, int waves, int fold_at_end, int full_transform, int act,
    float alpha, float scale, float alpha2, int shape_class) {
  if (!x || !store || !y || N <= 0 || C <= 0 || H <= 0 || W <= 0 || K <= 0)
    return -1;
  // Include the input guards. Like the compiler, bound the filter using
  // the 12-coefficient T store for all requests. The weight transform
  // checks what it actually writes (9 coefficients for raw g, 12 for T).
  constexpr int64_t kMax = INT64_C(0x7fffffff);
  if (N * C * H * W * 2 + 2 * HIP_WINOGRAD_INPUT_GUARD_BYTES > kMax ||
      N * K * H * W > kMax || hip_winograd_f23_store_bytes(K, C, 0) > kMax)
    return -3;
  HipWinogradArgs a;
  a.stream = stream;
  a.x = x;
  a.store = store;
  a.bias = bias;
  a.y = y;
  a.n = static_cast<uint32_t>(N);
  a.c = static_cast<uint32_t>(C);
  a.h = static_cast<uint32_t>(H);
  a.w = static_cast<uint32_t>(W);
  a.k = static_cast<uint32_t>(K);
  a.alpha = alpha;
  a.act = act ? 1 : 0;
  a.res = residual;
  a.scale = scale;
  a.alpha2 = alpha2;
#if HIP_WINOGRAD_NO_INSTANCES
  (void)waves, (void)fold_at_end, (void)full_transform, (void)shape_class;
  return -2;
#else
  const bool fe = fold_at_end != 0, ft = full_transform != 0;
  const bool c16 = a.c % 16 == 0;
  // shape_class is a set of flags: bit 0 allows the shape-class instance,
  // bit 1 says the output is stored [N, H, W, K], bit 2 that the input is
  // stored [N, H, W, C]. Only shape-class, residual and odd-class instances
  // read or store channels-last, and they read whole 8-channel vectors: fail
  // instead of reading or storing another layout. With a residual and bit 1
  // the residual is stored [N, H, W, K] too. Bit 5 allows the odd-class
  // instance for an odd H or W with both tensors channels-first (with bit 1
  // or 2 an odd H or W always runs it).
  // Bits 3 and 4: x is the source of a 2x view of the input (8: a
  // DepthToSpace, blocksize 2, DCR; 16: a nearest 2x upsample). Shape-class
  // instances only, with a packed output and no residual. The source is
  // packed too, except a DepthToSpace source with bit 2, which is stored
  // [N, H / 2, W / 2, 4 C] (C a multiple of 8).
  if (shape_class & 24) {
    a.inView = (shape_class & 8) ? 1 : 2;
    a.inNhwc = (shape_class & 4) != 0;
    if ((shape_class & 24) == 24 || (shape_class & 2) || residual ||
        !hip_winograd_shape_class(a) ||
        (a.inNhwc && (a.inView != 1 || a.c % 8 != 0)))
      return -1;
    using Kd = HipWinogradKind;
    HipWinogradKind kind = c16 ? Kd::ClassC16Up2 : Kd::ClassUp2;
    if (a.inView == 1 && a.inNhwc)
      kind = c16 ? Kd::ClassC16D2sIn : Kd::ClassD2sIn;
    else if (a.inView == 1)
      kind = c16 ? Kd::ClassC16D2s : Kd::ClassD2s;
    if (HipWinogradLaunch launch = findInstance(waves, fe, ft, kind))
      return launchInstance(launch, a, waves, fe, ft, kind);
    HipWinogradLaunch launch = findInstance(4, true, ft, kind);
    return launch ? launchInstance(launch, a, 4, true, ft, kind) : -2;
  }
  if (shape_class & 6) {
    a.outNhwc = (shape_class & 2) != 0;
    a.inNhwc = (shape_class & 4) != 0;
    if (a.inNhwc && a.c % 8 != 0)
      return -1;
    using Kd = HipWinogradKind;
    HipWinogradKind kind;
    if (residual) {
      // The residual pairs or vectors load as 32-bit words.
      if (!hip_winograd_shape_class(a) ||
          reinterpret_cast<uintptr_t>(residual) % 4 != 0)
        return -1;
      kind = hip_winograd_layout_kind(Kd::Res, Kd::ResNhwc, c16, a.outNhwc,
                                      a.inNhwc);
    } else if (hip_winograd_shape_class(a)) {
      kind = hip_winograd_layout_kind(Kd::Class, Kd::ClassNhwc, c16, a.outNhwc,
                                      a.inNhwc);
    } else if (hip_winograd_odd_class(a)) {
      kind = hip_winograd_layout_kind(Kd::Odd, Kd::OddNhwc, c16, a.outNhwc,
                                      a.inNhwc);
    } else {
      return -1;
    }
    if (HipWinogradLaunch launch = findInstance(waves, fe, ft, kind))
      return launchInstance(launch, a, waves, fe, ft, kind);
    HipWinogradLaunch launch = findInstance(4, true, ft, kind);
    return launch ? launchInstance(launch, a, 4, true, ft, kind) : -2;
  }
  if (residual) {
    // The residual instances are shape-class kernels; the residual pairs
    // load as 32-bit words.
    if (!hip_winograd_shape_class(a) ||
        reinterpret_cast<uintptr_t>(residual) % 4 != 0)
      return -1;
    const HipWinogradKind kind =
        c16 ? HipWinogradKind::ResC16 : HipWinogradKind::Res;
    if (HipWinogradLaunch launch = findInstance(waves, fe, ft, kind))
      return launchInstance(launch, a, waves, fe, ft, kind);
    // Never an instance without the residual (it would drop it): the 4-wave
    // residual instance, which has every C, if it reads the same store.
    HipWinogradLaunch launch = findInstance(4, true, ft, kind);
    return launch ? launchInstance(launch, a, 4, true, ft, kind) : -2;
  }
  // The shape-class instance when allowed, in the class and compiled (for
  // this C), else the general one.
  if ((shape_class & 1) && hip_winograd_shape_class(a)) {
    const HipWinogradKind kind =
        c16 ? HipWinogradKind::ClassC16 : HipWinogradKind::Class;
    if (HipWinogradLaunch launch = findInstance(waves, fe, ft, kind))
      return launchInstance(launch, a, waves, fe, ft, kind);
  }
  // The odd-class instance when allowed, for an odd H or W.
  if ((shape_class & 32) && (a.h % 2 != 0 || a.w % 2 != 0) &&
      hip_winograd_odd_class(a)) {
    const HipWinogradKind kind =
        c16 ? HipWinogradKind::OddC16 : HipWinogradKind::Odd;
    if (HipWinogradLaunch launch = findInstance(waves, fe, ft, kind))
      return launchInstance(launch, a, waves, fe, ft, kind);
  }
  HipWinogradLaunch launch =
      findInstance(waves, fe, ft, HipWinogradKind::General);
  return launch ? launchInstance(launch, a, waves, fe, ft,
                                 HipWinogradKind::General)
                : -2;
#endif
}
