/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// AOT Winograd conv instances with 8 waves per group (see winograd_conv_impl.h).
#define MIGRAPHX_NLOCAL 256
#include "winograd_conv_impl.h"

int hip_winograd_launch_nw8(const HipWinogradArgs &a, int outBlocks,
                            int channelSplit, bool foldAtEnd,
                            bool fullTransform, bool cls) {
#if HIP_WINOGRAD_DEVICE_ENABLED
  if (outBlocks == 1 && channelSplit == 1 && !foldAtEnd && fullTransform) {
    if (!cls)
      return hip_winograd_launch_instance<8, 1, 1, false, true>(a);
    return a.c % 16 == 0
               ? hip_winograd_launch_instance<8, 1, 1, false, true, true, true>(a)
               : hip_winograd_launch_instance<8, 1, 1, false, true, true>(a);
  }
  // A shape-class instance only for C a multiple of 16 (the configuration of
  // many channels); another C runs the general instance.
  if (outBlocks == 1 && channelSplit == 1 && foldAtEnd && !fullTransform &&
      (!cls || a.c % 16 == 0))
    return cls ? hip_winograd_launch_instance<8, 1, 1, true, false, true, true>(a)
               : hip_winograd_launch_instance<8, 1, 1, true, false>(a);
#else
  (void)a;
  (void)outBlocks;
  (void)channelSplit;
  (void)foldAtEnd;
  (void)fullTransform;
  (void)cls;
#endif
  return -2;
}

int hip_winograd_launch_res_nw8(const HipWinogradArgs &a, int outBlocks,
                                int channelSplit, bool foldAtEnd,
                                bool fullTransform) {
#if HIP_WINOGRAD_DEVICE_ENABLED
  if (outBlocks == 1 && channelSplit == 1 && !foldAtEnd && fullTransform)
    return a.c % 16 == 0
               ? hip_winograd_launch_res<8, 1, 1, false, true, true>(a)
               : -2;
  if (outBlocks == 1 && channelSplit == 1 && foldAtEnd && !fullTransform)
    return a.c % 16 == 0
               ? hip_winograd_launch_res<8, 1, 1, true, false, true>(a)
               : -2;
#else
  (void)a;
  (void)outBlocks;
  (void)channelSplit;
  (void)foldAtEnd;
  (void)fullTransform;
#endif
  return -2;
}
