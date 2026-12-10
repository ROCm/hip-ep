/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// AOT Winograd conv instances with 4 waves per group (see winograd_conv_impl.h).
#define MIGRAPHX_NLOCAL 128
#include "winograd_conv_impl.h"

int hip_winograd_launch_nw4(const HipWinogradArgs &a, int outBlocks,
                            int channelSplit, bool foldAtEnd,
                            bool fullTransform, bool cls) {
#if HIP_WINOGRAD_DEVICE_ENABLED
  if (outBlocks == 1 && channelSplit == 1 && foldAtEnd && !fullTransform) {
    if (!cls)
      return hip_winograd_launch_instance<4, 1, 1, true, false>(a);
    return a.c % 16 == 0
               ? hip_winograd_launch_instance<4, 1, 1, true, false, true, true>(a)
               : hip_winograd_launch_instance<4, 1, 1, true, false, true>(a);
  }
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

int hip_winograd_launch_res_nw4(const HipWinogradArgs &a, int outBlocks,
                                int channelSplit, bool foldAtEnd,
                                bool fullTransform) {
#if HIP_WINOGRAD_DEVICE_ENABLED
  if (outBlocks == 1 && channelSplit == 1 && foldAtEnd && !fullTransform)
    return a.c % 16 == 0
               ? hip_winograd_launch_res<4, 1, 1, true, false, true>(a)
               : hip_winograd_launch_res<4, 1, 1, true, false, false>(a);
#else
  (void)a;
  (void)outBlocks;
  (void)channelSplit;
  (void)foldAtEnd;
  (void)fullTransform;
#endif
  return -2;
}
