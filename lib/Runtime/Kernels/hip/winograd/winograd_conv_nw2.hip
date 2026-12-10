/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// AOT Winograd conv instances with 2 waves per group (see winograd_conv_impl.h).
#define MIGRAPHX_NLOCAL 64
#include "winograd_conv_impl.h"

int hip_winograd_launch_nw2(const HipWinogradArgs &a, int outBlocks,
                            int channelSplit, bool foldAtEnd,
                            bool fullTransform) {
#if HIP_WINOGRAD_DEVICE_ENABLED
  if (outBlocks == 1 && channelSplit == 1 && foldAtEnd && !fullTransform)
    return hip_winograd_launch_instance<2, 1, 1, true, false>(a);
#else
  (void)a;
  (void)outBlocks;
  (void)channelSplit;
  (void)foldAtEnd;
  (void)fullTransform;
#endif
  return -2;
}
