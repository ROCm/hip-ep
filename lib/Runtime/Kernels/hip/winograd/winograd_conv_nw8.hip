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
  if (outBlocks == 1 && channelSplit == 1 && !foldAtEnd && fullTransform)
    return cls ? hip_winograd_launch_instance<8, 1, 1, false, true, true>(a)
               : hip_winograd_launch_instance<8, 1, 1, false, true>(a);
  if (outBlocks == 1 && channelSplit == 1 && foldAtEnd && !fullTransform)
    return cls ? hip_winograd_launch_instance<8, 1, 1, true, false, true>(a)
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
