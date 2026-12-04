/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The MMQ tile kernels of the 32-value formats but IQ4_NL.

#include "kquant_mmq_launch.h"

namespace kquant_mmq {

int launchMmqSmallBlock(hipStream_t stream, int format, const MmqProblem &p) {
  switch (format) {
  case HIP_KQUANT_FORMAT_Q8_0:
    return launchMmqFormat<HIP_KQUANT_FORMAT_Q8_0>(stream, p);
  case HIP_KQUANT_FORMAT_Q4_0:
    return launchMmqFormat<HIP_KQUANT_FORMAT_Q4_0>(stream, p);
  case HIP_KQUANT_FORMAT_Q4_1:
    return launchMmqFormat<HIP_KQUANT_FORMAT_Q4_1>(stream, p);
  case HIP_KQUANT_FORMAT_Q5_0:
    return launchMmqFormat<HIP_KQUANT_FORMAT_Q5_0>(stream, p);
  case HIP_KQUANT_FORMAT_Q5_1:
    return launchMmqFormat<HIP_KQUANT_FORMAT_Q5_1>(stream, p);
  case HIP_KQUANT_FORMAT_MXFP4:
    return launchMmqFormat<HIP_KQUANT_FORMAT_MXFP4>(stream, p);
  default:
    return -1;
  }
}

} // namespace kquant_mmq
