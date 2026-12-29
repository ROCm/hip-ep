/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The K-quants' MMQ tile kernels.

#include "kquant_mmq_launch.h"

namespace kquant_mmq {

int launchMmqKQuant(hipStream_t stream, int format, const MmqProblem &p) {
  switch (format) {
  case HIP_KQUANT_FORMAT_Q4_K:
    return launchMmqFormat<HIP_KQUANT_FORMAT_Q4_K>(stream, p);
  case HIP_KQUANT_FORMAT_Q5_K:
    return launchMmqFormat<HIP_KQUANT_FORMAT_Q5_K>(stream, p);
  case HIP_KQUANT_FORMAT_Q6_K:
    return launchMmqFormat<HIP_KQUANT_FORMAT_Q6_K>(stream, p);
  case HIP_KQUANT_FORMAT_Q3_K:
    return launchMmqFormat<HIP_KQUANT_FORMAT_Q3_K>(stream, p);
  case HIP_KQUANT_FORMAT_Q2_K:
    return launchMmqFormat<HIP_KQUANT_FORMAT_Q2_K>(stream, p);
  default:
    return -1;
  }
}

} // namespace kquant_mmq
