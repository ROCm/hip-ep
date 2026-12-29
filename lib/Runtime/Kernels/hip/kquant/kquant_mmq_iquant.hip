/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The I-quants' MMQ tile kernels.

#include "kquant_mmq_launch.h"

namespace kquant_mmq {

int launchMmqIQuant(hipStream_t stream, int format, const MmqProblem &p) {
  switch (format) {
  case HIP_KQUANT_FORMAT_IQ4_NL:
    return launchMmqFormat<HIP_KQUANT_FORMAT_IQ4_NL>(stream, p);
  case HIP_KQUANT_FORMAT_IQ4_XS:
    return launchMmqFormat<HIP_KQUANT_FORMAT_IQ4_XS>(stream, p);
  case HIP_KQUANT_FORMAT_IQ2_XXS:
    return launchMmqFormat<HIP_KQUANT_FORMAT_IQ2_XXS>(stream, p);
  case HIP_KQUANT_FORMAT_IQ2_XS:
    return launchMmqFormat<HIP_KQUANT_FORMAT_IQ2_XS>(stream, p);
  case HIP_KQUANT_FORMAT_IQ2_S:
    return launchMmqFormat<HIP_KQUANT_FORMAT_IQ2_S>(stream, p);
  case HIP_KQUANT_FORMAT_IQ3_XXS:
    return launchMmqFormat<HIP_KQUANT_FORMAT_IQ3_XXS>(stream, p);
  case HIP_KQUANT_FORMAT_IQ3_S:
    return launchMmqFormat<HIP_KQUANT_FORMAT_IQ3_S>(stream, p);
  case HIP_KQUANT_FORMAT_IQ1_S:
    return launchMmqFormat<HIP_KQUANT_FORMAT_IQ1_S>(stream, p);
  default:
    return -1;
  }
}

} // namespace kquant_mmq
