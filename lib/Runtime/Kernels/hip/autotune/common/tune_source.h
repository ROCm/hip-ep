/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPDNN_EP_AUTOTUNE_TUNE_SOURCE_H
#define HIPDNN_EP_AUTOTUNE_TUNE_SOURCE_H

#include <cstdint>

// HIP_KERNEL_API: dllexport when building custom_kernels_<arch>, as in
// gqa_autotune.h; hip_custom_kernels.h defines it under the same guard.
#ifndef HIP_KERNEL_API
#if defined(_WIN32)
#if defined(HIP_CUSTOM_KERNELS_EXPORTS)
#define HIP_KERNEL_API __declspec(dllexport)
#else
#define HIP_KERNEL_API
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define HIP_KERNEL_API __attribute__((visibility("default")))
#else
#define HIP_KERNEL_API
#endif
#endif // HIP_KERNEL_API

namespace hipdnn_ep {
namespace autotune {

// Where a resolved config came from, as gqa_autotune.h's GqaTuneSource:
// Exact is a measured point at distance 0, Nearest the closest usable
// measured point, Heuristic the compiled-in policy (no table for the device,
// or no measured point the request can use).
enum class TuneSource : uint8_t {
  Exact = 0,
  Nearest = 1,
  Heuristic = 2,
};

inline const char *tune_source_name(TuneSource source) {
  switch (source) {
  case TuneSource::Exact:
    return "exact";
  case TuneSource::Nearest:
    return "nearest";
  case TuneSource::Heuristic:
    return "heuristic";
  }
  return "unknown";
}

} // namespace autotune
} // namespace hipdnn_ep

#endif // HIPDNN_EP_AUTOTUNE_TUNE_SOURCE_H
