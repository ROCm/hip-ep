/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Host helpers of the nearest-neighbour autotune resolvers built after
// gqa_autotune.cpp's design (token_major_gqa, kquant_mmq): the environment
// switches, the once-per-line log, the device arch a table is stamped with,
// and the search for the nearest measured point a request can use.

#ifndef HIPDNN_EP_AUTOTUNE_NEAREST_LUT_H
#define HIPDNN_EP_AUTOTUNE_NEAREST_LUT_H

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#if !defined(HIPDNN_EP_AUTOTUNE_GPU_FREE)
#include <hip/hip_runtime.h>
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace hipdnn_ep {
namespace autotune {

// The variable's value, or "" when unset. (GetEnvironmentVariableA on
// Windows, as gqa_autotune.cpp reads its switches: the DLL's CRT environment
// is not the process's.)
inline std::string envValue(const char *name) {
#ifdef _WIN32
  char buf[64];
  const DWORD n = GetEnvironmentVariableA(name, buf, sizeof(buf));
  return (n > 0 && n < sizeof(buf)) ? std::string(buf, n) : std::string();
#else
  const char *value = std::getenv(name);
  return value ? std::string(value) : std::string();
#endif
}

inline bool envEnabled(const char *name) {
  const std::string value = envValue(name);
  return !value.empty() && value[0] >= '1';
}

// A resolve runs per dispatch; a log prints each distinct line once a
// process so a served model does not flood it.
inline bool logLineFirstSeen(const std::string &line) {
  static std::mutex mutex;
  static std::unordered_set<std::string> seen;
  std::lock_guard<std::mutex> lock(mutex);
  return seen.insert(line).second;
}

// The bare arch of device 0 ("gfx1151", without feature suffixes), or, built
// GPU-free (HIPDNN_EP_AUTOTUNE_GPU_FREE), the value of `gpuFreeArchVariable`,
// so a test can check a shipped table without a device.
inline std::string currentGpuArch(const char *gpuFreeArchVariable) {
#if defined(HIPDNN_EP_AUTOTUNE_GPU_FREE)
  return envValue(gpuFreeArchVariable);
#else
  (void)gpuFreeArchVariable;
  hipDeviceProp_t props;
  if (hipGetDeviceProperties(&props, 0) != hipSuccess)
    return std::string();
  std::string arch(props.gcnArchName);
  const size_t colon = arch.find(':');
  return colon == std::string::npos ? arch : arch.substr(0, colon);
#endif
}

// The nearest point of `points` by `distance2` (a squared distance) that
// `usable` accepts, and its squared distance; false when none is. As
// gqa_autotune.cpp's search: a stale or illegal nearest config is skipped
// for the next-nearest instead of launched.
template <class Point, class Distance2, class Usable>
bool nearestUsable(const std::vector<Point> &points, Distance2 distance2,
                   Usable usable, size_t &chosen, float &chosenDistance2) {
  if (points.empty())
    return false;
  // The nearest is usable almost always: find it in one pass, and order the
  // rest only when it is not.
  size_t nearest = 0;
  float nearestDistance2 = distance2(points[0]);
  for (size_t i = 1; i < points.size(); ++i) {
    const float d2 = distance2(points[i]);
    if (d2 < nearestDistance2) {
      nearest = i;
      nearestDistance2 = d2;
    }
  }
  if (usable(points[nearest])) {
    chosen = nearest;
    chosenDistance2 = nearestDistance2;
    return true;
  }
  std::vector<std::pair<float, size_t>> order;
  order.reserve(points.size());
  for (size_t i = 0; i < points.size(); ++i)
    if (i != nearest)
      order.emplace_back(distance2(points[i]), i);
  std::sort(order.begin(), order.end());
  for (const auto &[d2, index] : order) {
    if (usable(points[index])) {
      chosen = index;
      chosenDistance2 = d2;
      return true;
    }
  }
  return false;
}

} // namespace autotune
} // namespace hipdnn_ep

#endif // HIPDNN_EP_AUTOTUNE_NEAREST_LUT_H
