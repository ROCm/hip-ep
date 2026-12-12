/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_DEVICE_SELECTION_H
#define HIP_DEVICE_SELECTION_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mlir_compilation::customop {

struct HipDeviceCandidate {
  int ordinal;
  uint64_t luid;
  size_t memory;
  // Has a loadable custom kernel library.
  bool supported;
};

// Whether `candidate` is named by its LUID in `luids` or its ordinal in
// `ordinals`.
bool isListedHipDevice(const HipDeviceCandidate &candidate,
                       const std::vector<uint64_t> &luids,
                       const std::vector<int> &ordinals);

// Picks the HIP device ordinal to run on. With a single listed device that is
// present, that device. Otherwise the supported candidate with the most
// memory (lower ordinal on a tie) among the listed ones, or among all when
// none of the listed ones is present. When no such candidate exists, the
// first listed device present, else 0.
int pickHipDevice(const std::vector<HipDeviceCandidate> &candidates,
                  const std::vector<uint64_t> &luids,
                  const std::vector<int> &ordinals);

enum class HipDeviceRequest { Ok, Invalid, Conflict };

// `in_use` is the device the process already uses (fixed, or used before any
// device was fixed), or -1.
HipDeviceRequest
checkRequestedHipDevice(const std::vector<HipDeviceCandidate> &candidates,
                        int in_use, int ordinal);

} // namespace mlir_compilation::customop

#endif // HIP_DEVICE_SELECTION_H
