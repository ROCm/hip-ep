/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "HipDeviceSelection.h"

#include <algorithm>

namespace mlir_compilation::customop {

namespace {

const HipDeviceCandidate *
findByLuid(const std::vector<HipDeviceCandidate> &candidates, uint64_t luid) {
  for (const HipDeviceCandidate &c : candidates) {
    if (c.luid == luid) {
      return &c;
    }
  }
  return nullptr;
}

const HipDeviceCandidate *
findByOrdinal(const std::vector<HipDeviceCandidate> &candidates, int ordinal) {
  for (const HipDeviceCandidate &c : candidates) {
    if (c.ordinal == ordinal) {
      return &c;
    }
  }
  return nullptr;
}

const HipDeviceCandidate *
firstListed(const std::vector<HipDeviceCandidate> &candidates,
            const std::vector<uint64_t> &luids,
            const std::vector<int> &ordinals) {
  for (uint64_t luid : luids) {
    if (const HipDeviceCandidate *c = findByLuid(candidates, luid)) {
      return c;
    }
  }
  for (int ordinal : ordinals) {
    if (const HipDeviceCandidate *c = findByOrdinal(candidates, ordinal)) {
      return c;
    }
  }
  return nullptr;
}

} // namespace

bool isListedHipDevice(const HipDeviceCandidate &candidate,
                       const std::vector<uint64_t> &luids,
                       const std::vector<int> &ordinals) {
  return std::find(luids.begin(), luids.end(), candidate.luid) != luids.end() ||
         std::find(ordinals.begin(), ordinals.end(), candidate.ordinal) !=
             ordinals.end();
}

int pickHipDevice(const std::vector<HipDeviceCandidate> &candidates,
                  const std::vector<uint64_t> &luids,
                  const std::vector<int> &ordinals) {
  const HipDeviceCandidate *first = firstListed(candidates, luids, ordinals);
  if (first != nullptr && luids.size() + ordinals.size() == 1) {
    return first->ordinal;
  }

  const HipDeviceCandidate *best = nullptr;
  for (const HipDeviceCandidate &c : candidates) {
    if (!c.supported ||
        (first != nullptr && !isListedHipDevice(c, luids, ordinals))) {
      continue;
    }
    if (best == nullptr || c.memory > best->memory ||
        (c.memory == best->memory && c.ordinal < best->ordinal)) {
      best = &c;
    }
  }
  if (best != nullptr) {
    return best->ordinal;
  }
  return first != nullptr ? first->ordinal : 0;
}

HipDeviceRequest
checkRequestedHipDevice(const std::vector<HipDeviceCandidate> &candidates,
                        int locked, int ordinal) {
  if (findByOrdinal(candidates, ordinal) == nullptr) {
    return HipDeviceRequest::Invalid;
  }
  if (locked >= 0 && locked != ordinal) {
    return HipDeviceRequest::Conflict;
  }
  return HipDeviceRequest::Ok;
}

} // namespace mlir_compilation::customop
