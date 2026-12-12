/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipDeviceSelection.h"

#include <cstdio>
#include <vector>

using namespace mlir_compilation::customop;

namespace {

int g_failures = 0;

void check(bool cond, const char *what) {
  std::printf("%s %s\n", cond ? "[ OK ]" : "[FAIL]", what);
  if (!cond) {
    ++g_failures;
  }
}

constexpr size_t kGiB = size_t{1} << 30;

const std::vector<HipDeviceCandidate> kMixed = {
    {0, 100, 4 * kGiB, true},
    {1, 200, 16 * kGiB, true},
    {2, 300, 32 * kGiB, false},
};

void testSingleListed() {
  check(pickHipDevice(kMixed, {100}, {}) == 0, "single LUID: that device");
  check(pickHipDevice(kMixed, {300}, {}) == 2,
        "single LUID: that device even when unsupported");
  check(pickHipDevice(kMixed, {}, {0}) == 0, "single ordinal: that device");
}

void testAutomatic() {
  check(pickHipDevice(kMixed, {}, {}) == 1,
        "nothing listed: supported device with the most memory");
  check(pickHipDevice({}, {}, {}) == 0, "no devices: 0");
}

void testAmongListed() {
  check(pickHipDevice(kMixed, {100, 200}, {}) == 1,
        "listed LUIDs: most memory among them");
  check(pickHipDevice(kMixed, {100}, {1}) == 1,
        "listed LUID and ordinal: most memory among them");
  check(pickHipDevice(kMixed, {100, 300}, {}) == 0,
        "listed LUIDs: unsupported device skipped");
}

void testTie() {
  const std::vector<HipDeviceCandidate> twins = {
      {1, 200, 16 * kGiB, true},
      {0, 100, 16 * kGiB, true},
  };
  check(pickHipDevice(twins, {}, {}) == 0, "equal memory: lower ordinal");
}

void testFallback() {
  const std::vector<HipDeviceCandidate> unsupported = {
      {0, 100, 4 * kGiB, false},
      {1, 200, 16 * kGiB, false},
      {2, 300, 32 * kGiB, false},
  };
  check(pickHipDevice(unsupported, {200, 300}, {}) == 1,
        "listed all unsupported: first listed device");
  check(pickHipDevice(unsupported, {999, 300}, {}) == 2,
        "listed all unsupported: first listed device present");
  check(pickHipDevice(unsupported, {}, {}) == 0,
        "nothing listed, all unsupported: 0");
}

void testListedAbsent() {
  check(pickHipDevice(kMixed, {999}, {}) == 1,
        "single LUID absent: picked from all devices");
  check(pickHipDevice(kMixed, {998, 999}, {7}) == 1,
        "listed devices all absent: picked from all devices");
}

void testRequested() {
  check(checkRequestedHipDevice(kMixed, -1, 2) == HipDeviceRequest::Ok,
        "requested, nothing fixed: ok even when unsupported");
  check(checkRequestedHipDevice(kMixed, 1, 1) == HipDeviceRequest::Ok,
        "requested the fixed device: ok");
  check(checkRequestedHipDevice(kMixed, 1, 0) == HipDeviceRequest::Conflict,
        "requested another device than the fixed one: conflict");
  check(checkRequestedHipDevice(kMixed, -1, 3) == HipDeviceRequest::Invalid,
        "requested ordinal out of range: invalid");
  check(checkRequestedHipDevice(kMixed, 1, -1) == HipDeviceRequest::Invalid,
        "requested negative ordinal: invalid");
}

} // namespace

int main() {
  testSingleListed();
  testAutomatic();
  testAmongListed();
  testTie();
  testFallback();
  testListedAbsent();
  testRequested();
  if (g_failures != 0) {
    std::printf("%d failure(s)\n", g_failures);
    return 1;
  }
  return 0;
}
