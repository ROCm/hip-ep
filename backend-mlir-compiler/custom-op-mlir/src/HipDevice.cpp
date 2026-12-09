/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "HipDevice.h"

#ifdef HIPDNN_EP_LINK_HIP_HOST
#include <hip/hip_runtime_api.h>

#include "LlvmIrJit.h"
#include "hip/env.h"

#include <glog/logging.h>
#include <llvm/Support/FileSystem.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <vector>
#endif

namespace mlir_compilation::customop {

#ifdef HIPDNN_EP_LINK_HIP_HOST
namespace {

std::string archOf(const hipDeviceProp_t &prop) {
  std::string arch = prop.gcnArchName;
  if (auto colon = arch.find(':'); colon != std::string::npos)
    arch.resize(colon); // "gfx1100:sramecc+:xnack-" -> "gfx1100"
  return arch;
}

uint64_t luidOf(const hipDeviceProp_t &prop) {
  uint64_t luid = 0;
  std::memcpy(&luid, prop.luid, sizeof(luid));
  return luid;
}

bool hasCustomKernelLibrary(const std::string &arch) {
#ifdef HIPDNN_EP_LOAD_KERNEL_DLLS
  for (const std::string &path : customKernelLibraryCandidates(arch)) {
    if (llvm::sys::fs::exists(path))
      return true;
  }
  return false;
#else
  (void)arch;
  return true;
#endif
}

struct Candidate {
  int ordinal;
  uint64_t luid;
  size_t memory;
  bool supported;
};

int pickDevice(const uint64_t *luids, size_t luid_count) {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
    (void)hipGetLastError();
    return 0;
  }
  std::vector<Candidate> candidates;
  for (int i = 0; i < count; ++i) {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, i) != hipSuccess) {
      (void)hipGetLastError();
      continue;
    }
    candidates.push_back({i, luidOf(prop), prop.totalGlobalMem,
                          hasCustomKernelLibrary(archOf(prop))});
  }

  const auto listed = [&](const Candidate &c) {
    return std::find(luids, luids + luid_count, c.luid) != luids + luid_count;
  };
  if (luid_count == 1) {
    for (const Candidate &c : candidates) {
      if (listed(c))
        return c.ordinal;
    }
  }
  const bool any_listed =
      std::any_of(candidates.begin(), candidates.end(), listed);

  const Candidate *best = nullptr;
  for (const Candidate &c : candidates) {
    if (!c.supported || (any_listed && !listed(c)))
      continue;
    if (best == nullptr || c.memory > best->memory)
      best = &c;
  }
  return best != nullptr ? best->ordinal : 0;
}

std::once_flag g_select_once;
int g_device = 0;

} // namespace

int selectHipDevice(const uint64_t *luids, size_t count) {
  std::call_once(g_select_once, [luids, count] {
    g_device = pickDevice(luids, count);
    if (hipdnn_ep::env_enabled("HIPDNN_EP_DEBUG")) {
      LOG(INFO) << "HIP device " << g_device << " selected from " << count
                << " listed device(s)";
    }
  });
  return g_device;
}

void useSelectedHipDevice() { (void)hipSetDevice(selectHipDevice()); }

std::string selectedHipDeviceArch() {
  hipDeviceProp_t prop{};
  if (hipGetDeviceProperties(&prop, selectHipDevice()) != hipSuccess) {
    LOG(WARNING) << "selectedHipDeviceArch: hipGetDeviceProperties failed; "
                    "defaulting to gfx1151";
    return "gfx1151";
  }
  std::string arch = archOf(prop);
  if (arch.empty()) {
    LOG(WARNING) << "selectedHipDeviceArch: gcnArchName empty; defaulting to "
                    "gfx1151";
    return "gfx1151";
  }
  return arch;
}
#else
int selectHipDevice(const uint64_t *, size_t) { return 0; }

void useSelectedHipDevice() {}

std::string selectedHipDeviceArch() { return "gfx1151"; }
#endif // HIPDNN_EP_LINK_HIP_HOST

} // namespace mlir_compilation::customop
