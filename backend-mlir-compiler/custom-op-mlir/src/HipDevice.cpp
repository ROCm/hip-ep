/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "HipDevice.h"
#include "HipDeviceSelection.h"

#ifdef HIPDNN_EP_LINK_HIP_HOST
#include "hip/device_memory_allocator.h"

#include "LlvmIrJit.h"
#include "hip/env.h"

#include <glog/logging.h>
#include <llvm/Support/FileSystem.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <optional>
#include <vector>
#endif

namespace mlir_compilation::customop {

#ifdef HIPDNN_EP_LINK_HIP_HOST
int allocateDeviceMemory(void **pointer, size_t bytes) {
  return hipdnn_ep::device_budget::allocate(pointer, bytes);
}

int freeDeviceMemory(void *pointer) {
  return hipdnn_ep::device_budget::free(pointer);
}

namespace {

std::string archOf(const hipDeviceProp_t &prop) {
  std::string arch = prop.gcnArchName;
  if (auto colon = arch.find(':'); colon != std::string::npos) {
    arch.resize(colon); // "gfx1100:sramecc+:xnack-" -> "gfx1100"
  }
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
    if (llvm::sys::fs::exists(path)) {
      return true;
    }
  }
  return false;
#else
  (void)arch;
  return true;
#endif
}

const std::vector<HipDeviceCandidate> &candidates() {
  static const std::vector<HipDeviceCandidate> result = [] {
    std::vector<HipDeviceCandidate> found;
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
      (void)hipGetLastError();
      return found;
    }
    for (int i = 0; i < count; ++i) {
      hipDeviceProp_t prop{};
      if (hipGetDeviceProperties(&prop, i) != hipSuccess) {
        (void)hipGetLastError();
        continue;
      }
      found.push_back({i, luidOf(prop), prop.totalGlobalMem,
                       hasCustomKernelLibrary(archOf(prop))});
    }
    return found;
  }();
  return result;
}

int autoDevice() {
  static const int device = pickHipDevice(candidates(), {}, {});
  return device;
}

std::mutex g_mutex;
std::optional<int> g_locked;
// Buffers allocated before the device is fixed stay on autoDevice(); a
// different device picked from a list afterwards only logs a warning, and an
// explicitly requested one is refused.
bool g_auto_used = false;

} // namespace

int selectHipDevice(const uint64_t *luids, size_t luid_count,
                    const int *ordinals, size_t ordinal_count) {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (luid_count == 0 && ordinal_count == 0) {
    if (g_locked) {
      return *g_locked;
    }
    g_auto_used = true;
    return autoDevice();
  }

  const std::vector<uint64_t> luid_list(luids, luids + luid_count);
  const std::vector<int> ordinal_list(ordinals, ordinals + ordinal_count);
  if (!g_locked) {
    g_locked = pickHipDevice(candidates(), luid_list, ordinal_list);
    if (g_auto_used && *g_locked != autoDevice()) {
      LOG(WARNING) << "HIP device " << *g_locked << " selected, but HIP device "
                   << autoDevice() << " was already used before the selection";
    }
    if (hipdnn_ep::env_enabled("HIPDNN_EP_DEBUG")) {
      LOG(INFO) << "HIP device " << *g_locked << " selected from "
                << luid_count + ordinal_count << " listed device(s)";
    }
    return *g_locked;
  }

  const auto locked = std::find_if(
      candidates().begin(), candidates().end(),
      [](const HipDeviceCandidate &c) { return c.ordinal == *g_locked; });
  if (locked != candidates().end() &&
      !isListedHipDevice(*locked, luid_list, ordinal_list)) {
    LOG(WARNING) << "The EP already runs on HIP device " << *g_locked
                 << " in this process; the listed devices are ignored";
  }
  return *g_locked;
}

int requireHipDevice(int ordinal, int *locked) {
  std::lock_guard<std::mutex> lock(g_mutex);
  const int in_use = g_locked ? *g_locked : (g_auto_used ? autoDevice() : -1);
  const HipDeviceRequest result =
      checkRequestedHipDevice(candidates(), in_use, ordinal);
  if (result == HipDeviceRequest::Ok && !g_locked) {
    g_locked = ordinal;
    if (hipdnn_ep::env_enabled("HIPDNN_EP_DEBUG")) {
      LOG(INFO) << "HIP device " << ordinal << " requested by device_id";
    }
  }
  if (locked != nullptr) {
    *locked = g_locked ? *g_locked : in_use;
  }
  return static_cast<int>(result);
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
int selectHipDevice(const uint64_t *, size_t, const int *, size_t) { return 0; }

int requireHipDevice(int, int *locked) {
  if (locked != nullptr) {
    *locked = -1;
  }
  return static_cast<int>(HipDeviceRequest::Invalid);
}

void useSelectedHipDevice() {}

std::string selectedHipDeviceArch() { return "gfx1151"; }
#endif // HIPDNN_EP_LINK_HIP_HOST

} // namespace mlir_compilation::customop
