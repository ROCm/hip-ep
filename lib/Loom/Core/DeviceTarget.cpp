/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "DeviceTarget.h"

#if defined(HIP_LOOM_HIP_RUNTIME_LIB) && defined(HIP_LOOM_HSA_RUNTIME_LIB) &&  \
    !defined(_WIN32)
#define HIP_LOOM_DEVICE_QUERY_ROCR
#elif defined(HIP_LOOM_HIP_RUNTIME_LIB) && defined(_WIN32)
#define HIP_LOOM_DEVICE_QUERY_HIP
#endif

#if defined(HIP_LOOM_DEVICE_QUERY_ROCR)
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#elif defined(HIP_LOOM_DEVICE_QUERY_HIP)
#include "PackedComputeUnits.h"

#include <cstring>
#include <vector>
#endif

#if defined(HIP_LOOM_DEVICE_QUERY_ROCR) || defined(HIP_LOOM_DEVICE_QUERY_HIP)
#include "llvm/Support/DynamicLibrary.h"

#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#endif

namespace mlir::hip::loom {

#if defined(HIP_LOOM_DEVICE_QUERY_ROCR) || defined(HIP_LOOM_DEVICE_QUERY_HIP)
namespace {

/// Looks up |symbol| in |library|, reusing an already loaded copy.
void *loadSymbol(const char *library, const char *symbol) {
  std::string error;
  auto handle = llvm::sys::DynamicLibrary::getPermanentLibrary(library, &error);
  return handle.isValid() ? handle.getAddressOfSymbol(symbol) : nullptr;
}

template <typename Function>
Function *load(const char *library, const char *symbol) {
  return reinterpret_cast<Function *>(loadSymbol(library, symbol));
}

// HIP entry points used here return hipError_t; zero is hipSuccess.
using HipGetDevice = int(int *);
#if defined(HIP_LOOM_DEVICE_QUERY_ROCR)
using HipDeviceGetPciBusId = int(char *, int, int);

struct Hsa {
  decltype(hsa_init) *init;
  decltype(hsa_shut_down) *shutDown;
  decltype(hsa_iterate_agents) *iterateAgents;
  decltype(hsa_agent_get_info) *agentGetInfo;
};

struct AgentSearch {
  const Hsa *hsa;
  uint32_t domain, location;
  unsigned matches = 0;
  DeviceTarget found;
};

/// Matches a GPU agent by PCI domain and bus/device/function, as the runtime
/// does (PackedDeviceProfile.h), and reads its name and physical CU count.
hsa_status_t visitAgent(hsa_agent_t agent, void *data) {
  auto &search = *static_cast<AgentSearch *>(data);
  auto info = [&](auto key, void *value) {
    return search.hsa->agentGetInfo(agent, static_cast<hsa_agent_info_t>(key),
                                    value);
  };
  hsa_device_type_t type;
  hsa_status_t status = info(HSA_AGENT_INFO_DEVICE, &type);
  if (status != HSA_STATUS_SUCCESS || type != HSA_DEVICE_TYPE_GPU)
    return status;
  uint32_t domain = 0, location = 0;
  status = info(HSA_AMD_AGENT_INFO_DOMAIN, &domain);
  if (status != HSA_STATUS_SUCCESS)
    return status;
  status = info(HSA_AMD_AGENT_INFO_BDFID, &location);
  if (status != HSA_STATUS_SUCCESS || domain != search.domain ||
      location != search.location)
    return status;
  ++search.matches;
  char name[64] = {};
  status = info(HSA_AGENT_INFO_NAME, name);
  if (status != HSA_STATUS_SUCCESS)
    return status;
  uint32_t computeUnits = 0;
  status = info(HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT, &computeUnits);
  search.found = {name, computeUnits};
  return status;
}

llvm::Expected<DeviceTarget> queryDevice(int device) {
  auto pciBusId = load<HipDeviceGetPciBusId>(HIP_LOOM_HIP_RUNTIME_LIB,
                                             "hipDeviceGetPCIBusId");
  if (!pciBusId)
    return llvm::createStringError("HIP runtime unavailable");
  char address[32] = {};
  if (pciBusId(address, sizeof(address), device) != 0)
    return llvm::createStringError("HIP PCI address unavailable");
  unsigned domain, bus, slot, function;
  char trailing;
  if (std::sscanf(address, "%x:%x:%x.%x%c", &domain, &bus, &slot, &function,
                  &trailing) != 4 ||
      domain > 0xffff || bus > 0xff || slot > 0x1f || function > 7)
    return llvm::createStringError("invalid HIP PCI address %s", address);

  Hsa hsa{
      load<decltype(hsa_init)>(HIP_LOOM_HSA_RUNTIME_LIB, "hsa_init"),
      load<decltype(hsa_shut_down)>(HIP_LOOM_HSA_RUNTIME_LIB, "hsa_shut_down"),
      load<decltype(hsa_iterate_agents)>(HIP_LOOM_HSA_RUNTIME_LIB,
                                         "hsa_iterate_agents"),
      load<decltype(hsa_agent_get_info)>(HIP_LOOM_HSA_RUNTIME_LIB,
                                         "hsa_agent_get_info")};
  if (!hsa.init || !hsa.shutDown || !hsa.iterateAgents || !hsa.agentGetInfo)
    return llvm::createStringError("ROCr unavailable");
  if (hsa.init() != HSA_STATUS_SUCCESS)
    return llvm::createStringError("ROCr initialization failed");
  AgentSearch search{&hsa, domain, bus << 8 | slot << 3 | function};
  hsa_status_t query = hsa.iterateAgents(visitAgent, &search);
  // Release only our reference, including after a failed agent query.
  hsa_status_t release = hsa.shutDown();
  if (query != HSA_STATUS_SUCCESS || release != HSA_STATUS_SUCCESS)
    return llvm::createStringError("ROCr agent query failed");
  if (search.matches != 1)
    return llvm::createStringError("%u ROCr GPU agents match PCI %s",
                                   search.matches, address);
  if (search.found.processor.empty() || search.found.computeUnits <= 0)
    return llvm::createStringError("ROCr reported no processor or CU count");
  return search.found;
}
#else
using HipGetProcAddress = int(const char *, void **, int, uint64_t, void *);
using HipDeviceGetAttribute = int(int *, int, int);
using HipGetDeviceProperties = int(void *, int);

/// Reads the processor from HIP's device properties (gcnArchName) and the
/// physical CU count with the launcher's own query (PackedComputeUnits.h),
/// through the HIP runtime the process has loaded.
llvm::Expected<DeviceTarget> queryDevice(int device) {
  namespace hip_abi = ::hip::runtime::hip_abi;
  auto getProperties = load<HipGetDeviceProperties>(
      HIP_LOOM_HIP_RUNTIME_LIB, "hipGetDevicePropertiesR0600");
  auto getProcAddress =
      load<HipGetProcAddress>(HIP_LOOM_HIP_RUNTIME_LIB, "hipGetProcAddress");
  auto getAttribute = load<HipDeviceGetAttribute>(HIP_LOOM_HIP_RUNTIME_LIB,
                                                  "hipDeviceGetAttribute");
  if (!getProperties || !getProcAddress || !getAttribute)
    return llvm::createStringError("HIP runtime unavailable");
  // A buffer larger than hipDeviceProp_t in case a later HIP grows it.
  std::vector<char> properties(4 * hip_abi::kPropertiesSize);
  if (getProperties(properties.data(), device) != hip_abi::kSuccess)
    return llvm::createStringError("HIP device properties unavailable");
  const char *archName =
      properties.data() + hip_abi::kPropertiesGcnArchNameOffset;
  std::string processor(archName,
                        strnlen(archName, hip_abi::kPropertiesGcnArchNameSize));
  processor = processor.substr(0, processor.find(':'));
  uint32_t computeUnits = 0;
  if (const char *error = ::hip::runtime::readWindowsComputeUnits(
          {getProcAddress, getAttribute}, device, computeUnits))
    return llvm::createStringError(error);
  if (processor.empty())
    return llvm::createStringError("HIP reported no processor");
  return DeviceTarget{processor, computeUnits};
}
#endif

} // namespace

llvm::Expected<DeviceTarget> queryCurrentDevice() {
  auto getDevice = load<HipGetDevice>(HIP_LOOM_HIP_RUNTIME_LIB, "hipGetDevice");
  int device = 0;
  if (!getDevice || getDevice(&device) != 0)
    return llvm::createStringError("no current HIP device");
  // A device's processor and CU count cannot change while the process runs.
  struct Answer {
    DeviceTarget target;
    std::string error;
  };
  static std::mutex mutex;
  static std::map<int, Answer> cache;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = cache.find(device);
  if (it == cache.end()) {
    Answer answer;
    if (auto target = queryDevice(device))
      answer.target = std::move(*target);
    else
      answer.error = llvm::toString(target.takeError());
    it = cache.emplace(device, std::move(answer)).first;
  }
  if (!it->second.error.empty())
    return llvm::createStringError("GPU %d: %s", device,
                                   it->second.error.c_str());
  return it->second.target;
}

#else

llvm::Expected<DeviceTarget> queryCurrentDevice() {
  return llvm::createStringError(
      "this build cannot query the GPU for Loom (needs HIP and ROCr on Linux, "
      "or HIP on Windows)");
}

#endif

} // namespace mlir::hip::loom
