/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_RUNTIME_PACKEDDEVICEPROFILE_H
#define HIP_RUNTIME_PACKEDDEVICEPROFILE_H

#include <hip/hip_runtime_api.h>
#ifdef _WIN32
#include "PackedComputeUnits.h"

#include <cstddef>
#else
#include <hsa/hsa_ext_amd.h>
#endif

#include <cstdint>
#include <cstdio>

namespace hip::runtime {
/// The physical compute-unit count and PCI address of a HIP device, read from
/// ROCr on Linux and from HIP on Windows (PackedComputeUnits.h).
/// Ahead-of-time packed-matmul images record the count they were compiled for;
/// the runtime refuses a device that differs.
struct PackedDeviceProfile {
  uint32_t computeUnits = 0;
  char pciAddress[32] = {};
  const char *error = nullptr;

  void reportError(int device) const {
    std::fprintf(stderr, "HIP-EP packed matmul: device %d (PCI %s): %s\n",
                 device, pciAddress[0] ? pciAddress : "unavailable", error);
  }
};

#ifdef _WIN32
// The HIP ABI PackedComputeUnits.h relies on without including HIP's headers.
static_assert(hip_abi::kSuccess == hipSuccess);
static_assert(hip_abi::kAttributeMultiprocessorCount ==
              hipDeviceAttributeMultiprocessorCount);
static_assert(hip_abi::kDevResourceTypeSm == hipDevResourceTypeSm);
static_assert(hip_abi::kAffinityGranularityCU ==
              hipExtExecAffinityTypeGranularityCU);
static_assert(hip_abi::kAffinityGranularityWGP ==
              hipExtExecAffinityTypeGranularityWGP);
static_assert(hip_abi::kProcAddressDefault == HIP_GET_PROC_ADDRESS_DEFAULT);
static_assert(hip_abi::kDevResourceTypeOffset ==
              offsetof(hipDevResource, type));
static_assert(hip_abi::kDevResourceSmCountOffset ==
              offsetof(hipDevResource, sm) +
                  offsetof(hipDevSmResource, smCount));
static_assert(hip_abi::kDevResourceSize == sizeof(hipDevResource));
static_assert(hip_abi::kPropertiesGcnArchNameOffset ==
              offsetof(hipDeviceProp_t, gcnArchName));
static_assert(hip_abi::kPropertiesGcnArchNameSize ==
              sizeof(hipDeviceProp_t::gcnArchName));
static_assert(hip_abi::kPropertiesSize == sizeof(hipDeviceProp_t));
#else
namespace detail {
struct AgentMatch {
  uint32_t domain, location;
  unsigned matches = 0;
  uint32_t computeUnits = 0;
};

inline hsa_status_t visitAgent(hsa_agent_t agent, void *data) {
  auto &match = *static_cast<AgentMatch *>(data);
  hsa_device_type_t type;
  hsa_status_t status = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (status != HSA_STATUS_SUCCESS || type != HSA_DEVICE_TYPE_GPU)
    return status;
  auto read = [&](hsa_amd_agent_info_t key, uint32_t &value) {
    return hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(key),
                              &value);
  };
  uint32_t domain, location;
  status = read(HSA_AMD_AGENT_INFO_DOMAIN, domain);
  if (status != HSA_STATUS_SUCCESS)
    return status;
  status = read(HSA_AMD_AGENT_INFO_BDFID, location);
  if (status != HSA_STATUS_SUCCESS || domain != match.domain ||
      location != match.location)
    return status;
  ++match.matches;
  return read(HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT, match.computeUnits);
}
inline const char *readPhysicalComputeUnits(int device,
                                            PackedDeviceProfile &profile) {
  if (hipDeviceGetPCIBusId(profile.pciAddress, sizeof(profile.pciAddress),
                           device) != hipSuccess) {
    profile.pciAddress[0] = '\0';
    return "HIP PCI address unavailable";
  }
  unsigned domain, bus, slot, function;
  char trailing;
  if (std::sscanf(profile.pciAddress, "%x:%x:%x.%x%c", &domain, &bus, &slot,
                  &function, &trailing) != 4 ||
      domain > 0xffff || bus > 0xff || slot > 0x1f || function > 7)
    return "invalid HIP PCI address";

  if (hsa_init() != HSA_STATUS_SUCCESS)
    return "ROCr initialization failed";
  AgentMatch match{domain, bus << 8 | slot << 3 | function};
  const auto query = hsa_iterate_agents(visitAgent, &match);
  // Release only our reference, including after a failed agent query.
  const auto release = hsa_shut_down();
  if (query != HSA_STATUS_SUCCESS)
    return "ROCr agent query failed";
  if (release != HSA_STATUS_SUCCESS)
    return "ROCr shutdown failed";
  if (match.matches == 0)
    return "no matching ROCr GPU agent";
  if (match.matches != 1)
    return "multiple matching ROCr GPU agents";
  if (!match.computeUnits)
    return "ROCr GPU reported zero compute units";
  profile.computeUnits = match.computeUnits;
  return nullptr;
}
} // namespace detail
#endif

/// HIP may count WGPs rather than physical CUs. On Linux, match by PCI address
/// and accept only one GPU agent. A failed query never supplies a usable count.
inline PackedDeviceProfile queryPackedDeviceProfile(int device) {
  PackedDeviceProfile profile;
#ifdef _WIN32
  if (hipDeviceGetPCIBusId(profile.pciAddress, sizeof(profile.pciAddress),
                           device) != hipSuccess)
    profile.pciAddress[0] = '\0';
  const HipComputeUnitQueries hip{
      [](const char *symbol, void **function, int hipVersion, uint64_t flags,
         void *status) {
        return static_cast<int>(hipGetProcAddress(
            symbol, function, hipVersion, flags,
            static_cast<hipDriverProcAddressQueryResult *>(status)));
      },
      [](int *value, int attribute, int device) {
        return static_cast<int>(hipDeviceGetAttribute(
            value, static_cast<hipDeviceAttribute_t>(attribute), device));
      }};
  profile.error = readWindowsComputeUnits(hip, device, profile.computeUnits);
#else
  profile.error = detail::readPhysicalComputeUnits(device, profile);
#endif
  return profile;
}
} // namespace hip::runtime
#endif // HIP_RUNTIME_PACKEDDEVICEPROFILE_H
