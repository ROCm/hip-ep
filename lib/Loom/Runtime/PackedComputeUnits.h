/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_RUNTIME_PACKEDCOMPUTEUNITS_H
#define HIP_RUNTIME_PACKEDCOMPUTEUNITS_H

#include <hip/hip_version.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hip::runtime {
/// The physical compute-unit query for HIP on Windows, which has no ROCr. The
/// launcher (PackedDeviceProfile.h) and the compiler (Core/DeviceTarget.cpp)
/// both call readWindowsComputeUnits, so an image records the count the
/// launcher later checks. It needs no HIP header but hip_version.h, because
/// MSVC, which builds the compiler, cannot parse hip_runtime_api.h; the HIP
/// ABI values below are checked against HIP's headers in
/// PackedDeviceProfile.h.
namespace hip_abi {
constexpr int kSuccess = 0;                       // hipSuccess
constexpr int kAttributeMultiprocessorCount = 63; // hipDeviceAttribute_t
constexpr int kDevResourceTypeSm = 1;             // hipDevResourceType
constexpr int kAffinityGranularityCU = 0x1000;    // hipExecAffinityType
constexpr int kAffinityGranularityWGP = 0x1001;   // hipExecAffinityType
constexpr uint64_t kProcAddressDefault = 0;      // HIP_GET_PROC_ADDRESS_DEFAULT
constexpr size_t kDevResourceTypeOffset = 0;     // hipDevResource::type
constexpr size_t kDevResourceSmCountOffset = 96; // hipDevResource::sm.smCount
constexpr size_t kDevResourceSize = 144;         // sizeof(hipDevResource)
constexpr size_t kPropertiesGcnArchNameOffset = 1160; // hipDeviceProp_t (R0600)
constexpr size_t kPropertiesGcnArchNameSize = 256;
constexpr size_t kPropertiesSize = 1472; // sizeof(hipDeviceProp_t)
} // namespace hip_abi

/// readWindowsComputeUnits's answer for a HIP runtime that cannot report
/// physical compute units at all, as opposed to a device query that failed.
constexpr const char *kNoComputeUnitQuery =
    "this HIP runtime cannot report physical compute units (it lacks "
    "hipDeviceGetDevResource or hipDeviceGetExecAffinitySupport)";

/// The HIP entry points the query calls, with plain types: the launcher passes
/// wrappers of HIP's own functions, the compiler the ones it loads from the
/// HIP runtime library the process uses.
struct HipComputeUnitQueries {
  // hipGetProcAddress; |status| is a hipDriverProcAddressQueryResult *.
  int (*getProcAddress)(const char *symbol, void **function, int hipVersion,
                        uint64_t flags, void *status);
  // hipDeviceGetAttribute; |attribute| is a hipDeviceAttribute_t.
  int (*deviceGetAttribute)(int *value, int attribute, int device);
};

/// HIP on Windows counts WGPs (two CUs each) in its multiprocessor attributes,
/// hipDeviceAttributePhysicalMultiProcessorCount included, unless
/// GPU_ENABLE_WGP_MODE=0. hipDeviceGetDevResource's SM count is the physical
/// CU count in either mode; it is accepted only when it equals the
/// multiprocessor count scaled by the CU-mask granularity HIP reports. The
/// two entry points are looked up at run time, so a HIP runtime without them
/// (the display driver's HIP 7.0) still loads and gives no count.
inline const char *readWindowsComputeUnits(const HipComputeUnitQueries &hip,
                                           int device, uint32_t &computeUnits) {
  constexpr int kHipVersion = HIP_VERSION_MAJOR * 100 + HIP_VERSION_MINOR;
  void *getResource = nullptr;
  void *getGranularity = nullptr;
  if (hip.getProcAddress("hipDeviceGetDevResource", &getResource, kHipVersion,
                         hip_abi::kProcAddressDefault,
                         nullptr) != hip_abi::kSuccess ||
      !getResource ||
      hip.getProcAddress("hipDeviceGetExecAffinitySupport", &getGranularity,
                         kHipVersion, hip_abi::kProcAddressDefault,
                         nullptr) != hip_abi::kSuccess ||
      !getGranularity)
    return kNoComputeUnitQuery;

  // hipDeviceGetDevResource(device, &resource, hipDevResourceTypeSm), into a
  // buffer larger than hipDevResource in case a later HIP grows it.
  using GetDevResource = int (*)(int, void *, int);
  alignas(8) unsigned char resource[4 * hip_abi::kDevResourceSize] = {};
  if (reinterpret_cast<GetDevResource>(getResource)(
          device, resource, hip_abi::kDevResourceTypeSm) != hip_abi::kSuccess)
    return "HIP reported no compute-unit resource";
  int type = 0;
  uint32_t smCount = 0;
  std::memcpy(&type, resource + hip_abi::kDevResourceTypeOffset, sizeof(type));
  std::memcpy(&smCount, resource + hip_abi::kDevResourceSmCountOffset,
              sizeof(smCount));
  if (type != hip_abi::kDevResourceTypeSm || smCount == 0)
    return "HIP reported no compute-unit resource";

  // hipDeviceGetExecAffinitySupport(&supported, granularity, device).
  using GetExecAffinitySupport = int (*)(int *, int, int);
  auto granularity = reinterpret_cast<GetExecAffinitySupport>(getGranularity);
  int perCu = 0;
  int perWgp = 0;
  if (granularity(&perCu, hip_abi::kAffinityGranularityCU, device) !=
          hip_abi::kSuccess ||
      granularity(&perWgp, hip_abi::kAffinityGranularityWGP, device) !=
          hip_abi::kSuccess ||
      perCu == perWgp)
    return "HIP reported no single CU-mask granularity";

  int multiprocessors = 0;
  if (hip.deviceGetAttribute(&multiprocessors,
                             hip_abi::kAttributeMultiprocessorCount,
                             device) != hip_abi::kSuccess ||
      multiprocessors <= 0)
    return "HIP multiprocessor count unavailable";
  const uint32_t scaled =
      static_cast<uint32_t>(multiprocessors) * (perWgp ? 2u : 1u);
  if (scaled != smCount)
    return "HIP's compute-unit resource and multiprocessor count disagree";
  computeUnits = smCount;
  return nullptr;
}
} // namespace hip::runtime
#endif // HIP_RUNTIME_PACKEDCOMPUTEUNITS_H
