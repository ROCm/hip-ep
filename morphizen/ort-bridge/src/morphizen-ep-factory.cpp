/*
 * Copyright (C) 2023 - 2025 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "morphizen/morphizen.hpp"

#include "./morphizen-ep-factory.hpp"
#include "./morphizen-ep.hpp"
#include "./ort-api-version.hpp"
#include "morphizen-utils/morphizen-utils.hpp"
#include "morphizen-utils/morphizen_plugin.hpp"
#include "morphizen/onnxruntime_morphizen_ep.hpp"
#include <glog/logging.h>
#include <google/protobuf/message_lite.h>
#include <google/protobuf/util/json_util.h>

#if defined(MORPHIZEN_ENABLE_HIP_GPU_ALLOCATOR) &&                             \
    MORPHIZEN_ENABLE_HIP_GPU_ALLOCATOR
#include "./morphizen-hip-gpu-allocator.hpp"
#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <string>
#include <vector>
#endif

DEF_ENV_PARAM(MORPHIZEN_DEBUG_MORPHIZEN_EP_FACTORY, "0")
//  Why MORPHIZEN_EP_ENABLE_CPU_DEVICE is Required
//
//  The Morphizen Execution Provider runs on **AMD GPU hardware** in
//  production via the hipMalloc-based OrtAllocator + hipMemcpy DataTransfer
//  registered by this factory. Only debug / unit-test builds that need the
//  EP to load on machines without a usable AMD GPU should opt into the
//  legacy "CPU device" mode by setting MORPHIZEN_EP_ENABLE_CPU_DEVICE=1.
//
// **Production Mode (default, ENV=0):**
// - Morphizen EP only accepts **AMD GPU** devices (vendor_id 0x1002 ==
// OrtDevice::VendorIds::AMD)
// - Rejects CPU/NPU devices
// - Returns zero EP devices if no AMD GPU is present
//
// **Debug / Test Mode (ENV=1):**
// - Morphizen EP accepts **CPU devices** instead
// - Allows MLIR pass execution and session creation on machines without a
//   usable AMD GPU; no GPU allocator / DataTransfer is registered, so any
//   model I/O stays in host RAM and the EP runtime does the copy itself
//   (the pre-2026-04 behavior)
DEF_ENV_PARAM(MORPHIZEN_EP_ENABLE_CPU_DEVICE, "0")
#define MY_LOG(n)                                                              \
  LOG_IF(INFO, ENV_PARAM(MORPHIZEN_DEBUG_MORPHIZEN_EP_FACTORY) >= n)
namespace morphizen {

MorphiZenEpFactory::MorphiZenEpFactory(const char *ep_name, ApiPtrs apis,
                                       const OrtLogger &default_logger)
    : OrtEpFactory{}, // Ensure optional functions are default initialized to
                      // nullptr
      ApiPtrs(apis), default_logger_{default_logger}, ep_name_{ep_name},
      ep_metadata_{nullptr, apis.ort_api.ReleaseKeyValuePairs},
      ep_options_{nullptr, apis.ort_api.ReleaseKeyValuePairs} {
  ort_version_supported = NegotiatedOrtApiVersion();
  GetName = GetNameImpl;
  GetVendor = GetVendorImpl;
  GetVendorId = GetVendorIdImpl;
  GetVersion = GetVersionImpl;
  GetSupportedDevices = GetSupportedDevicesImpl;
  CreateEp = CreateEpImpl;
  ReleaseEp = ReleaseEpImpl;
  ValidateCompiledModelCompatibilityInfo =
      ValidateCompiledModelCompatibilityInfoImpl;
  CreateAllocator = CreateAllocatorImpl;
  ReleaseAllocator = ReleaseAllocatorImpl;
  CreateDataTransfer = CreateDataTransferImpl;
  IsStreamAware = IsStreamAwareImpl;
  CreateSyncStreamForDevice = CreateSyncStreamForDeviceImpl;
  GetNumCustomOpDomains = GetNumCustomOpDomainsImpl;
  GetCustomOpDomains = GetCustomOpDomainsImpl;

  // Populate custom_op_domains_ once here so its lifetime is tied to this
  // factory instance instead of the process.
  CollectCustomOpDomains(custom_op_domains_);

  morphizen::add_cleanup_function("protobuf shutdown", []() {
#ifdef _WIN32
    google::protobuf::ShutdownProtobufLibrary();
#endif
  });
}

MorphiZenEpFactory::~MorphiZenEpFactory() {
#if defined(MORPHIZEN_ENABLE_HIP_GPU_ALLOCATOR) &&                             \
    MORPHIZEN_ENABLE_HIP_GPU_ALLOCATOR
  for (OrtHardwareDevice *device : runtime_discovered_gpu_devices_) {
    ort_api.GetEpApi()->ReleaseHardwareDevice(device);
  }
  runtime_discovered_gpu_devices_.clear();
#endif
}

const char *ORT_API_CALL
MorphiZenEpFactory::GetNameImpl(const OrtEpFactory *this_ptr) noexcept {
  const auto *factory = static_cast<const MorphiZenEpFactory *>(this_ptr);
  return factory->ep_name_.c_str();
}

const char *ORT_API_CALL
MorphiZenEpFactory::GetVendorImpl(const OrtEpFactory *this_ptr) noexcept {
  const auto *factory = static_cast<const MorphiZenEpFactory *>(this_ptr);
  return factory->vendor_.c_str();
}
uint32_t ORT_API_CALL
MorphiZenEpFactory::GetVendorIdImpl(const OrtEpFactory *this_ptr) noexcept {
  const auto *factory = static_cast<const MorphiZenEpFactory *>(this_ptr);
  return factory->vendor_id_;
}
const char *ORT_API_CALL
MorphiZenEpFactory::GetVersionImpl(const OrtEpFactory *this_ptr) noexcept {
  const auto *factory = static_cast<const MorphiZenEpFactory *>(this_ptr);
  return factory->ep_version_.c_str();
}

namespace {

#if defined(MORPHIZEN_ENABLE_HIP_GPU_ALLOCATOR) &&                             \
    MORPHIZEN_ENABLE_HIP_GPU_ALLOCATOR
// ORT's Linux device discovery only walks /sys/class/drm and /sys/bus/pci.
// Under WSL the GPU is projected through /dev/dxg and appears in neither, so no
// AMD OrtHardwareDevice ever reaches GetSupportedDevices. Synthesize one per
// HIP device, the runtime being authoritative for what this EP can drive.
// Leaves the cache empty (with an OK status) when HIP sees no usable device.
OrtStatus *GetOrCreateRuntimeGpuDevices(MorphiZenEpFactory *factory) {
  if (!factory->runtime_discovered_gpu_devices_.empty()) {
    return nullptr;
  }

  int device_count = 0;
  if (hipGetDeviceCount(&device_count) != hipSuccess || device_count <= 0) {
    // Clear the sticky error so later unrelated HIP calls are not poisoned.
    (void)hipGetLastError();
    return nullptr;
  }

  for (int hip_device_id = 0; hip_device_id < device_count; ++hip_device_id) {
    hipDeviceProp_t props{};
    if (hipGetDeviceProperties(&props, hip_device_id) != hipSuccess) {
      (void)hipGetLastError();
      continue;
    }

    // The sysfs path above filters on OrtHardwareDeviceType_GPU and vendor
    // 0x1002; apply the equivalent test here. hipDeviceProp_t carries no PCI
    // vendor id, but a HIP build targeting a non-AMD backend reports a non-gfx
    // architecture, which this EP could not generate code for anyway.
    if (std::strncmp(props.gcnArchName, "gfx", 3) != 0) {
      continue;
    }

    // No pci_bus_id metadata: under WSL hipDeviceGetPCIBusId reports the
    // host-side address, which is invisible from inside the guest and so
    // cannot be correlated with anything ORT enumerates there.
    OrtKeyValuePairs *metadata = nullptr;
    factory->ort_api.CreateKeyValuePairs(&metadata);
    factory->ort_api.AddKeyValuePair(metadata, "hip_runtime_discovered", "1");
    factory->ort_api.AddKeyValuePair(metadata, "hip_device_id",
                                     std::to_string(hip_device_id).c_str());
    factory->ort_api.AddKeyValuePair(metadata, "Discrete",
                                     props.integrated == 0 ? "1" : "0");
    factory->ort_api.AddKeyValuePair(metadata, "gcn_arch_name",
                                     props.gcnArchName);

    OrtHardwareDevice *device = nullptr;
    auto *status = factory->ort_api.GetEpApi()->CreateHardwareDevice(
        OrtHardwareDeviceType_GPU, factory->vendor_id_, /*device_id*/ 0,
        factory->vendor_.c_str(), metadata, &device);
    factory->ort_api.ReleaseKeyValuePairs(metadata);
    if (status != nullptr) {
      return status;
    }

    factory->runtime_discovered_gpu_devices_.push_back(device);
  }

  return nullptr;
}
#endif

} // namespace

OrtStatus *ORT_API_CALL MorphiZenEpFactory::GetSupportedDevicesImpl(
    OrtEpFactory *this_ptr, const OrtHardwareDevice *const *devices,
    size_t num_devices, OrtEpDevice **ep_devices, size_t max_ep_devices,
    size_t *p_num_ep_devices) noexcept {
  size_t &num_ep_devices = *p_num_ep_devices;
  auto *factory = static_cast<MorphiZenEpFactory *>(this_ptr);

  // ORT plugin EP V2 requires every OrtEpDevice registered by a single
  // factory to share the same OrtDeviceMemoryInfo. We therefore pick a single
  // device "mode" up-front: production = AMD GPU, debug = CPU. See the
  // MORPHIZEN_EP_ENABLE_CPU_DEVICE comment near the top of this file.
  const bool cpu_debug_mode = ENV_PARAM(MORPHIZEN_EP_ENABLE_CPU_DEVICE) != 0;

  auto register_device =
      [&](const OrtHardwareDevice *hardware_device) -> OrtStatus * {
    // these can be returned as nullptr if you have nothing to add.
    OrtKeyValuePairs *ep_metadata = nullptr;
    OrtKeyValuePairs *ep_options = nullptr;
    factory->ort_api.CreateKeyValuePairs(&ep_metadata);
    factory->ort_api.CreateKeyValuePairs(&ep_options);
    factory->ep_metadata_ =
        std::unique_ptr<OrtKeyValuePairs, void (*)(OrtKeyValuePairs *)>(
            ep_metadata, factory->ort_api.ReleaseKeyValuePairs);
    factory->ep_options_ =
        std::unique_ptr<OrtKeyValuePairs, void (*)(OrtKeyValuePairs *)>(
            ep_options, factory->ort_api.ReleaseKeyValuePairs);
#if MORPHIZEN_ENABLE_HIP_GPU_ALLOCATOR
    if (!cpu_debug_mode)
      factory->ort_api.AddKeyValuePair(ep_metadata, "genai.model_budget",
                                       "true");
#endif
    // OrtEpDevice copies ep_metadata and ep_options.
    OrtEpDevice *registered_ep_device = nullptr;
    auto *status = factory->ort_api.GetEpApi()->CreateEpDevice(
        factory, hardware_device, ep_metadata, ep_options,
        &registered_ep_device);
    if (status != nullptr) {
      return status;
    }
    ep_devices[num_ep_devices++] = registered_ep_device;

#if defined(MORPHIZEN_ENABLE_HIP_GPU_ALLOCATOR) &&                             \
    MORPHIZEN_ENABLE_HIP_GPU_ALLOCATOR
    // For AMD GPU devices, also register the OrtMemoryInfo entries that
    // describe where our allocator places tensors. ORT will later look these
    // up by OrtMemoryInfo and call CreateAllocator/CreateDataTransfer.
    if (!cpu_debug_mode) {
      const OrtEpApi *ep_api_ptr = factory->ort_api.GetEpApi();

      // Lazily create the two OrtMemoryInfo instances on first use; reuse
      // them across subsequent factory invocations.
      if (!factory->gpu_memory_info_) {
        OrtMemoryInfo *raw = nullptr;
        auto *st = factory->ort_api.CreateMemoryInfo_V2(
            "MorphiZen", OrtMemoryInfoDeviceType_GPU,
            /*vendor*/ factory->vendor_id_,
            /*device_id*/ 0, OrtDeviceMemoryType_DEFAULT,
            /*alignment*/ 0, OrtAllocatorType::OrtDeviceAllocator, &raw);
        if (st != nullptr) {
          return st;
        }
        factory->gpu_memory_info_ = MorphiZenEpFactory::MemoryInfoPtr(
            raw, factory->ort_api.ReleaseMemoryInfo);
      }
      if (!factory->gpu_host_accessible_memory_info_) {
        OrtMemoryInfo *raw = nullptr;
        auto *st = factory->ort_api.CreateMemoryInfo_V2(
            "MorphiZen host accessible", OrtMemoryInfoDeviceType_GPU,
            /*vendor*/ factory->vendor_id_,
            /*device_id*/ 0, OrtDeviceMemoryType_HOST_ACCESSIBLE,
            /*alignment*/ 0, OrtAllocatorType::OrtDeviceAllocator, &raw);
        if (st != nullptr) {
          return st;
        }
        factory->gpu_host_accessible_memory_info_ =
            MorphiZenEpFactory::MemoryInfoPtr(
                raw, factory->ort_api.ReleaseMemoryInfo);
      }

      if (auto *st = ep_api_ptr->EpDevice_AddAllocatorInfo(
              registered_ep_device, factory->gpu_memory_info_.get())) {
        return st;
      }
      if (auto *st = ep_api_ptr->EpDevice_AddAllocatorInfo(
              registered_ep_device,
              factory->gpu_host_accessible_memory_info_.get())) {
        return st;
      }
    }
#endif
    return nullptr;
  };

  for (size_t i = 0; i < num_devices && num_ep_devices < max_ep_devices; ++i) {
    // C API
    const OrtHardwareDevice *hardware_device = devices[i];
    const std::uint32_t vendor_id =
        factory->ort_api.HardwareDevice_VendorId(hardware_device);
    const OrtHardwareDeviceType device_type =
        factory->ort_api.HardwareDevice_Type(hardware_device);

    if (cpu_debug_mode) {
      // Debug mode: pretend to support CPU EP so unit tests can load the EP
      // on machines without a usable AMD GPU.
      if (device_type != OrtHardwareDeviceType_CPU) {
        continue;
      }
    } else {
      // Production: only accept AMD GPU devices (PCI vendor 0x1002 ==
      // OrtDevice::VendorIds::AMD).
      if (device_type != OrtHardwareDeviceType_GPU ||
          vendor_id != factory->vendor_id_) {
        continue;
      }
    }

    if (auto *status = register_device(hardware_device); status != nullptr) {
      return status;
    }
  }

#if defined(MORPHIZEN_ENABLE_HIP_GPU_ALLOCATOR) &&                             \
    MORPHIZEN_ENABLE_HIP_GPU_ALLOCATOR
  // Platform discovery misses GPU-PV style setups such as WSL, where the GPU is
  // reachable only via /dev/dxg. Ask the HIP runtime directly before giving up,
  // otherwise the EP would be silently unusable there. Only an empty result can
  // trigger this: the HIP ordinals carry no identity that could be matched
  // against what platform discovery already reported.
  if (!cpu_debug_mode && num_ep_devices == 0) {
    if (auto *status = GetOrCreateRuntimeGpuDevices(factory);
        status != nullptr) {
      return status;
    }
    if (!factory->runtime_discovered_gpu_devices_.empty()) {
      MY_LOG(1) << "No AMD GPU reported by ORT device discovery; using the "
                   "HIP runtime as the device source for "
                << factory->runtime_discovered_gpu_devices_.size()
                << " device(s).";
    }
    for (const OrtHardwareDevice *runtime_device :
         factory->runtime_discovered_gpu_devices_) {
      if (num_ep_devices >= max_ep_devices) {
        break;
      }
      if (auto *status = register_device(runtime_device); status != nullptr) {
        return status;
      }
    }
  }
#endif

  return nullptr;
}

OrtStatus *ORT_API_CALL MorphiZenEpFactory::CreateEpImpl(
    OrtEpFactory *this_ptr,
    _In_reads_(num_devices) const OrtHardwareDevice *const *devices,
    _In_reads_(num_devices) const OrtKeyValuePairs *const *ep_metadata,
    _In_ size_t num_devices, _In_ const OrtSessionOptions *session_options,
    _In_ const OrtLogger *logger, _Out_ OrtEp **ep) noexcept {
  MY_LOG(1) << "CreateEpImpl: num_devices=" << num_devices;
  auto *factory = static_cast<MorphiZenEpFactory *>(this_ptr);
  *ep = nullptr;

  // MorphiZen runs on one HIP device per process: the provider option
  // device_id (a HIP ordinal) when set, else one chosen among the selected
  // devices by their LUIDs, or by their HIP ordinals for the devices
  // GetOrCreateRuntimeGpuDevices synthesizes. Any num_devices is accepted,
  // including a parent EP (e.g. the AMD GPU umbrella) that forwards no
  // selection.
#if defined(MORPHIZEN_ENABLE_HIP_GPU_ALLOCATOR) &&                             \
    MORPHIZEN_ENABLE_HIP_GPU_ALLOCATOR
  std::string name_lower = factory->ep_name_;
  std::transform(name_lower.begin(), name_lower.end(), name_lower.begin(),
                 ::tolower);
  const std::string device_id_key = "ep." + name_lower + ".device_id";
  int has_device_id = 0;
  if (OrtStatus *st = factory->ort_api.HasSessionConfigEntry(
          session_options, device_id_key.c_str(), &has_device_id)) {
    return st;
  }
  if (has_device_id != 0) {
    size_t size = 0;
    if (OrtStatus *st = factory->ort_api.GetSessionConfigEntry(
            session_options, device_id_key.c_str(), nullptr, &size)) {
      return st;
    }
    std::string value(size, '\0');
    if (OrtStatus *st = factory->ort_api.GetSessionConfigEntry(
            session_options, device_id_key.c_str(), value.data(), &size)) {
      return st;
    }
    value.resize(std::strlen(value.c_str()));
    char *end = nullptr;
    const long ordinal = std::strtol(value.c_str(), &end, 10);
    if (value.empty() || *end != '\0' || ordinal < INT_MIN ||
        ordinal > INT_MAX) {
      return factory->ort_api.CreateStatus(
          ORT_INVALID_ARGUMENT,
          ("device_id '" + value + "' is not a HIP device ordinal").c_str());
    }
    int locked = -1;
    const int result = RequireHipDevice(static_cast<int>(ordinal), &locked);
    if (result == 1) {
      return factory->ort_api.CreateStatus(
          ORT_INVALID_ARGUMENT,
          ("device_id " + value + ": no such HIP device").c_str());
    }
    if (result == 2) {
      return factory->ort_api.CreateStatus(
          ORT_INVALID_ARGUMENT,
          ("device_id " + value + ": this process already runs on HIP device " +
           std::to_string(locked) + "; the EP uses one HIP device per process")
              .c_str());
    }
    if (result == -1) {
      return factory->ort_api.CreateStatus(
          ORT_NOT_IMPLEMENTED,
          "device_id is not supported: the host registers no hip_device "
          "plugin");
    }
    if (result != 0) {
      return factory->ort_api.CreateStatus(
          ORT_FAIL, ("device_id " + value + ": HIP device request failed (" +
                     std::to_string(result) + ")")
                        .c_str());
    }
    MY_LOG(1) << "CreateEpImpl: device_id " << value << " -> HIP device "
              << locked;
  } else {
    std::vector<uint64_t> luids;
    std::vector<int> ordinals;
    for (size_t i = 0; devices != nullptr && i < num_devices; ++i) {
      if (devices[i] == nullptr) {
        continue;
      }
      const OrtKeyValuePairs *metadata =
          factory->ort_api.HardwareDevice_Metadata(devices[i]);
      if (const char *luid = factory->ort_api.GetKeyValue(metadata, "LUID")) {
        luids.push_back(std::strtoull(luid, nullptr, 10));
      } else if (const char *ordinal =
                     factory->ort_api.GetKeyValue(metadata, "hip_device_id")) {
        ordinals.push_back(std::atoi(ordinal));
      }
    }
    const int hip_device = SelectHipDevice(luids.data(), luids.size(),
                                           ordinals.data(), ordinals.size());
    MY_LOG(1) << "CreateEpImpl: " << luids.size() << " LUID(s), "
              << ordinals.size() << " HIP ordinal(s) -> HIP device "
              << hip_device;
  }
#else
  (void)devices;
#endif

  // Create the execution provider
  factory->throw_if_error(factory->ort_api.Logger_LogMessage(
      logger, OrtLoggingLevel::ORT_LOGGING_LEVEL_INFO, "Creating MorphiZen EP",
      ORT_FILE, __LINE__, __FUNCTION__));

  // use properties from the device and ep_metadata if needed
  // const OrtHardwareDevice* device = devices[0];
  // const OrtKeyValuePairs* ep_metadata = ep_metadata[0];

  try {
    *ep = new MorphiZenEP(*factory, factory->ep_name_, ep_metadata,
                          *session_options, *logger);
    return nullptr;
  } catch (const std::invalid_argument &e) {
    return factory->ort_api.CreateStatus(ORT_INVALID_ARGUMENT, e.what());
  } catch (const std::exception &e) {
    return factory->ort_api.CreateStatus(ORT_FAIL, e.what());
  }
}
void ORT_API_CALL MorphiZenEpFactory::ReleaseEpImpl(OrtEpFactory * /*this_ptr*/,
                                                    OrtEp *ep) noexcept {
  MorphiZenEP *morphizen_ep = static_cast<MorphiZenEP *>(ep);
  delete morphizen_ep;
}

OrtStatus *ORT_API_CALL
MorphiZenEpFactory::ValidateCompiledModelCompatibilityInfoImpl(
    OrtEpFactory *this_ptr,
    _In_reads_(num_devices) const OrtHardwareDevice *const *devices,
    _In_ size_t num_devices, _In_ const char *compatibility_info,
    _Out_ OrtCompiledModelCompatibility *model_compatibility) noexcept {
  // Note: this_ptr (MorphiZenEpFactory*) is not currently used for validation
  // Empty eps pointer since validation is based on compatibility_info and
  // devices eps may be used in future for EP-specific validation
  (void)this_ptr; // Suppress unused parameter warning
  int compatibility_result = 0;
  int status = validate_compiled_model_compatibility_info(
      nullptr, // eps - not available in factory context
      compatibility_info, reinterpret_cast<const void *const *>(devices),
      num_devices, &compatibility_result);

  if (status != 0) {
    LOG(WARNING)
        << "MorphiZenEP validate compiled model compatibility info failed: "
        << status << ", compatibility_info: " << compatibility_info;
    *model_compatibility = OrtCompiledModelCompatibility_EP_NOT_APPLICABLE;
  }

  *model_compatibility =
      static_cast<OrtCompiledModelCompatibility>(compatibility_result);
  return nullptr;
}

OrtStatus *ORT_API_CALL MorphiZenEpFactory::CreateAllocatorImpl(
    OrtEpFactory *this_ptr,
#if defined(MORPHIZEN_ENABLE_HIP_GPU_ALLOCATOR) &&                             \
    MORPHIZEN_ENABLE_HIP_GPU_ALLOCATOR
    const OrtMemoryInfo *memory_info,
#else
    const OrtMemoryInfo * /*memory_info*/,
#endif
    const OrtKeyValuePairs * /*allocator_options*/,
    OrtAllocator **allocator) noexcept {
  auto *factory = static_cast<MorphiZenEpFactory *>(this_ptr);

#if defined(MORPHIZEN_ENABLE_HIP_GPU_ALLOCATOR) &&                             \
    MORPHIZEN_ENABLE_HIP_GPU_ALLOCATOR
  if (memory_info != nullptr) {
    int device_id = -1;
    if (OrtStatus *status =
            factory->ort_api.MemoryInfoGetId(memory_info, &device_id)) {
      return status;
    }
    const auto key = std::make_pair(
        factory->ort_api.MemoryInfoGetDeviceMemType(memory_info), device_id);
    std::lock_guard<std::mutex> lock(factory->allocators_mutex_);
    auto &slot = factory->allocators_[key];
    if (!slot) {
      slot = std::make_unique<HipGpuAllocator>(memory_info, factory->ort_api);
    }
    *allocator = slot.get();
    return nullptr;
  }
#endif

  *allocator = nullptr;
  return factory->ort_api.CreateStatus(
      ORT_INVALID_ARGUMENT, "CreateAllocator should not be called as we did "
                            "not add OrtMemoryInfo to our OrtEpDevice.");
}

void ORT_API_CALL MorphiZenEpFactory::ReleaseAllocatorImpl(
    OrtEpFactory * /*this*/, OrtAllocator *allocator) noexcept {
#if MORPHIZEN_ENABLE_HIP_GPU_ALLOCATOR
  auto *hip = static_cast<HipGpuAllocator *>(allocator);
  if (hip && hip->sessionOwned())
    delete hip;
#else
  (void)allocator;
  // Should never be called when CreateAllocator returns an error.
  LOG(FATAL) << "TODO";
#endif
}

OrtStatus *ORT_API_CALL MorphiZenEpFactory::CreateDataTransferImpl(
    OrtEpFactory *this_ptr, OrtDataTransferImpl **data_transfer) noexcept {
  auto *factory = static_cast<MorphiZenEpFactory *>(this_ptr);
#if defined(MORPHIZEN_ENABLE_HIP_GPU_ALLOCATOR) &&                             \
    MORPHIZEN_ENABLE_HIP_GPU_ALLOCATOR
  if (!factory->data_transfer_impl_) {
    factory->data_transfer_impl_ =
        std::make_unique<HipDataTransferImpl>(factory->ort_api);
  }
  *data_transfer = factory->data_transfer_impl_.get();
  return nullptr;
#else
  (void)factory;
  *data_transfer = nullptr; // not implemented when GPU allocator is disabled
  return nullptr;
#endif
}

bool ORT_API_CALL MorphiZenEpFactory::IsStreamAwareImpl(
    const OrtEpFactory * /*this_ptr*/) noexcept {
  return false;
}

OrtStatus *ORT_API_CALL MorphiZenEpFactory::CreateSyncStreamForDeviceImpl(
    OrtEpFactory *this_ptr, const OrtMemoryDevice * /*memory_device*/,
    const OrtKeyValuePairs * /*stream_options*/,
    OrtSyncStreamImpl **stream) noexcept {
  auto *factory = static_cast<MorphiZenEpFactory *>(this_ptr);

  *stream = nullptr;
  return factory->ort_api.CreateStatus(
      ORT_INVALID_ARGUMENT, "CreateSyncStreamForDevice should not be called as "
                            "IsStreamAware returned false.");
}

// ORT calls GetNumCustomOpDomainsImpl then GetCustomOpDomainsImpl back to
// back and requires both to agree on the same set; custom_op_domains_ is
// populated once in the constructor (see MorphiZenEpFactory::
// MorphiZenEpFactory above), so both accessors simply read the same
// factory-owned vector.
OrtStatus *ORT_API_CALL MorphiZenEpFactory::GetNumCustomOpDomainsImpl(
    OrtEpFactory *this_ptr, size_t *num_domains) noexcept {
  *num_domains =
      static_cast<MorphiZenEpFactory *>(this_ptr)->custom_op_domains_.size();
  return nullptr;
}

OrtStatus *ORT_API_CALL MorphiZenEpFactory::GetCustomOpDomainsImpl(
    OrtEpFactory *this_ptr, OrtCustomOpDomain **domains,
    size_t num_domains) noexcept {
  const auto &domains_vec =
      static_cast<MorphiZenEpFactory *>(this_ptr)->custom_op_domains_;
  for (size_t i = 0; i < num_domains && i < domains_vec.size(); ++i) {
    domains[i] = domains_vec[i];
  }
  return nullptr;
}

} // namespace morphizen
