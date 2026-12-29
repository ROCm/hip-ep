/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_QMOE_ABI_H
#define HIP_QMOE_ABI_H

// ABI values emitted by LLVM lowering and consumed by wrap_qmoe.
#define HIPDNN_EP_QMOE_ACTIVATION_SWIGLU 3
#define HIPDNN_EP_QMOE_ACTIVATION_RELU2 5
#define HIPDNN_EP_QMOE_ACTIVATION_GEGLU 6
#define HIPDNN_EP_QMOE_ROUTING_SOFTMAX 0
#define HIPDNN_EP_QMOE_ROUTING_SIGMOID_BIAS 1

// wrap_qmoe_amd uses independent activation and routing IDs.
#define HIPDNN_EP_QMOE_AMD_ACTIVATION_RELU2 0
#define HIPDNN_EP_QMOE_AMD_ROUTING_SIGMOID 0

#ifdef __cplusplus
#include <cstdint>
#include <string_view>

namespace hip_ep {
struct QMoEActivation {
  std::string_view name;
  int64_t id;
  int64_t fusion;
};

inline constexpr QMoEActivation qmoeActivations[] = {
    {"swiglu", HIPDNN_EP_QMOE_ACTIVATION_SWIGLU, 1},
    {"relu2", HIPDNN_EP_QMOE_ACTIVATION_RELU2, 0},
    {"geglu", HIPDNN_EP_QMOE_ACTIVATION_GEGLU, 1},
};

inline constexpr const QMoEActivation *findQMoEActivation(std::string_view name,
                                                          int64_t fusion) {
  for (const auto &activation : qmoeActivations)
    if (activation.name == name && activation.fusion == fusion)
      return &activation;
  return nullptr;
}

inline constexpr bool isQMoEActivationSupported(int64_t id, int64_t fusion) {
  for (const auto &activation : qmoeActivations)
    if (activation.id == id && activation.fusion == fusion)
      return true;
  return false;
}
} // namespace hip_ep
#endif
#endif
