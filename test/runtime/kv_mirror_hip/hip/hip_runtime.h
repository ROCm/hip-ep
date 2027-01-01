/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// GPU-free stand-in for <hip/hip_runtime.h> in test-kv-mirror,
// test-linear-attention-runtime and test-winograd-conv-runtime: the mock
// runtime types plus the declarations the mock header does not carry. Each test
// defines every HIP function that the runtime source it links calls.
#ifndef HIPDNN_EP_TEST_KV_MIRROR_HIP_RUNTIME_H
#define HIPDNN_EP_TEST_KV_MIRROR_HIP_RUNTIME_H

#include "mock_types.h"

#define hipEventBlockingSync 0x1

extern "C" hipError_t hipGetDevice(int *device);

#endif
