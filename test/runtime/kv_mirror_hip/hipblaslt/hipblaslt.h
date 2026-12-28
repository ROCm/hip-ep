/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// GPU-free stand-in for <hipblaslt/hipblaslt.h> in test-kv-mirror. MSVC looks
// up the quoted "runtime_types.h" in runtime_state_internal.h next to
// lib/Runtime/real/kv_mirror.cpp first, so it gets real/runtime_types.h, which
// includes this header; the mock types already declare the hipBLASLt handle.
#ifndef HIPDNN_EP_TEST_KV_MIRROR_HIPBLASLT_H
#define HIPDNN_EP_TEST_KV_MIRROR_HIPBLASLT_H

#include "mock_types.h"

#endif
