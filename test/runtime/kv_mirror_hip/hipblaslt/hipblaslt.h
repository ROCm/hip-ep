/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// GPU-free stand-in for <hipblaslt/hipblaslt.h> in test-kv-mirror and
// test-linear-attention-runtime. MSVC looks up the quoted "runtime_types.h" in
// runtime_state_internal.h next to the lib/Runtime/real source first, so it
// gets real/runtime_types.h, which includes this header; the mock types already
// declare the hipBLASLt handle.
#ifndef HIPDNN_EP_TEST_KV_MIRROR_HIPBLASLT_H
#define HIPDNN_EP_TEST_KV_MIRROR_HIPBLASLT_H

#include "mock_types.h"

// Statuses that real/error_check_macros.h names.
#define HIPBLAS_STATUS_INVALID_VALUE 3
#define HIPBLAS_STATUS_NOT_SUPPORTED 7
#define HIPBLAS_STATUS_ARCH_MISMATCH 8

#endif
