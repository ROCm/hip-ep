/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once
#include <hip/hip_runtime.h>
#include "gqa_paged_attention.h"

// Direct production-wrapper UT context. The adapter supplies a real HIP stream,
// sticky device status, grow-only scratch and mapped metadata summary storage.
// It does not construct an EP, execute a graph or enable operator profiling.
struct UtPagedRuntime;
UtPagedRuntime *utPagedRuntimeCreate();
void utPagedRuntimeDestroy(UtPagedRuntime *);
void *utPagedRuntimeStream(UtPagedRuntime *);
int utPagedRuntimeCall(UtPagedRuntime *, const hip_paged_attention_f16_desc &,
                       void *key_output = nullptr, void *value_output = nullptr);
void utPagedRuntimeSetStatus(UtPagedRuntime *, int status);
int utPagedRuntimeStatus(UtPagedRuntime *);

// Untimed real-GPU checks, called inside the owning UT execution phase.
void utPagedRuntimeCheckCacheBindings(UtPagedRuntime *, const hip_paged_attention_f16_desc &, int expected);

void utPagedRuntimeLogKey(const char *shape);

// Growing-context regression through wrap_paged_attention: one prefill, then
// more distinct decode lengths than the exact runtime cache holds, twice.
// Online tuning may run once per (descriptor, power-of-two max_kv) class; the
// second pass must not tune again although exact keys were evicted. Checks
// output, device status and appended cache bytes. Throws on failure.
void utPagedRuntimeCheckClassReuse();
const char *utPagedRuntimeSource();

void utPagedRuntimeCheckSnapshots();
