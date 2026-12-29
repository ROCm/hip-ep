/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPEP_Q40_TEST_HIP_RUNTIME_H
#define HIPEP_Q40_TEST_HIP_RUNTIME_H
#include <cstddef>
using hipStream_t = void *;
using hipEvent_t = void *;
enum hipError_t { hipSuccess = 0, hipErrorUnknown = 1 };
constexpr unsigned hipEventDisableTiming = 2;
hipError_t hipSetDevice(int);
hipError_t hipMalloc(void **, size_t);
hipError_t hipFree(void *);
hipError_t hipEventCreateWithFlags(hipEvent_t *, unsigned);
hipError_t hipEventDestroy(hipEvent_t);
hipError_t hipEventSynchronize(hipEvent_t);
hipError_t hipStreamSynchronize(hipStream_t);
hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned);
hipError_t hipEventRecord(hipEvent_t, hipStream_t);
#endif
