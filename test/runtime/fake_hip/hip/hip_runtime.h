/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once

#include <cstddef>

enum hipError_t { hipSuccess = 0, hipErrorInvalidValue, hipErrorOutOfMemory };
hipError_t hipMalloc(void **out, size_t bytes);
hipError_t hipFree(void *pointer);
hipError_t hipGetLastError();
