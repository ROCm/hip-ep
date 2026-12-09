/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "hip/memory_trace.h"

int main() {
  int owner = 0, buffer = 0;
  hipdnn_ep::memory_trace::allocation(&owner, "test", "device", &buffer, 64,
                                      true);
  hipdnn_ep::memory_trace::deallocation(&owner, "device", &buffer, true);
  hipdnn_ep::memory_trace::allocation(&owner, "test", "device", nullptr, 128,
                                      false);
  return 0;
}
