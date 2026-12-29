/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_BITWISE_ABI_H
#define HIP_BITWISE_ABI_H

// Shared by LLVM lowering and the HIP kernel launcher.
enum {
  HIP_BITWISE_AND = 0,
  HIP_BITWISE_OR = 1,
  HIP_BITWISE_XOR = 2,
  HIP_BITWISE_NOT = 3,
  HIP_BITWISE_MAX_BROADCAST_RANK = 8,
};

#endif
