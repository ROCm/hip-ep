/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_ELEMENTWISE_ABI_H
#define HIP_ELEMENTWISE_ABI_H

enum {
  HIP_ELEMENTWISE_MAX_BROADCAST_RANK = 8,
  HIP_ELEMENTWISE_BINARY_ADD = 0,
  HIP_ELEMENTWISE_BINARY_MUL = 1,
  HIP_ELEMENTWISE_BINARY_SUB = 2,
  HIP_ELEMENTWISE_BINARY_DIV = 3,
};

#endif
