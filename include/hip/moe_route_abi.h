/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_MOE_ROUTE_ABI_H
#define HIP_MOE_ROUTE_ABI_H

// What the compiler, the runtime wrapper and the routing kernel agree on
// (hip.moe_route, wrap_moe_route, hip_moe_route), usable from C and C++.

// The gates: a softmax over the experts, or the logits themselves.
#define HIP_MOE_ROUTE_GATE_SOFTMAX 0
#define HIP_MOE_ROUTE_GATE_NONE 2

// The most experts a row routes over, and the most it selects.
#define HIP_MOE_ROUTE_MAX_EXPERTS 576
#define HIP_MOE_ROUTE_MAX_SELECTED 16

#endif // HIP_MOE_ROUTE_ABI_H
