/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_KQUANT_SWIGLU_DEVICE_H
#define HIP_KQUANT_SWIGLU_DEVICE_H

#include "hip/kquant_abi.h"

#include <hip/hip_runtime.h>

// GGML's SwiGLU: gate * sigmoid(gate) * up.
__device__ __forceinline__ float kquant_swiglu_value(float gate, float up) {
  const float sigmoid = 1.0f / (1.0f + expf(-gate));
  return gate * sigmoid * up;
}

// GGML's GEGLU: GELU's tanh approximation of the gate, times up.
__device__ __forceinline__ float kquant_geglu_value(float gate, float up) {
  constexpr float kSqrt2OverPi = 0.7978845608f;
  constexpr float kCoefficient = 0.044715f;
  return 0.5f * gate *
         (1.0f + tanhf(kSqrt2OverPi * gate *
                       (1.0f + kCoefficient * gate * gate))) *
         up;
}

// A gated product by its gate activation, a hip_kquant_glu_t.
__device__ __forceinline__ float kquant_gated_value(float gate, float up,
                                                    int activation) {
  return activation == HIP_KQUANT_GLU_GELU_TANH
             ? kquant_geglu_value(gate, up)
             : kquant_swiglu_value(gate, up);
}

// SwiGLU, or with a positive `limit` GGML's SWIGLU_OAI (gpt-oss's) as
// hip_swiglu_clamped computes it: the gate clamped from above, the up
// projection on both sides, g / (1 + exp(-alpha * g)) * (u + beta).
__device__ __forceinline__ float kquant_glu_value(float gate, float up,
                                                  float alpha, float beta,
                                                  float limit) {
  if (limit <= 0.0f)
    return kquant_swiglu_value(gate, up);
  const float g = fminf(gate, limit);
  const float u = fminf(fmaxf(up, -limit), limit);
  return g / (1.0f + expf(alpha * -g)) * (u + beta);
}

#endif // HIP_KQUANT_SWIGLU_DEVICE_H
