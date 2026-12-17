/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// Per-tensor 8-bit DequantizeLinear / QuantizeLinear on one element, for
// kernels that fold the pair into their own load and store. The formulas are
// the ones of qdq_kernel.hip, so a fused kernel is bit-identical to the
// standalone Q/DQ kernels it replaces:
//   dequantize: (x - zp) * scale, the subtraction in integers
//   quantize:   saturate(rintf(y / scale) + zp), the division kept a division
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

// `b` holds the stored byte in its low 8 bits.
__device__ inline float qdq8_dequantize(uint32_t b, float scale, int zp,
                                        int is_unsigned) {
  const int v = is_unsigned ? static_cast<int>(b & 0xFFu)
                            : static_cast<int>(static_cast<int8_t>(b));
  // The product must be rounded on its own, as when the standalone kernel
  // stores it. A plain `*` can be contracted into the caller's next add or
  // subtract (fma), which rounds once and differs in the last bit; the empty
  // asm hides the product from the optimizer.
  float product = static_cast<float>(static_cast<int64_t>(v) -
                                     static_cast<int64_t>(zp)) *
                  scale;
  asm("" : "+v"(product));
  return product;
}

// Returns the stored byte in the low 8 bits.
__device__ inline uint32_t qdq8_quantize(float y, float scale, int zp,
                                         int is_unsigned) {
  float r = rintf(y / scale) + static_cast<float>(zp);
  r = fmaxf(r, is_unsigned ? 0.0f : -128.0f);
  r = fminf(r, is_unsigned ? 255.0f : 127.0f);
  return static_cast<uint32_t>(static_cast<int32_t>(r)) & 0xFFu;
}
