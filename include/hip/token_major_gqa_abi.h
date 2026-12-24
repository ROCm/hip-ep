/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_TOKEN_MAJOR_GQA_ABI_H
#define HIP_TOKEN_MAJOR_GQA_ABI_H

// What the compiler, the runtime wrapper and the attention kernels agree on
// about hip.token_major_gqa's shapes (hip_token_major_gqa), usable from C and
// C++.

#include <stdint.h>

// The key and value head widths the tile kernel has instances for, those of
// llama.cpp's tile kernel: X(key width, value width, the most query heads of
// one key head a block reads the keys for). Keys and values of one width are
// one cache; narrower values are the keys' first columns (latent attention).
#define HIP_TOKEN_MAJOR_GQA_WIDTHS(X)                                          \
  X(40, 40, 8)                                                                 \
  X(64, 64, 8)                                                                 \
  X(72, 72, 8)                                                                 \
  X(80, 80, 8)                                                                 \
  X(96, 96, 8)                                                                 \
  X(112, 112, 8)                                                               \
  X(128, 128, 8)                                                               \
  X(192, 128, 16)                                                              \
  X(256, 256, 8)                                                               \
  X(320, 256, 32)                                                              \
  X(512, 512, 8)                                                               \
  X(576, 512, 16)

// Keys wider than this run only with query heads grouped over their key head
// (padded to a group when no group divides them), which reads the keys in
// whole tiles of HIP_TOKEN_MAJOR_GQA_KEY_TILE rows: a cache of keys that wide
// is whole tiles.
#define HIP_TOKEN_MAJOR_GQA_UNGROUPED_MAX_WIDTH 256
#define HIP_TOKEN_MAJOR_GQA_KEY_TILE 256

/* Whether hip_token_major_gqa takes keys `key_width` wide and values
 * `value_width` wide. */
static inline int hip_token_major_gqa_widths_valid(int64_t key_width,
                                                   int64_t value_width) {
#define HIP_TOKEN_MAJOR_GQA_WIDTHS_MATCH(KEY, VALUE, GROUP)                    \
  if (key_width == (KEY) && value_width == (VALUE))                            \
    return 1;
  HIP_TOKEN_MAJOR_GQA_WIDTHS(HIP_TOKEN_MAJOR_GQA_WIDTHS_MATCH)
#undef HIP_TOKEN_MAJOR_GQA_WIDTHS_MATCH
  return 0;
}

/* Whether it takes keys `key_width` wide over a cache of `capacity` rows for
 * a step of any length (the tile kernel, which every decode step runs on). */
static inline int hip_token_major_gqa_capacity_valid(int64_t key_width,
                                                     int64_t capacity) {
  return key_width <= HIP_TOKEN_MAJOR_GQA_UNGROUPED_MAX_WIDTH ||
         capacity % HIP_TOKEN_MAJOR_GQA_KEY_TILE == 0;
}

#endif // HIP_TOKEN_MAJOR_GQA_ABI_H
