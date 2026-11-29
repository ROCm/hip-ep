/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once
#include "hip_custom_kernels.h"
#include <cmath>
#include <cstdio>

namespace hipdnn_ep {
// Host formatter shared by production dispatch and its CPU contract test.
// The caller already validated geometry and read fresh request maxima.
inline bool pagedRuntimeKey(char *buffer, size_t capacity,
    const hip_paged_attention_f16_desc &d, const hip_paged_attention_runtime_info &info,
    const hip_paged_attention_mrope_f16_desc *mrope, bool online) {
  if (!buffer || !capacity) return false;
  const float scale = d.scale == 0 ? 1.0f / std::sqrt(float(d.head_dim)) : d.scale;
  const char *phase = d.phase == HIP_PAGED_ATTENTION_DECODE ? "decode" : "prefill";
  const int n = std::snprintf(buffer, capacity,
      "%s_model_b%d_t%d_h%d_g%d_d%d_p%d_s%d_cols%d_qbound0_kvbound0_lower0"
      "_maxq%d_maxkv%d_window%d_rotary0_scale%.6g_maxpos0_mode%s",
      phase, d.batch, d.tokens, d.num_heads, d.kv_num_heads, d.head_dim,
      d.num_pages, d.page_size, d.table_columns, info.max_queries,
      info.max_kv, d.local_window_size, double(scale), online ? "online" : "lookup");
  if (n < 0 || size_t(n) >= capacity) return false;
  if (!mrope) return true;
  const int tail = std::snprintf(buffer + n, capacity - size_t(n),
      "_mrope_r%d_t%d_h%d_w%d_layout%d_scale%.6g_rows%d", mrope->rotary_dim,
      mrope->section_t, mrope->section_h, mrope->section_w, mrope->mrope_layout,
      double(mrope->rotary_scale), mrope->max_position);
  return tail >= 0 && size_t(tail) < capacity - size_t(n);
}
} // namespace hipdnn_ep
