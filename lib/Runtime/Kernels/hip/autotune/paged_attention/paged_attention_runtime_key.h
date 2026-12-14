/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once
#include "hip_custom_kernels.h"
#include <cmath>
#include <climits>
#include <cstdio>
#include <utility>

namespace hipdnn_ep {
namespace detail {
// The generic compatibility route has exact length keys too. Keep its
// scalar configurations bounded, and leave existing entries intact on hits.
template <size_t MaxEntries, typename Cache>
inline typename Cache::iterator pagedRuntimeCacheEntry(
    Cache &cache, const typename Cache::key_type &key,
    typename Cache::mapped_type initial) {
  static_assert(MaxEntries > 0, "Page runtime cache must have positive capacity");
  auto found = cache.find(key);
  if (found != cache.end()) return found;
  if (cache.size() >= MaxEntries) cache.erase(cache.begin());
  return cache.emplace(key, std::move(initial)).first;
}

inline bool pagedFormatKey(char *buffer, size_t capacity,
    const hip_paged_attention_f16_desc &d, const hip_paged_attention_runtime_info &info,
    const hip_paged_attention_mrope_f16_desc *mrope, bool online,
    const char *kv_field, int kv_value, const char *q_field="maxq") {
  if (!buffer || !capacity) return false;
  const float scale = d.scale == 0 ? 1.0f / std::sqrt(float(d.head_dim)) : d.scale;
  const char *phase = d.phase == HIP_PAGED_ATTENTION_DECODE ? "decode" : "prefill";
  const int n = std::snprintf(buffer, capacity,
      "%s_model_b%d_t%d_h%d_g%d_d%d_p%d_s%d_cols%d_qbound0_kvbound0_lower0"
      "_%s%d_%s%d_window%d_rotary0_scale%.6g_maxpos0_mode%s",
      phase, d.batch, d.tokens, d.num_heads, d.kv_num_heads, d.head_dim,
      d.num_pages, d.page_size, d.table_columns, q_field, info.max_queries,
      kv_field, kv_value, d.local_window_size, double(scale), online ? "online" : "lookup");
  if (n < 0 || size_t(n) >= capacity) return false;
  if (!mrope) return true;
  const int tail = std::snprintf(buffer + n, capacity - size_t(n),
      "_mrope_r%d_t%d_h%d_w%d_layout%d_scale%.6g_rows%d", mrope->rotary_dim,
      mrope->section_t, mrope->section_h, mrope->section_w, mrope->mrope_layout,
      double(mrope->rotary_scale), mrope->max_position);
  return tail >= 0 && size_t(tail) < capacity - size_t(n);
}
} // namespace detail

// Host formatter shared by production dispatch and its CPU contract test.
// The caller already validated geometry and read fresh request maxima.
inline bool pagedRuntimeKey(char *buffer, size_t capacity,
    const hip_paged_attention_f16_desc &d, const hip_paged_attention_runtime_info &info,
    const hip_paged_attention_mrope_f16_desc *mrope, bool online) {
  return detail::pagedFormatKey(buffer, capacity, d, info, mrope, online, "maxkv", info.max_kv);
}

// Host-known capacity dispatch identity. qupper is a bound on per-request Q,
// kvlimit is the largest legal int32 length the table can hold. These fields
// never alias legacy maxq/maxkv or kvclass keys. Existing exact tables remain
// available during completed cold preparation; capacity tables are explicit.
inline bool pagedRuntimeCapacityKey(char *buffer,size_t capacity,
    const hip_paged_attention_f16_desc &d,const hip_paged_attention_mrope_f16_desc *mrope,bool online) {
  const int64_t table=int64_t(d.table_columns)*d.page_size;
  const int limit=table>INT32_MAX?INT32_MAX:int(table);
  const hip_paged_attention_runtime_info bounds{0,d.tokens,limit,0};
  return detail::pagedFormatKey(buffer,capacity,d,bounds,mrope,online,"kvlimit",limit,"qupper");
}

// Power-of-two class of the longest request: ceil(log2(max_kv)), as the dense
// GQA tuner buckets skv. Classes 0..31 cover every positive int32 length.
inline int pagedRuntimeKvClass(int max_kv) {
  int log2 = 0;
  for (unsigned bucket = 1; bucket < unsigned(max_kv > 0 ? max_kv : 1); bucket <<= 1) ++log2;
  return log2;
}

// Online-tuning reuse key. Exact runtime keys stay the LUT/alias and per-call
// identity; an online winner is reused for every max_kv in its power-of-two
// class with otherwise identical descriptor fields. A growing context then
// tunes once per class instead of once per generated token, and the reuse
// working set stays logarithmic in the longest length. "kvclass" never
// matches an exact "maxkv" key.
inline bool pagedRuntimeTuningKey(char *buffer, size_t capacity,
    const hip_paged_attention_f16_desc &d, const hip_paged_attention_runtime_info &info,
    const hip_paged_attention_mrope_f16_desc *mrope, bool online) {
  return detail::pagedFormatKey(buffer, capacity, d, info, mrope, online, "kvclass",
                                pagedRuntimeKvClass(info.max_kv));
}
} // namespace hipdnn_ep
