/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once
#include "hip_custom_kernels.h"
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstring>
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

// Only production single-request, non-MRoPE, actual-length aliases participate
// in nearest matching. Native ragged/seed keys and capacity bounds stay exact.
struct PagedRuntimeLookupShape {
  int phase = 0, batch = 0, tokens = 0, heads = 0, kv_heads = 0, dim = 0;
  int pages = 0, page_size = 0, columns = 0, maxq = 0, maxkv = 0, window = -1;
  double scale = 0;
};

inline bool pagedParseRuntimeLookupKey(const char *key,
                                      PagedRuntimeLookupShape &out) {
  if (!key || std::strlen(key) >= 768) return false;
  // Bound integer digit runs before scanf: ten digits fit int64_t even when
  // the serialized alias is malformed. Range-check before narrowing to int.
  unsigned digits = 0;
  for (const char *p = key; *p; ++p) {
    digits = *p >= '0' && *p <= '9' ? digits + 1 : 0;
    if (digits > 10) return false;
  }
  char phase[8]{};
  long long b, t, h, g, d, p, s, cols, q, kv, window;
  double scale = 0;
  int end = 0;
  const int fields = std::sscanf(key,
      "%7[^_]_model_b%lld_t%lld_h%lld_g%lld_d%lld_p%lld_s%lld_cols%lld"
      "_qbound0_kvbound0_lower0_maxq%lld_maxkv%lld_window%lld"
      "_rotary0_scale%lf_maxpos0_modelookup%n",
      phase, &b, &t, &h, &g, &d, &p, &s, &cols, &q, &kv, &window, &scale, &end);
  if (fields != 13 || !end || key[end] || !std::isfinite(scale) || scale <= 0)
    return false;
  const long long values[] = {b, t, h, g, d, p, s, cols, q, kv};
  for (long long value : values)
    if (value <= 0 || value > INT32_MAX) return false;
  if (b != 1 || t != q || window < -1 || window > INT32_MAX) return false;
  const bool decode = !std::strcmp(phase, "decode");
  if ((!decode && std::strcmp(phase, "prefill")) || (decode ? q != 1 : q <= 1))
    return false;
  const int kind = decode ? HIP_PAGED_ATTENTION_DECODE : HIP_PAGED_ATTENTION_PREFILL;
  out = {kind, int(b), int(t), int(h), int(g), int(d), int(p), int(s),
         int(cols), int(q), int(kv), int(window), scale};
  return true;
}

inline bool pagedRuntimeNearestDistance(const PagedRuntimeLookupShape &query,
    const PagedRuntimeLookupShape &point, double &distance, double &capacity) {
  if (query.phase != point.phase || query.batch != point.batch ||
      query.heads != point.heads || query.kv_heads != point.kv_heads ||
      query.dim != point.dim || query.page_size != point.page_size ||
      query.window != point.window || query.scale != point.scale)
    return false;
  const double dq = std::log2(double(query.maxq) / point.maxq);
  const double dkv = std::log2(double(query.maxkv) / point.maxkv);
  distance = dq * dq + dkv * dkv;
  // Physical pool size/table pitch do not change config legality; current
  // descriptors still control every load. Prefer the closest pitch on ties.
  capacity = std::fabs(std::log2(double(query.pages) / point.pages)) +
             std::fabs(std::log2(double(query.columns) / point.columns));
  return true;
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
