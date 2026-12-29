/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once
#include "sparse_paged_attention_config.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace hipdnn_ep {
using SparsePagedConfig = hip_sparse_paged_attention_config;

// Host-known shape metadata; selected_capacity is NOT a host read of the
// device's per-row selected_counts.
struct SparsePagedRequest {
  int batch, tokens, heads, kv_heads, dim, page_size, selected_capacity;
  int zero_scale;
  int kv_capacity=1; // host-known logical block-table capacity, not live length
};
inline int sparsePagedSplitCapacity(int64_t rows, int64_t kv_heads,
                                    int64_t selected) {
  if (rows <= 0 || kv_heads <= 0 || selected <= 32 || kv_heads >= 256 ||
      rows >= (256 + kv_heads - 1) / kv_heads)
    return 1;
  const int64_t blocks = rows * kv_heads;
  const int64_t useful = selected / 32 + (selected % 32 != 0);
  return static_cast<int>(std::min<int64_t>(
      128, std::min<int64_t>((256 + blocks - 1) / blocks, useful)));
}
inline SparsePagedConfig sparsePagedDefault(const SparsePagedRequest& r) {
  return {r.dim == 256 ? 4 : 2, 0};
}
inline int sparsePagedSplits(const SparsePagedRequest& r,
                            const SparsePagedConfig& c) {
  return c.splits ? c.splits :
      sparsePagedSplitCapacity(r.tokens, r.kv_heads, r.selected_capacity);
}
inline bool sparsePagedRequestValid(const SparsePagedRequest& r) {
  return r.batch > 0 && r.tokens >= 0 && r.heads > 0 && r.kv_heads > 0 &&
      r.heads % r.kv_heads == 0 && r.heads / r.kv_heads <= 16 &&
      (r.dim == 128 || r.dim == 256) && r.page_size > 0 &&
      r.selected_capacity >= 0 && (r.zero_scale == 0 || r.zero_scale == 1) && r.kv_capacity > 0;
}
inline bool sparsePagedConfigValid(const SparsePagedRequest& r,
                                  const SparsePagedConfig& c) {
  if (!sparsePagedRequestValid(r)) return false;
  const bool waves = r.dim == 256 ? c.waves == 4
                                  : c.waves == 2;
  return waves && c.splits >= 0 &&
      c.splits <= sparsePagedSplitCapacity(r.tokens, r.kv_heads, r.selected_capacity);
}
inline std::string sparsePagedKey(const SparsePagedRequest& r) {
  char key[224];
  std::snprintf(key, sizeof(key), "b%d_t%d_h%d_g%d_d%d_s%d_k%d_z%d_c%d",
                r.batch, r.tokens, r.heads, r.kv_heads, r.dim, r.page_size,
                r.selected_capacity, r.zero_scale, r.kv_capacity);
  return key;
}
inline bool sparsePagedParseKey(const char* key, SparsePagedRequest& r) {
  if (!key || std::strlen(key) >= 224) return false;
  unsigned digits = 0;
  for (const char* p = key; *p; ++p) {
    digits = *p >= '0' && *p <= '9' ? digits + 1 : 0;
    if (digits > 10) return false;
  }
  long long b,t,h,g,d,s,k,z,c;
  int end=0;
  if (std::sscanf(key,"b%lld_t%lld_h%lld_g%lld_d%lld_s%lld_k%lld_z%lld_c%lld%n",
                  &b,&t,&h,&g,&d,&s,&k,&z,&c,&end)!=9 || !end || key[end]) return false;
  const long long fields[]={b,t,h,g,d,s,k,z,c};
  for (long long value:fields) if(value<0 || value>INT_MAX) return false;
  r={int(b),int(t),int(h),int(g),int(d),int(s),int(k),int(z),int(c)};
  return sparsePagedRequestValid(r);
}
inline std::vector<SparsePagedConfig>
sparsePagedCandidates(const SparsePagedRequest& r) {
  std::vector<SparsePagedConfig> out{sparsePagedDefault(r)};
  if (!sparsePagedRequestValid(r) || !r.tokens) return out;
  const int cap=sparsePagedSplitCapacity(r.tokens,r.kv_heads,r.selected_capacity);
  for (int splits=1;splits<=cap;splits*=2) {
    if (splits!=cap) out.push_back({out[0].waves,splits});
  }
  return out;
}
inline std::string sparsePagedConfigText(const SparsePagedRequest& r,
                                        const SparsePagedConfig& c) {
  return "waves="+std::to_string(c.waves)+";splits="+
      std::to_string(sparsePagedSplits(r,c));
}
enum class SparsePagedSource { Exact, Nearest, Missing };
struct SparsePagedResolution {
  SparsePagedConfig config;
  SparsePagedSource source;
};
SparsePagedResolution resolveSparsePagedAttention(const SparsePagedRequest& r,
                                                  int device);
} // namespace hipdnn_ep
