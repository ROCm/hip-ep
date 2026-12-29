/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once
#include "hip_custom_kernels.h"

// Internal view shared by the paged entry and the existing GQA math TU.
struct GqaPagedTile { size_t base; bool continuous; };
inline int gqa_paged_page_shift(int size) {
  if(size<=0||(size&(size-1)))return -1;
  int shift=0;while((1u<<shift)!=static_cast<unsigned>(size))++shift;return shift;
}
struct GqaPagedArgs {
  static constexpr bool stream_paged = true;
  const int32_t *table, *cum, *past, *post, *status;
  int page_size, columns, kv_heads;
  int page_shift=-1;
  bool adaptive_decode=false;
  // Runtime phase comes from this invocation's device metadata. A completed
  // host snapshot may schedule tuning, but never determines which kernel writes.
  const hip_paged_attention_runtime_info *runtime_info=nullptr;
  bool runtime_decode=false;
  bool runtime_adaptive_decode=false;
  int decode_window=0;
  int decode_min_splits=1;
  // Prefill key-range slicing: block group s walks keys [s*keys, (s+1)*keys)
  // and writes unnormalized partials [T, H, splits, D+2]; a reduce merges
  // them. One slice (the default) keeps the single-pass epilogue.
  float* prefill_partial=nullptr;
  int prefill_splits=1;
  int prefill_split_keys=0;
#if defined(__HIPCC__)
  __host__ __device__
#endif
  static int effective_splits(int length,int window,int cap,int minimum=1) {
    const int active=window>0&&window<length?window:length;
    int splits=1;
    while(splits<cap && int64_t(splits)*128<active) splits*=2;
    while(splits<cap && splits<minimum)splits*=2;
    // At most one split per 16 keys, with one for empty/short ranges.
    const int useful=active>0?int((int64_t(active)+15)/16):1;
    while(splits>useful && splits>1)splits/=2;
    return splits;
  }
#if defined(__HIPCC__)
  __device__ __forceinline__ size_t offset(int b, int pos, int h, int d) const {
    const unsigned position=static_cast<unsigned>(pos);
    const unsigned logical_page=page_shift>=0?position>>page_shift:position/static_cast<unsigned>(page_size);
    const unsigned row=page_shift>=0?position&static_cast<unsigned>(page_size-1):position%static_cast<unsigned>(page_size);
    const int page = table[static_cast<size_t>(b) * columns + logical_page];
    return ((static_cast<size_t>(page) * page_size + row) * kv_heads + h) * d;
  }
  __device__ __forceinline__ GqaPagedTile tile(int b,int h,int pos,int rows,int d,int len) const {
    const unsigned position=static_cast<unsigned>(pos);
    const unsigned row=page_shift>=0?position&static_cast<unsigned>(page_size-1):position%static_cast<unsigned>(page_size);
    const bool continuous=int64_t(pos)+rows<=len && rows<=page_size-int(row);
    if(!continuous)return {0,false};
    // tile() is called only at wave-uniform KV loop origins, unlike offset()
    // which also serves divergent append and fallback accesses.
    const unsigned logical_page=page_shift>=0?position>>page_shift:position/static_cast<unsigned>(page_size);
    const int page=__builtin_amdgcn_readfirstlane(table[static_cast<size_t>(b)*columns+logical_page]);
    return {((static_cast<size_t>(page)*page_size+row)*kv_heads+h)*d,true};
  }
  __device__ __forceinline__ bool phase_active() const {
    return !runtime_info || ((runtime_info->max_queries <= 1) == runtime_decode);
  }
  __device__ __forceinline__ int stream_length(int b) const { return post[b]; }
  __device__ __forceinline__ size_t stream_query_row(int b) const { return size_t(cum[b]); }
  __device__ __forceinline__ bool active(int b) const {
    return *status == 0 && phase_active() && cum[b + 1] > cum[b];
  }
#endif
};

// Configurations describe final launches; native IDs never enter the ABI.
using GqaPagedConfig = hip_paged_attention_f16_config_v2;
constexpr int kPagedDecodeSplits = 64;
// A long-context prefill chunk streams every earlier key once per block. Cut
// the key range into slices whose K/V working set (all KV heads) stays within
// the last-level cache, so the blocks running together re-read cached keys
// instead of DRAM. Slices follow the request's logical table capacity, which
// bounds every valid length without a metadata readback; prefill configs with
// splits == 1 select slicing. The partial buffer is capped like other Page
// scratch; a longer table then uses proportionally longer slices.
constexpr int kPagedPrefillSliceKeys = 8192;
constexpr size_t kPagedPrefillPartialBudget = size_t(512) << 20;
inline int gqa_prefill_slices(int64_t capacity, uint64_t tokens, int heads,
                             int dim, int window, int *slice_keys) {
  if (slice_keys) *slice_keys = 0;
  if (!tokens || heads < 1 || window > 0 || (dim != 256 && dim != 128)) return 1;
  const uint64_t row_bytes = uint64_t(heads) * uint64_t(dim + 2) * sizeof(float);
  if (tokens > UINT64_MAX / row_bytes) return 1;
  const uint64_t per_split = tokens * row_bytes;
  if (capacity <= kPagedPrefillSliceKeys || !per_split) return 1;
  const int64_t budget = int64_t(kPagedPrefillPartialBudget / per_split);
  if (budget < 2) return 1;
  int64_t keys = kPagedPrefillSliceKeys;
  int64_t splits = (capacity + keys - 1) / keys;
  if (splits > budget) keys = (capacity + budget - 1) / budget;
  keys = (keys + 31) / 32 * 32;  // whole BKV 16/32 tiles
  splits = (capacity + keys - 1) / keys;
  if (splits <= 1 || splits > budget || keys > INT32_MAX) return 1;
  if (slice_keys) *slice_keys = int(keys);
  return int(splits);
}
inline int gqa_paged_prefill_slices(const hip_paged_attention_f16_desc &d, int *slice_keys) {
  if (d.phase != HIP_PAGED_ATTENTION_PREFILL || d.tokens <= 0) {
    if (slice_keys) *slice_keys = 0;
    return 1;
  }
  return gqa_prefill_slices(int64_t(d.table_columns) * d.page_size, d.tokens,
                            d.num_heads, d.head_dim, d.local_window_size, slice_keys);
}
// Geometry covered by the shared optimized attention math. Other upstream
// Page geometries use the retained generic kernel inside the Page entry.
inline bool gqa_paged_fast_geometry(const hip_paged_attention_f16_desc &d) {
  if(d.batch<=0||d.num_heads<=0||d.tokens<0)return false;
  if(uint64_t(d.batch)*d.num_heads>uint64_t(INT32_MAX)/kPagedDecodeSplits)return false;
  const uint64_t rows=(uint64_t(d.tokens)+15)/16+uint64_t(d.batch)-1;
  if(rows*uint64_t(d.num_heads)>uint64_t(INT32_MAX))return false;
  if(d.head_dim!=64&&d.head_dim!=96&&d.head_dim!=128&&d.head_dim!=256)return false;
  if(d.phase==HIP_PAGED_ATTENTION_PREFILL)return true;
  if(d.kv_num_heads<=0)return false;
  const int hpg=d.num_heads/d.kv_num_heads;
  return hpg==1||hpg==2||hpg==3||hpg==4||hpg==5||hpg==6||hpg==8||hpg==16||(hpg==9&&d.head_dim==128);
}

// Native host drivers link these helpers from the production kernel library.
HIP_KERNEL_API GqaPagedConfig gqa_paged_default(const hip_paged_attention_f16_desc&);
HIP_KERNEL_API GqaPagedConfig gqa_paged_legacy(const hip_paged_attention_f16_desc&, hip_paged_attention_f16_config);
HIP_KERNEL_API bool gqa_paged_config_valid(const hip_paged_attention_f16_desc&, GqaPagedConfig);
HIP_KERNEL_API int gqa_paged_candidate_count(const hip_paged_attention_f16_desc&);
HIP_KERNEL_API GqaPagedConfig gqa_paged_candidate(const hip_paged_attention_f16_desc&, int);

HIP_KERNEL_API int gqa_paged_attention_f16_launch(void *stream,
    const hip_paged_attention_f16_desc &desc, const void *q_rotated,
    float *partials, GqaPagedArgs view, GqaPagedConfig config);

// Explicit preparation only; calls the existing production GQA tuner.
int gqa_paged_attention_f16_tune(void* stream,const hip_paged_attention_f16_desc&,
    const void* q_rotated,float* partials,GqaPagedArgs,GqaPagedConfig* selected);
