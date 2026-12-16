/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include "gqa_paged_attention.h"
#include "paged_attention_generic.h"
#include "autotune/paged_attention/paged_attention_autotune.h"
#include "autotune/paged_attention/paged_attention_runtime_key.h"

namespace {
constexpr size_t kAlignment = 256;
thread_local GqaPagedConfig last_config{};
thread_local bool last_config_valid=false;
struct Layout {
  size_t bytes = 0, post = 0, query = 0, partial = 0;
  size_t query_bytes = 0, new_bytes = 0, pool_bytes = 0, table_bytes = 0, append_pairs = 0;
};
bool mul(size_t a, size_t b, size_t &v) {
  if (b && a > SIZE_MAX / b) return false;
  v = a * b; return true;
}
bool region(size_t bytes, size_t &cursor, size_t &offset) {
  if (cursor > SIZE_MAX - (kAlignment - 1)) return false;
  cursor = (cursor + kAlignment - 1) & ~(kAlignment - 1);
  offset = cursor;
  if (bytes > SIZE_MAX - cursor) return false;
  cursor += bytes; return true;
}
int layout(const hip_paged_attention_f16_desc &d, Layout &l, bool prepare_query = false) {
  if (d.batch <= 0 || d.tokens < 0 || d.num_heads <= 0 || d.kv_num_heads <= 0 ||
      d.num_heads % d.kv_num_heads || d.num_pages <= 0 || d.page_size <= 0 ||
      d.table_columns <= 0 || (d.do_rotary != 0 && d.do_rotary != 1) ||
      (d.phase != HIP_PAGED_ATTENTION_PREFILL && d.phase != HIP_PAGED_ATTENTION_DECODE))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  if (!std::isfinite(d.scale) || !std::isfinite(d.softcap))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  if (d.head_dim < 1 || d.head_dim > 512)
    return HIP_PAGED_ATTENTION_UNSUPPORTED;
  const bool fast=gqa_paged_fast_geometry(d);
  // The compatibility route retains the upstream ordinary Page contract.
  if (!fast && (d.num_heads>65535 || int64_t(d.num_pages)*d.page_size>INT32_MAX ||
      int64_t(d.batch)*d.table_columns>INT32_MAX))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  if (!fast && (d.do_rotary || d.local_window_size>0 || d.page_size<16 ||
      (d.page_size&(d.page_size-1))))
    return HIP_PAGED_ATTENTION_UNSUPPORTED;
  if (d.scale < 0 || d.softcap != 0 ||
      (d.phase == HIP_PAGED_ATTENTION_PREFILL && d.head_dim == 256 && d.local_window_size > 0))
    return HIP_PAGED_ATTENTION_UNSUPPORTED;
  if (d.do_rotary) {
    if (d.rotary_interleaved || d.rotary_dim != d.head_dim)
      return HIP_PAGED_ATTENTION_UNSUPPORTED;
    if (d.max_position <= 0) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  }
  size_t n;
  if (!mul(size_t(d.tokens), size_t(d.num_heads)+size_t(d.kv_num_heads), n) ||
      !mul(n, size_t(d.head_dim/2), l.append_pairs) || l.append_pairs > SIZE_MAX-255)
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  if (!mul(size_t(d.tokens), size_t(d.num_heads), n) || !mul(n, size_t(d.head_dim)*2, l.query_bytes) ||
      !mul(size_t(d.tokens), size_t(d.kv_num_heads), n) || !mul(n, size_t(d.head_dim)*2, l.new_bytes) ||
      !mul(size_t(d.num_pages), size_t(d.page_size), n) || !mul(n, size_t(d.kv_num_heads), n) ||
      !mul(n, size_t(d.head_dim)*2, l.pool_bytes) ||
      !mul(size_t(d.batch), size_t(d.table_columns)*sizeof(int32_t), l.table_bytes))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  if (!d.tokens) return HIP_PAGED_ATTENTION_SUCCESS;
  size_t cursor = sizeof(int32_t), ignored;
  if (!region(size_t(d.batch)*sizeof(int32_t), cursor, l.post) ||
      !region(d.do_rotary || prepare_query ? l.query_bytes : 0, cursor, l.query))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  size_t partial_bytes = 0;
  if (fast && d.phase == HIP_PAGED_ATTENTION_DECODE &&
      !mul(size_t(d.batch)*d.num_heads*kPagedDecodeSplits, size_t(d.head_dim+2)*sizeof(float), partial_bytes))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  // Long-table prefill may select key-range slicing; reserve its partials.
  const int prefill_slices = fast ? gqa_paged_prefill_slices(d, nullptr) : 1;
  if (prefill_slices > 1 &&
      !mul(size_t(d.tokens)*d.num_heads*size_t(prefill_slices), size_t(d.head_dim+2)*sizeof(float), partial_bytes))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  if (!region(partial_bytes, cursor, l.partial) || !region(0, cursor, ignored))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  l.bytes = cursor;
  return HIP_PAGED_ATTENTION_SUCCESS;
}

struct Range { uintptr_t begin, end; };
bool range(const void *p, size_t bytes, Range &r) {
  r.begin = reinterpret_cast<uintptr_t>(p);
  if (!p || bytes > UINTPTR_MAX-r.begin) return false;
  r.end = r.begin+bytes; return true;
}
bool overlaps(const Range &a, const Range &b) {
  return a.begin < b.end && b.begin < a.end;
}
int storage(const hip_paged_attention_f16_desc &d, const Layout &l, void *workspace, size_t bytes) {
  if (!workspace || bytes < l.bytes) return HIP_PAGED_ATTENTION_WORKSPACE_TOO_SMALL;
  if (reinterpret_cast<uintptr_t>(workspace) % kAlignment) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  Range writes[4], reads[8];
  if (!range(d.k_pool,l.pool_bytes,writes[0]) || !range(d.v_pool,l.pool_bytes,writes[1]) ||
      !range(d.o,l.query_bytes,writes[2]) || !range(workspace,l.bytes,writes[3]))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  const void *ptrs[] = {d.q,d.k_new,d.v_new,d.block_table,d.cum,d.past_seqlens,d.cos_cache,d.sin_cache};
  size_t rope_bytes=0;
  if (d.do_rotary && !mul(size_t(d.max_position),size_t(d.head_dim),rope_bytes))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  const size_t sizes[] = {l.query_bytes,l.new_bytes,l.new_bytes,l.table_bytes,
      (size_t(d.batch)+1)*sizeof(int32_t),size_t(d.batch)*sizeof(int32_t),rope_bytes,rope_bytes};
  const int count = d.do_rotary ? 8 : 6;
  for (int i=0;i<count;++i) {
    if (!range(ptrs[i],sizes[i],reads[i])) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
    const size_t alignment = i<3 ? 16 : i<6 ? 4 : 2;
    if (reads[i].begin%alignment) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  }
  for (int i=0;i<4;++i) {
    if (i<3 && writes[i].begin%16) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
    for (int j=0;j<i;++j) if (overlaps(writes[i],writes[j])) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
    for (int j=0;j<count;++j) if (overlaps(writes[i],reads[j])) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  }
  return HIP_PAGED_ATTENTION_SUCCESS;
}

// Serial reference validator. Returns the device status code; writes post[]
// only when post is non-null, in exactly the original order/extent.
__device__ int serial_validate(const hip_paged_attention_f16_desc &d, int32_t *post) {
  if (d.cum[0]!=0 || d.cum[d.batch]!=d.tokens) return HIP_PAGED_ATTENTION_BAD_CUM;
  for (int b=0;b<d.batch;++b) {
    const int begin=d.cum[b], end=d.cum[b+1], past=d.past_seqlens[b];
    if (begin<0 || end<begin || end>d.tokens) return HIP_PAGED_ATTENTION_BAD_CUM;
    if (past<0) return HIP_PAGED_ATTENTION_BAD_PAST;
    const int q=end-begin;
    if (d.phase==HIP_PAGED_ATTENTION_DECODE && q>1) return HIP_PAGED_ATTENTION_BAD_DECODE_LENGTH;
    if (past>INT32_MAX-q) return HIP_PAGED_ATTENTION_POST_OVERFLOW;
    const int len=past+q; if (post) post[b]=len;
    const int pages=len ? (len-1)/d.page_size+1 : 0;
    if (pages>d.table_columns) return HIP_PAGED_ATTENTION_TABLE_TOO_SMALL;
    if (!q) continue;
    if (d.do_rotary && len>d.max_position) return HIP_PAGED_ATTENTION_BAD_POSITION;
    for (int j=0;j<pages;++j) {
      const int p=d.block_table[size_t(b)*d.table_columns+j];
      if (p<0 || p>=d.num_pages) return HIP_PAGED_ATTENTION_BAD_PAGE;
    }
  }
  return 0;
}

// Detect overlapping new-write slots without scanning the physical pool.
// Read sharing is legal; ownership/COW of historical readers is caller-owned.
// Precondition: serial checks passed (all lengths/pages valid).
__device__ int serial_conflict(const hip_paged_attention_f16_desc &d) {
  for (int b=0;b<d.batch;++b) {
    if (d.cum[b]==d.cum[b+1]) continue;
    const int post_b=d.past_seqlens[b]+(d.cum[b+1]-d.cum[b]);
    for (int j=d.past_seqlens[b]/d.page_size;j<=(post_b-1)/d.page_size;++j) {
      const int lo=max(0,d.past_seqlens[b]-j*d.page_size);
      const int hi=min(d.page_size,post_b-j*d.page_size);
      const int page=d.block_table[size_t(b)*d.table_columns+j];
      for (int c=0;c<=b;++c) {
        if (d.cum[c]==d.cum[c+1]) continue;
        const int post_c=d.past_seqlens[c]+(d.cum[c+1]-d.cum[c]);
        for (int k=d.past_seqlens[c]/d.page_size;k<=(post_c-1)/d.page_size;++k) {
          if (c==b && k>=j) break;
          if (page==d.block_table[size_t(c)*d.table_columns+k] &&
              max(lo,max(0,d.past_seqlens[c]-k*d.page_size)) < min(hi,min(d.page_size,post_c-k*d.page_size)))
            return HIP_PAGED_ATTENTION_WRITE_CONFLICT;
        }
      }
    }
  }
  return 0;
}

constexpr int kValidateThreads = 256;
constexpr int kValidateBatchCap = 256;
constexpr int kValidateSlotCap = 1024;
constexpr unsigned kFusedAppendBlocks = 128;
struct ValidateShared {
  int first, conflict;
  int err[kValidateBatchCap], len[kValidateBatchCap], past[kValidateBatchCap];
  int ppref[kValidateBatchCap+1], spref[kValidateBatchCap+1];
  int page[kValidateSlotCap];
  int2 span[kValidateSlotCap];
};

// Largest b in [0,batch) with pref[b] <= i (pref non-decreasing, pref[0]=0).
__device__ __forceinline__ int find_batch(const int *pref, int batch, int i) {
  int lo=0, hi=batch-1;
  while (lo<hi) { const int mid=(lo+hi+1)>>1; if (pref[mid]<=i) lo=mid; else hi=mid-1; }
  return lo;
}

// Block-cooperative validator: every thread of the block must call it. The
// result is bit-identical to the serial validator: the lowest failing batch
// reports its first failing check (cum, past, decode length, overflow, table,
// position, page); otherwise WRITE_CONFLICT if any pair of new-write slots
// overlaps, else 0. When publish is set, post[] is written over the same
// extent as the serial code and *status receives the code.
__device__ int validate_block(const hip_paged_attention_f16_desc &d, int32_t *post,
                              int32_t *status, bool publish, ValidateShared &s) {
  const int tid=threadIdx.x, nt=blockDim.x;
  if (d.cum[0]!=0 || d.cum[d.batch]!=d.tokens) {
    if (publish && !tid) *status=HIP_PAGED_ATTENTION_BAD_CUM;
    return HIP_PAGED_ATTENTION_BAD_CUM;
  }
  if (d.batch>kValidateBatchCap || d.table_columns>INT32_MAX/kValidateBatchCap) {
    __syncthreads();
    if (!tid) {
      int code=serial_validate(d, publish ? post : nullptr);
      if (!code) code=serial_conflict(d);
      if (publish) *status=code;
      s.first=code;
    }
    __syncthreads();
    return s.first;
  }
  if (!tid) { s.first=INT32_MAX; s.conflict=0; s.ppref[0]=0; s.spref[0]=0; }
  __syncthreads();
  const int ps=d.page_size;
  for (int b=tid;b<d.batch;b+=nt) {
    const int begin=d.cum[b], end=d.cum[b+1], past=d.past_seqlens[b];
    int err=0, len=0, pages=0, slots=0;
    if (begin<0 || end<begin || end>d.tokens) err=HIP_PAGED_ATTENTION_BAD_CUM;
    else if (past<0) err=HIP_PAGED_ATTENTION_BAD_PAST;
    else {
      const int q=end-begin;
      if (d.phase==HIP_PAGED_ATTENTION_DECODE && q>1) err=HIP_PAGED_ATTENTION_BAD_DECODE_LENGTH;
      else if (past>INT32_MAX-q) err=HIP_PAGED_ATTENTION_POST_OVERFLOW;
      else {
        len=past+q;
        const int need=len ? (len-1)/ps+1 : 0;
        if (need>d.table_columns) err=HIP_PAGED_ATTENTION_TABLE_TOO_SMALL;
        else if (q && d.do_rotary && len>d.max_position) err=HIP_PAGED_ATTENTION_BAD_POSITION;
        else if (q) { pages=need; slots=(len-1)/ps-past/ps+1; }
      }
    }
    s.err[b]=err; s.len[b]=len; s.past[b]=past;
    s.ppref[b+1]=pages; s.spref[b+1]=slots;
    if (err) atomicMin(&s.first,b);
  }
  __syncthreads();
  if (d.batch>1 && tid<warpSize) {
    int carry_p=0, carry_s=0;
    for (int base=0;base<d.batch;base+=warpSize) {
      const int b=base+tid+1;
      int vp=b<=d.batch ? s.ppref[b] : 0, vs=b<=d.batch ? s.spref[b] : 0;
      for (int o=1;o<warpSize;o<<=1) {
        const int tp=__shfl_up(vp,o), ts=__shfl_up(vs,o);
        if (tid>=o) { vp+=tp; vs+=ts; }
      }
      vp+=carry_p; vs+=carry_s;
      if (b<=d.batch) { s.ppref[b]=vp; s.spref[b]=vs; }
      carry_p=__shfl(vp,warpSize-1); carry_s=__shfl(vs,warpSize-1);
    }
  }
  __syncthreads();
  const int P=s.ppref[d.batch], W=s.spref[d.batch];
  const bool cached=W<=kValidateSlotCap;
  for (int i=tid;i<P;i+=nt) {
    const int b=d.batch==1 ? 0 : find_batch(s.ppref,d.batch,i);
    const int p=d.block_table[size_t(b)*d.table_columns+(i-s.ppref[b])];
    if (p<0 || p>=d.num_pages) atomicMin(&s.first,b);
  }
  if (cached) {
    for (int i=tid;i<W;i+=nt) {
      const int b=d.batch==1 ? 0 : find_batch(s.spref,d.batch,i);
      const int past=s.past[b], len=s.len[b];
      const int j=past/ps+(i-s.spref[b]);
      s.page[i]=d.block_table[size_t(b)*d.table_columns+j];
      s.span[i]=make_int2(max(0,past-j*ps), min(ps,len-j*ps));
    }
  }
  __syncthreads();
  const int first=s.first;
  int code=0;
  if (first!=INT32_MAX) {
    code=s.err[first] ? s.err[first] : HIP_PAGED_ATTENTION_BAD_PAGE;
  } else {
    if (cached) {
      const int lanes=warpSize, wave=tid/lanes, lane=tid%lanes, waves=(nt+lanes-1)/lanes;
      bool hit=false;
      for (int i=wave+1;i<W;i+=waves) {
        const int pg=s.page[i]; const int2 a=s.span[i];
        for (int k=lane;k<i;k+=lanes) {
          const int2 c=s.span[k];
          hit |= s.page[k]==pg && max(a.x,c.x)<min(a.y,c.y);
        }
      }
      if (hit) atomicExch(&s.conflict,1);
    } else if (!tid) {
      s.conflict=serial_conflict(d) ? 1 : 0;
    }
    __syncthreads();
    code=s.conflict ? HIP_PAGED_ATTENTION_WRITE_CONFLICT : 0;
  }
  if (publish) {
    const int last=first==INT32_MAX ? d.batch :
        (code==HIP_PAGED_ATTENTION_TABLE_TOO_SMALL || code==HIP_PAGED_ATTENTION_BAD_POSITION ||
         code==HIP_PAGED_ATTENTION_BAD_PAGE) ? first+1 : first;
    for (int b=tid;b<last;b+=nt) post[b]=s.len[b];
    if (!tid) *status=code;
  }
  return code;
}

// Keep the public native status contract; the runtime variant preserves an
// earlier graph error before any append or attention kernel may write.
__global__ __launch_bounds__(kValidateThreads) void validate_metadata(hip_paged_attention_f16_desc d, int32_t *post, int32_t *status) {
  __shared__ ValidateShared s;
  validate_block(d, post, status, true, s);
}
__global__ __launch_bounds__(kValidateThreads) void validate_metadata_checked(hip_paged_attention_f16_desc d, int32_t *post, int32_t *status) {
  __shared__ ValidateShared s;
  if (!threadIdx.x) s.first=*status;
  __syncthreads();
  if (s.first) return;
  __syncthreads();
  validate_block(d, post, status, true, s);
}

__device__ __forceinline__ hip_paged_attention_runtime_info runtime_summary(hip_paged_attention_f16_desc d, const int32_t *session_status) {
  hip_paged_attention_runtime_info info{};
  info.status = session_status ? *session_status : 0;
  info.min_kv = INT32_MAX;
  if (info.status) { return info; }
  if (d.cum[0] != 0 || d.cum[d.batch] != d.tokens) {
    info.status = HIP_PAGED_ATTENTION_BAD_CUM; return info;
  }
  for (int b = 0; b < d.batch; ++b) {
    const int begin = d.cum[b], end = d.cum[b + 1], past = d.past_seqlens[b];
    if (begin < 0 || end < begin || end > d.tokens) {
      info.status = HIP_PAGED_ATTENTION_BAD_CUM; break;
    }
    if (past < 0) { info.status = HIP_PAGED_ATTENTION_BAD_PAST; break; }
    const int queries = end - begin;
    if (past > INT32_MAX - queries) {
      info.status = HIP_PAGED_ATTENTION_POST_OVERFLOW; break;
    }
    info.max_queries = max(info.max_queries, queries);
    if (queries) {
      info.max_kv = max(info.max_kv, past + queries);
      info.min_kv = min(info.min_kv, past + queries);
    }
  }
  return info;
}

__global__ __launch_bounds__(kValidateThreads) void validate_runtime_metadata(hip_paged_attention_f16_desc d,
    int32_t *post, int32_t *status, hip_paged_attention_runtime_info *info,
    bool sticky, hip_paged_attention_runtime_info *snapshot) {
  __shared__ ValidateShared s;
  __shared__ int proceed;
  if (!threadIdx.x) {
    *info=runtime_summary(d,sticky?status:nullptr);
    proceed=0;
    if(info->status) *status=info->status;
    else {
      const int phase=info->max_queries<=1 ? HIP_PAGED_ATTENTION_DECODE : HIP_PAGED_ATTENTION_PREFILL;
      if(phase==HIP_PAGED_ATTENTION_PREFILL && d.head_dim==256 && d.local_window_size>0)
        *status=HIP_PAGED_ATTENTION_UNSUPPORTED;
      else proceed=1+phase;
    }
  }
  __syncthreads();
  if (proceed) {
    d.phase=static_cast<hip_paged_attention_phase_t>(proceed-1);
    validate_block(d,post,status,true,s);
  }
  if (!threadIdx.x) {
    info->status=*status;
    if(snapshot)*snapshot=*info;
  }
}

__global__ void rotate_append(hip_paged_attention_f16_desc d, GqaPagedArgs pg, __half *q_rotated) {
  if (*pg.status) return;
  const int half=d.head_dim/2;
  const size_t heads=(d.do_rotary?size_t(d.num_heads):0)+d.kv_num_heads;
  const size_t n=size_t(d.tokens)*heads*half;
  for (size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x) {
    const int c=int(i%half), h=int((i/half)%heads), t=int(i/(heads*half));
    const bool is_q=d.do_rotary && h<d.num_heads;
    int b=0; while (d.cum[b+1]<=t) ++b;
    const int p=d.past_seqlens[b]+(t-d.cum[b]);
    const int head=is_q ? h : h-(d.do_rotary?d.num_heads:0);
    const size_t source=(size_t(t)*(is_q ? d.num_heads : d.kv_num_heads)+head)*d.head_dim;
    const __half *input=static_cast<const __half*>(is_q ? d.q : d.k_new);
    __half a=input[source+c], z=input[source+c+half];
    if (d.do_rotary) {
      const size_t angle=size_t(p)*half+c;
      const float co=__half2float(static_cast<const __half*>(d.cos_cache)[angle]);
      const float si=__half2float(static_cast<const __half*>(d.sin_cache)[angle]);
      const float x=__half2float(a), y=__half2float(z);
      float a32=__fmaf_rn(-y,si,__fmul_rn(x,co));
      float z32=__fmaf_rn(x,si,__fmul_rn(y,co));
      // Materialize the FP32 rounding boundary before FP16 storage. Without
      // this barrier the backend can fold fma + trunc into a mixed FP16 FMA.
      asm("" : "+v"(a32), "+v"(z32));
      a=__float2half(a32);
      z=__float2half(z32);
    }
    __half *output=is_q ? q_rotated : static_cast<__half*>(d.k_pool);
    const size_t dest=is_q ? source : pg.offset(b,p,head,d.head_dim);
    output[dest+c]=a; output[dest+c+half]=z;
    if (!is_q) {
      const __half *v=static_cast<const __half*>(d.v_new);
      static_cast<__half*>(d.v_pool)[dest+c]=v[source+c];
      static_cast<__half*>(d.v_pool)[dest+c+half]=v[source+c+half];
    }
  }
}

// Fused validation + K/V append (no rotary). Every block recomputes the
// read-only validation (inputs never alias the written pools) so no grid-wide
// synchronization is needed; block 0 publishes post[]/status. A block appends
// its slice only when validation passed, so rejected calls leave pools intact.
// Each token's [G, D] K/V row is contiguous in both source and pool, so the
// copy moves exact 16-byte vectors (bit-identical to the scalar append).
__global__ __launch_bounds__(kValidateThreads) void validate_append(hip_paged_attention_f16_desc d,
    GqaPagedArgs pg, int32_t *post, int32_t *status, bool checked) {
  __shared__ ValidateShared s;
  if (checked) {
    if (!threadIdx.x) s.first=*status;
    __syncthreads();
    if (s.first) return;
    __syncthreads();
  }
  if (validate_block(d, post, status, blockIdx.x==0, s)) return;
  // Fast geometry bounds the final row count; divide D before multiplying
  // so the intermediate head-count product cannot wrap.
  const unsigned row=unsigned(d.kv_num_heads)*unsigned(d.head_dim/8);
  const size_t n=size_t(d.tokens)*row;
  const uint4 *kn=static_cast<const uint4*>(d.k_new), *vn=static_cast<const uint4*>(d.v_new);
  uint4 *kp=static_cast<uint4*>(d.k_pool), *vp=static_cast<uint4*>(d.v_pool);
  for (size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x) {
    const unsigned t=n<=UINT32_MAX ? unsigned(i)/row : unsigned(i/row);
    const unsigned c=unsigned(i-size_t(t)*row);
    int b=0; while (d.cum[b+1]<=int(t)) ++b;
    const int p=d.past_seqlens[b]+(int(t)-d.cum[b]);
    const size_t dest=pg.offset(b,p,0,d.head_dim)/8+c;
    const uint4 kv=kn[i], vv=vn[i];
    kp[dest]=kv; vp[dest]=vv;
  }
}

int mrope_layout(const hip_paged_attention_mrope_f16_desc &d, Layout &l) {
  if (d.page.do_rotary || d.page.rotary_interleaved)
    return HIP_PAGED_ATTENTION_UNSUPPORTED;
  if (d.rotary_dim <= 0 || (d.rotary_dim & 1) || d.rotary_dim > d.page.head_dim ||
      d.max_position <= 0 || d.section_t < 0 || d.section_h < 0 || d.section_w < 0 ||
      int64_t(d.section_t) + d.section_h + d.section_w != d.rotary_dim / 2 ||
      (d.mrope_layout != 0 && d.mrope_layout != 1) || !std::isfinite(d.rotary_scale))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  const int rc=layout(d.page,l,true);
  return rc ? rc : gqa_paged_fast_geometry(d.page) ? 0 : HIP_PAGED_ATTENTION_UNSUPPORTED;
}

int mrope_storage(const hip_paged_attention_mrope_f16_desc &d, const Layout &l,
                  void *workspace, size_t bytes) {
  if (!workspace || bytes < l.bytes) return HIP_PAGED_ATTENTION_WORKSPACE_TOO_SMALL;
  if (reinterpret_cast<uintptr_t>(workspace) % kAlignment)
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  size_t q_bytes, k_bytes, table_bytes, position_bytes, count;
  if (!mul(l.query_bytes, 2, q_bytes) || !mul(l.new_bytes, 2, k_bytes) ||
      !mul(size_t(d.max_position), size_t(d.rotary_dim / 2), count) ||
      !mul(count, sizeof(float), table_bytes) ||
      !mul(size_t(d.page.tokens), 3 * sizeof(int64_t), position_bytes))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  Range writes[4];
  if (!range(d.page.k_pool, l.pool_bytes, writes[0]) ||
      !range(d.page.v_pool, l.pool_bytes, writes[1]) ||
      !range(d.page.o, l.query_bytes, writes[2]) || !range(workspace, l.bytes, writes[3]))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  for (int i = 0; i < 4; ++i)
    if (writes[i].begin % (i == 3 ? kAlignment : 16))
      return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
    else
      for (int j = 0; j < i; ++j)
        if (overlaps(writes[i], writes[j])) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  const void *pointers[] = {d.q, d.k_new, d.page.v_new, d.page.block_table,
      d.page.cum, d.page.past_seqlens, d.position_ids, d.cos_cache, d.sin_cache};
  const size_t sizes[] = {q_bytes, k_bytes, l.new_bytes, l.table_bytes,
      (size_t(d.page.batch) + 1) * sizeof(int32_t), size_t(d.page.batch) * sizeof(int32_t),
      position_bytes, table_bytes, table_bytes};
  for (int i = 0; i < 9; ++i) {
    Range read;
    const size_t alignment = i < 3 ? 16 : i == 6 ? 8 : 4;
    if (!range(pointers[i], sizes[i], read) || read.begin % alignment)
      return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
    for (const auto &write : writes)
      if (overlaps(read, write)) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  }
  return HIP_PAGED_ATTENTION_SUCCESS;
}

__device__ __forceinline__ int mrope_stream_index(int column,
    const hip_paged_attention_mrope_f16_desc &d) {
  if (d.mrope_layout == 0)
    return column < d.section_t ? 0 : column < d.section_t + d.section_h ? 1 : 2;
  if (column % 3 == 1 && column < 3LL * d.section_h) return 1;
  if (column % 3 == 2 && column < 3LL * d.section_w) return 2;
  return 0;
}

// D determines pair indexing, not attention tiling. Keep the shared GQA
// arguments and dense kernel instantiations untouched. Query work requires
// no request search: explicit MRoPE ids already name every packed token.
template <int D>
__global__ void mrope_cast_append(hip_paged_attention_mrope_f16_desc d,
                                 GqaPagedArgs pg, __half *query) {
  if (*pg.status) return;
  constexpr int pairs = D / 2;
  const size_t query_pairs = size_t(d.page.tokens) * d.page.num_heads * pairs;
  const size_t work = query_pairs + size_t(d.page.tokens) * d.page.kv_num_heads * pairs;
  const int rotary_pairs = d.rotary_dim / 2;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < work; i += size_t(gridDim.x) * blockDim.x) {
    const bool is_query = i < query_pairs;
    const size_t pair = is_query ? i : i - query_pairs;
    const int column = int(pair % pairs);
    const size_t token_head = pair / pairs;
    const int heads = is_query ? d.page.num_heads : d.page.kv_num_heads;
    const int token = int(token_head / heads);
    const size_t source = token_head * D;
    const float *input = (is_query ? d.q : d.k_new) + source;
    size_t destination = source;
    if (!is_query) {
      int b = 0;
      while (d.page.cum[b + 1] <= token) ++b;
      const int position = d.page.past_seqlens[b] + token - d.page.cum[b];
      destination = pg.offset(b, position, int(token_head % heads), D);
    }
    __half *output = (is_query ? query : static_cast<__half *>(d.page.k_pool)) + destination;
    if (column < rotary_pairs) {
      const float x = input[column], y = input[column + rotary_pairs];
      float first = x, second = y;
      const int stream = mrope_stream_index(column, d);
      const int64_t position = d.position_ids[size_t(stream) * d.page.tokens + token];
      if (position >= 0 && position < d.max_position) {
        const size_t angle = size_t(position) * rotary_pairs + column;
        const float co = d.cos_cache[angle] * d.rotary_scale;
        const float si = d.sin_cache[angle] * d.rotary_scale;
        // Match the standalone FP32 MRoPE contraction order. Merely writing
        // equivalent expressions lets instruction selection contract the other
        // product, which can cross an FP16 rounding midpoint after fusion.
        float y_sin = y * si, y_cos = y * co;
        asm("" : "+v"(y_sin), "+v"(y_cos));
        first = fmaf(x, co, -y_sin);
        second = fmaf(x, si, y_cos);
      }
      // The removed FP32 MRoPE tensor was a rounding boundary. Preserve it
      // before truncating to FP16, rather than contracting into a half FMA.
      asm("" : "+v"(first), "+v"(second));
      output[column] = __float2half_rn(first);
      output[column + rotary_pairs] = __float2half_rn(second);
    } else {
      const int channel = d.rotary_dim + 2 * (column - rotary_pairs);
      const float2 value = *reinterpret_cast<const float2 *>(input + channel);
      *reinterpret_cast<__half2 *>(output + channel) = __floats2half2_rn(value.x, value.y);
    }
    if (!is_query) {
      const size_t channel = size_t(column) * 2;
      *reinterpret_cast<__half2 *>(static_cast<__half *>(d.page.v_pool) + destination + channel) =
          *reinterpret_cast<const __half2 *>(static_cast<const __half *>(d.page.v_new) + source + channel);
    }
  }
}
} // namespace

extern "C" HIP_KERNEL_API int hip_paged_attention_f16_workspace_size(
    const hip_paged_attention_f16_desc *desc, size_t *bytes) {
  if (!desc || !bytes) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  *bytes=0; Layout l; const int rc=layout(*desc,l);
  if (!rc) *bytes=l.bytes;
  return rc;
}

namespace {
__global__ void copy_cache_guarded(const uint4 *key, const uint4 *value,
    uint4 *key_out, uint4 *value_out, size_t count, const int32_t *status) {
  if (*status) return;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += size_t(gridDim.x) * blockDim.x) {
    if (key != key_out) key_out[i] = key[i];
    if (value != value_out) value_out[i] = value[i];
  }
}
} // namespace

extern "C" HIP_KERNEL_API int hip_paged_attention_copy_cache_checked(
    void *stream, const void *key, const void *value, void *key_out,
    void *value_out, size_t bytes, int32_t *status) {
  if (key == key_out && value == value_out) return 0;
  if (!status || !bytes || bytes % sizeof(uint4))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  Range sources[2], targets[2];
  const void *src[] = {key, value};
  const void *dst[] = {key_out, value_out};
  for (int i = 0; i < 2; ++i)
    if (!range(src[i], bytes, sources[i]) || !range(dst[i], bytes, targets[i]) ||
        sources[i].begin % 16 || targets[i].begin % 16)
      return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  if (overlaps(targets[0], targets[1])) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j)
      if (!(i == j && src[i] == dst[j]) && overlaps(sources[i], targets[j]))
        return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  const size_t count = bytes / sizeof(uint4);
  const unsigned blocks = unsigned(std::min<size_t>(65535, (count + 255) / 256));
  copy_cache_guarded<<<blocks, 256, 0, static_cast<hipStream_t>(stream)>>>(
      static_cast<const uint4 *>(key), static_cast<const uint4 *>(value),
      static_cast<uint4 *>(key_out), static_cast<uint4 *>(value_out), count, status);
  return hipGetLastError() == hipSuccess ? 0 : HIP_PAGED_ATTENTION_HIP_ERROR;
}

static int configured_impl(void *stream_ptr,
    const hip_paged_attention_f16_desc *desc, void *workspace, size_t workspace_bytes, const GqaPagedConfig *config, size_t config_size, int32_t *session_status,
    const void *key_cache_source = nullptr, const void *value_cache_source = nullptr,
    hip_paged_attention_runtime_info *runtime_info = nullptr,
    const GqaPagedConfig *other_config = nullptr,
    hip_paged_attention_runtime_info *snapshot = nullptr,
    bool adaptive_decode = false, bool other_adaptive_decode = false) {
  if (!desc) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  auto sizing=*desc;
  if(runtime_info && sizing.head_dim==256 && sizing.local_window_size>0) sizing.local_window_size=-1;
  Layout l; int rc=layout(sizing,l); if(rc) return rc;
  if(config && config_size!=sizeof(GqaPagedConfig)) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  const bool fast=gqa_paged_fast_geometry(*desc);
  const GqaPagedConfig selected=config ? *config : fast ? gqa_paged_default(*desc) : GqaPagedConfig{};
  if(fast ? !gqa_paged_config_valid(sizing,selected) :
     (selected.splits||selected.bkv||selected.hb||selected.qw||selected.mt||selected.nd))
    return HIP_PAGED_ATTENTION_UNSUPPORTED;
  last_config=selected;last_config_valid=true;
  if(!desc->tokens) return HIP_PAGED_ATTENTION_SUCCESS;
  rc=storage(*desc,l,workspace,workspace_bytes); if (rc) return rc;
  const auto stream=static_cast<hipStream_t>(stream_ptr);
  auto *base=static_cast<unsigned char*>(workspace);
  auto *post=reinterpret_cast<int32_t*>(base+l.post);
  auto *status=session_status ? session_status : reinterpret_cast<int32_t*>(base);
  auto *q_rotated=reinterpret_cast<__half*>(base+l.query);
  GqaPagedArgs pg={desc->block_table,desc->cum,desc->past_seqlens,post,status,
                        desc->page_size,desc->table_columns,desc->kv_num_heads,gqa_paged_page_shift(desc->page_size)};
  (void)hipGetLastError();
  pg.runtime_info=runtime_info; pg.runtime_adaptive_decode=adaptive_decode;
  // Each active request can add at most two boundary pages to ceil(T/S).
  // W <= T as well: each written page contains at least one new token.
  // Keep a single validator launch whenever its serial fallback is needed;
  // repeating the fallback in every append block would amplify its cost.
  const int64_t active_bound=std::min(desc->batch,desc->tokens);
  const int64_t slot_bound=std::min<int64_t>(desc->tokens,
      (int64_t(desc->tokens)+desc->page_size-1)/desc->page_size+2*active_bound-1);
  const bool cooperative=desc->batch<=kValidateBatchCap &&
      desc->table_columns<=INT32_MAX/kValidateBatchCap && slot_bound<=kValidateSlotCap;
  if (fast && cooperative && !desc->do_rotary && !runtime_info && !key_cache_source) {
    const size_t vectors=size_t(desc->tokens)*desc->kv_num_heads*(desc->head_dim/8);
    const unsigned blocks=unsigned(std::min<size_t>(kFusedAppendBlocks,(vectors+kValidateThreads-1)/kValidateThreads));
    validate_append<<<blocks,kValidateThreads,0,stream>>>(*desc,pg,post,status,session_status!=nullptr);
    if (hipGetLastError()!=hipSuccess) return HIP_PAGED_ATTENTION_HIP_ERROR;
    rc=gqa_paged_attention_f16_launch(stream_ptr,*desc,desc->q,reinterpret_cast<float*>(base+l.partial),pg,selected);
    if(!rc && other_config) {
      auto other=*desc; other.phase=desc->phase==HIP_PAGED_ATTENTION_DECODE?HIP_PAGED_ATTENTION_PREFILL:HIP_PAGED_ATTENTION_DECODE;
      auto other_pg=pg;other_pg.runtime_adaptive_decode=other_adaptive_decode;
      rc=gqa_paged_attention_f16_launch(stream_ptr,other,desc->q,reinterpret_cast<float*>(base+l.partial),other_pg,*other_config);
    }
    return rc ? HIP_PAGED_ATTENTION_HIP_ERROR : HIP_PAGED_ATTENTION_SUCCESS;
  }
  if (runtime_info) validate_runtime_metadata<<<1,kValidateThreads,0,stream>>>(*desc,post,status,runtime_info,session_status!=nullptr,snapshot);
  else if (session_status) validate_metadata_checked<<<1,kValidateThreads,0,stream>>>(*desc,post,status);
  else validate_metadata<<<1,kValidateThreads,0,stream>>>(*desc,post,status);
  if (hipGetLastError()!=hipSuccess) return HIP_PAGED_ATTENTION_HIP_ERROR;
  if (key_cache_source) {
    rc = hip_paged_attention_copy_cache_checked(stream_ptr, key_cache_source, value_cache_source,
        desc->k_pool, desc->v_pool, l.pool_bytes, status);
    if (rc) return rc;
  }
  if (!fast) return paged_attention_generic::launch(stream_ptr,*desc,status);
  const size_t pairs=desc->do_rotary?l.append_pairs:size_t(desc->tokens)*desc->kv_num_heads*(desc->head_dim/2);
  const unsigned blocks=unsigned(std::min<size_t>(65535,(pairs+255)/256));
  rotate_append<<<blocks,256,0,stream>>>(*desc,pg,q_rotated);
  if (hipGetLastError()!=hipSuccess) return HIP_PAGED_ATTENTION_HIP_ERROR;
  rc=gqa_paged_attention_f16_launch(stream_ptr,*desc,desc->do_rotary ? q_rotated : desc->q,
                                  reinterpret_cast<float*>(base+l.partial),pg,selected);
  if(!rc && other_config) {
    auto other=*desc; other.phase=desc->phase==HIP_PAGED_ATTENTION_DECODE?HIP_PAGED_ATTENTION_PREFILL:HIP_PAGED_ATTENTION_DECODE;
    auto other_pg=pg;other_pg.runtime_adaptive_decode=other_adaptive_decode;
    rc=gqa_paged_attention_f16_launch(stream_ptr,other,desc->do_rotary?q_rotated:desc->q,
        reinterpret_cast<float*>(base+l.partial),other_pg,*other_config);
  }
  return rc ? HIP_PAGED_ATTENTION_HIP_ERROR : HIP_PAGED_ATTENTION_SUCCESS;
}

extern "C" HIP_KERNEL_API int hip_paged_attention_f16_configured_v2(void *stream_ptr,
    const hip_paged_attention_f16_desc *desc, void *workspace, size_t workspace_bytes,
    const GqaPagedConfig *config, size_t config_size) {
  return configured_impl(stream_ptr, desc, workspace, workspace_bytes, config, config_size, nullptr);
}

extern "C" HIP_KERNEL_API int hip_paged_attention_f16_configured(void *stream_ptr,
    const hip_paged_attention_f16_desc *desc, void *workspace, size_t workspace_bytes,
    const hip_paged_attention_f16_config *config) {
  if(!desc) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  if(!config) return hip_paged_attention_f16_configured_v2(stream_ptr,desc,workspace,workspace_bytes,nullptr,0);
  if(desc->phase==HIP_PAGED_ATTENTION_DECODE&&config->splits==0)return HIP_PAGED_ATTENTION_UNSUPPORTED;
  const auto converted=gqa_paged_legacy(*desc,*config);
  return hip_paged_attention_f16_configured_v2(stream_ptr,desc,workspace,workspace_bytes,&converted,sizeof(converted));
}
extern "C" HIP_KERNEL_API int hip_paged_attention_f16(void *stream_ptr,
    const hip_paged_attention_f16_desc *desc, void *workspace, size_t workspace_bytes) {
  return hip_paged_attention_f16_configured_v2(stream_ptr,desc,workspace,workspace_bytes,nullptr,0);
}

extern "C" HIP_KERNEL_API int hip_paged_attention_f16_last_config_v2(GqaPagedConfig* config,size_t config_size) {
  if(!config||config_size!=sizeof(GqaPagedConfig)||!last_config_valid) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  *config=last_config;return HIP_PAGED_ATTENTION_SUCCESS;
}

extern "C" HIP_KERNEL_API int hip_paged_attention_f16_prepare_v2(void* stream_ptr,
    const hip_paged_attention_f16_desc* desc,void* workspace,size_t workspace_bytes,
    GqaPagedConfig* config,size_t config_size) {
  if(!desc||!config||config_size!=sizeof(GqaPagedConfig))return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  Layout l;int rc=layout(*desc,l);if(rc)return rc;
  GqaPagedConfig selected=gqa_paged_fast_geometry(*desc)?gqa_paged_default(*desc):GqaPagedConfig{};
  rc=hip_paged_attention_f16_configured_v2(stream_ptr,desc,workspace,workspace_bytes,&selected,sizeof(selected));
  if(rc)return rc;
  if(!desc->tokens||!gqa_paged_fast_geometry(*desc)){*config=selected;return HIP_PAGED_ATTENTION_SUCCESS;}
  const auto stream=static_cast<hipStream_t>(stream_ptr);
  int32_t status=0;
  if(hipMemcpyAsync(&status,workspace,sizeof(status),hipMemcpyDeviceToHost,stream)!=hipSuccess||
     hipStreamSynchronize(stream)!=hipSuccess)return HIP_PAGED_ATTENTION_HIP_ERROR;
  if(!status){
    auto* base=static_cast<unsigned char*>(workspace);
    const GqaPagedArgs pg={desc->block_table,desc->cum,desc->past_seqlens,
      reinterpret_cast<int32_t*>(base+l.post),reinterpret_cast<int32_t*>(base),
      desc->page_size,desc->table_columns,desc->kv_num_heads,gqa_paged_page_shift(desc->page_size)};
    rc=gqa_paged_attention_f16_tune(stream_ptr,*desc,desc->do_rotary?base+l.query:desc->q,
      reinterpret_cast<float*>(base+l.partial),pg,&selected);
    if(rc)return rc;
  }
  *config=selected;return HIP_PAGED_ATTENTION_SUCCESS;
}

extern "C" HIP_KERNEL_API int hip_paged_attention_mrope_f16_workspace_size(
    const hip_paged_attention_mrope_f16_desc *desc, size_t *bytes) {
  if (!desc || !bytes) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  *bytes = 0;
  Layout l;
  const int rc = mrope_layout(*desc, l);
  if (!rc) *bytes = l.bytes;
  return rc;
}

static int mrope_configured_impl(
    void *stream_ptr, const hip_paged_attention_mrope_f16_desc *desc,
    void *workspace, size_t workspace_bytes, const GqaPagedConfig *config,
    size_t config_size, int32_t *session_status,
    const void *key_cache_source = nullptr, const void *value_cache_source = nullptr,
    hip_paged_attention_runtime_info *runtime_info = nullptr,
    const GqaPagedConfig *other_config = nullptr,
    hip_paged_attention_runtime_info *snapshot = nullptr,
    bool adaptive_decode = false, bool other_adaptive_decode = false) {
  if (!desc) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  Layout l;
  auto sizing=*desc;
  if(runtime_info && sizing.page.head_dim==256 && sizing.page.local_window_size>0) sizing.page.local_window_size=-1;
  int rc = mrope_layout(sizing, l);
  if (rc) return rc;
  if (config && config_size != sizeof(GqaPagedConfig)) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  const auto selected = config ? *config : gqa_paged_default(desc->page);
  if (!gqa_paged_config_valid(sizing.page, selected)) return HIP_PAGED_ATTENTION_UNSUPPORTED;
  last_config = selected; last_config_valid = true;
  if (!desc->page.tokens) return HIP_PAGED_ATTENTION_SUCCESS;
  rc = mrope_storage(*desc, l, workspace, workspace_bytes);
  if (rc) return rc;
  const auto stream = static_cast<hipStream_t>(stream_ptr);
  auto *base = static_cast<unsigned char *>(workspace);
  const auto &p = desc->page;
  auto *status = session_status ? session_status : reinterpret_cast<int32_t *>(base);
  auto *post = reinterpret_cast<int32_t *>(base + l.post);
  GqaPagedArgs pg = {p.block_table, p.cum, p.past_seqlens, post, status,
      p.page_size, p.table_columns, p.kv_num_heads, gqa_paged_page_shift(p.page_size)};
  (void)hipGetLastError();
  pg.runtime_info=runtime_info; pg.runtime_adaptive_decode=adaptive_decode;
  if (runtime_info) validate_runtime_metadata<<<1,kValidateThreads,0,stream>>>(p,post,status,runtime_info,session_status!=nullptr,snapshot);
  else if (session_status) validate_metadata_checked<<<1,kValidateThreads,0,stream>>>(p, post, status);
  else validate_metadata<<<1,kValidateThreads,0,stream>>>(p, post, status);
  if (hipGetLastError() != hipSuccess) return HIP_PAGED_ATTENTION_HIP_ERROR;
  if (key_cache_source) {
    rc = hip_paged_attention_copy_cache_checked(stream_ptr, key_cache_source, value_cache_source,
        p.k_pool, p.v_pool, l.pool_bytes, status);
    if (rc) return rc;
  }
  const unsigned blocks = unsigned(std::min<size_t>(65535, (l.append_pairs + 255) / 256));
  auto *query = reinterpret_cast<__half *>(base + l.query);
  switch (p.head_dim) {
#define MROPE_D(D_) case D_: mrope_cast_append<D_><<<blocks, 256, 0, stream>>>(*desc, pg, query); break
    MROPE_D(64); MROPE_D(96); MROPE_D(128); MROPE_D(256);
#undef MROPE_D
  }
  if (hipGetLastError() != hipSuccess) return HIP_PAGED_ATTENTION_HIP_ERROR;
  rc = gqa_paged_attention_f16_launch(stream_ptr, p, query,
      reinterpret_cast<float *>(base + l.partial), pg, selected);
  if(!rc && other_config) {
    auto other=p; other.phase=p.phase==HIP_PAGED_ATTENTION_DECODE?HIP_PAGED_ATTENTION_PREFILL:HIP_PAGED_ATTENTION_DECODE;
    auto other_pg=pg;other_pg.runtime_adaptive_decode=other_adaptive_decode;
    rc=gqa_paged_attention_f16_launch(stream_ptr,other,query,reinterpret_cast<float*>(base+l.partial),other_pg,*other_config);
  }
  return rc ? HIP_PAGED_ATTENTION_HIP_ERROR : HIP_PAGED_ATTENTION_SUCCESS;
}

extern "C" HIP_KERNEL_API int hip_paged_attention_mrope_f16_configured_v1(
    void *stream_ptr, const hip_paged_attention_mrope_f16_desc *desc,
    void *workspace, size_t workspace_bytes, const GqaPagedConfig *config, size_t config_size) {
  return mrope_configured_impl(stream_ptr, desc, workspace, workspace_bytes,
                                config, config_size, nullptr);
}

extern "C" HIP_KERNEL_API int hip_paged_attention_mrope_f16_prepare_v1(
    void *stream_ptr, const hip_paged_attention_mrope_f16_desc *desc,
    void *workspace, size_t workspace_bytes, GqaPagedConfig *config, size_t config_size) {
  if (!desc || !config || config_size != sizeof(GqaPagedConfig))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  Layout l;
  int rc = mrope_layout(*desc, l);
  if (rc) return rc;
  auto selected = gqa_paged_default(desc->page);
  rc = hip_paged_attention_mrope_f16_configured_v1(stream_ptr, desc, workspace,
                                                 workspace_bytes, &selected, sizeof(selected));
  if (rc) return rc;
  if (desc->page.tokens) {
    const auto stream = static_cast<hipStream_t>(stream_ptr);
    int32_t status = 0;
    if (hipMemcpyAsync(&status, workspace, sizeof(status), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) return HIP_PAGED_ATTENTION_HIP_ERROR;
    if (!status) {
      auto *base = static_cast<unsigned char *>(workspace);
      const auto &p = desc->page;
      const GqaPagedArgs pg = {p.block_table, p.cum, p.past_seqlens,
          reinterpret_cast<int32_t *>(base + l.post), reinterpret_cast<int32_t *>(base),
          p.page_size, p.table_columns, p.kv_num_heads, gqa_paged_page_shift(p.page_size)};
      rc = gqa_paged_attention_f16_tune(stream_ptr, p, base + l.query,
          reinterpret_cast<float *>(base + l.partial), pg, &selected);
      if (rc) return rc;
    }
  }
  *config = selected;
  return HIP_PAGED_ATTENTION_SUCCESS;
}

namespace {
// The native workspace remains unchanged. Compatibility metadata occupies a
// separate tail, so device-resident inputs need neither copies nor a gather.
struct RuntimeLayout {
  size_t native_bytes = 0, bytes = 0, info = 0, cum = 0, past = 0, table = 0;
};
static_assert(sizeof(hip_paged_attention_runtime_info) <= 64,
              "RuntimeState reserves one cache line for mapped Page information");
int runtime_layout(hip_paged_attention_f16_desc d, RuntimeLayout &r,
    const hip_paged_attention_mrope_f16_desc *mrope = nullptr) {
  if (d.tokens <= 0 || d.do_rotary || d.rotary_interleaved || d.softcap != 0)
    return HIP_PAGED_ATTENTION_UNSUPPORTED;
  d.phase = HIP_PAGED_ATTENTION_PREFILL;
  d.local_window_size = -1; // Size upper bound, not the requested mask.
  auto size_layout = [&](Layout &result) {
    if (!mrope) return layout(d, result);
    auto fused = *mrope;
    fused.page = d;
    return mrope_layout(fused, result);
  };
  Layout prefill, decode;
  int rc = size_layout(prefill);
  if (rc) return rc;
  d.phase = HIP_PAGED_ATTENTION_DECODE;
  const int decode_rc = size_layout(decode);
  r.native_bytes = std::max(prefill.bytes, decode_rc ? size_t(0) : decode.bytes);
  size_t cursor = r.native_bytes, ignored, table_bytes;
  if (!mul(size_t(d.batch), size_t(d.table_columns) * sizeof(int32_t), table_bytes) ||
      !region(sizeof(hip_paged_attention_runtime_info), cursor, r.info) ||
      !region((size_t(d.batch) + 1) * sizeof(int32_t), cursor, r.cum) ||
      !region(size_t(d.batch) * sizeof(int32_t), cursor, r.past) ||
      !region(table_bytes, cursor, r.table) || !region(0, cursor, ignored))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  r.bytes = cursor;
  return 0;
}

__global__ void collect_runtime_info(hip_paged_attention_f16_desc d,
    const int32_t *session_status, hip_paged_attention_runtime_info *out,
    hip_paged_attention_runtime_info *snapshot=nullptr) {
  if (threadIdx.x || blockIdx.x) return;
  const auto info=runtime_summary(d,session_status);
  *out=info;if(snapshot)*snapshot=info;
}

__global__ void latch_status(int32_t *status, int code) {
  if (!threadIdx.x && !blockIdx.x && !*status) *status = code;
}

int stage_runtime_metadata(hipStream_t stream, const int32_t *input, size_t bytes,
    int32_t *staging, const int32_t **effective) {
  if (!input || reinterpret_cast<uintptr_t>(input) % alignof(int32_t))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  // Preserve the upstream host/device metadata contract without three pointer
  // classification calls. Copies are asynchronous and ordered on this stream.
  if (hipMemcpyAsync(staging, input, bytes, hipMemcpyDefault, stream) != hipSuccess)
    return HIP_PAGED_ATTENTION_HIP_ERROR;
  *effective = staging;
  return 0;
}

// Stream-scoped scalar configuration families, with an independently owned
// completion snapshot. No request/workspace/cache pointers are retained.
struct RuntimeConfig : hipdnn_ep::PagedAttentionResult {
  bool adaptive_decode=false;
  RuntimeConfig()=default;
  RuntimeConfig(const hipdnn_ep::PagedAttentionResult &value) : hipdnn_ep::PagedAttentionResult(value) {}
};
struct RuntimeSelection {
  hip_paged_attention_runtime_info *host=nullptr,*device=nullptr;
  hipEvent_t event=nullptr;
  bool pending=false, observed=false;
  hip_paged_attention_runtime_info completed{};
  std::map<std::string,RuntimeConfig> classes;
  std::string key,source;
  ~RuntimeSelection() {
    if(pending && event) (void)hipEventSynchronize(event);
    if(event) (void)hipEventDestroy(event);
    if(host) (void)hipHostFree(host);
  }
  int init() {
    if(hipHostMalloc(&host,sizeof(*host),hipHostMallocMapped)!=hipSuccess ||
       hipHostGetDevicePointer(reinterpret_cast<void**>(&device),host,0)!=hipSuccess ||
       hipEventCreateWithFlags(&event,hipEventDisableTiming)!=hipSuccess)
      return HIP_PAGED_ATTENTION_HIP_ERROR;
    return 0;
  }
  int poll() {
    if(!pending)return 0;
    const auto rc=hipEventQuery(event);
    if(rc==hipErrorNotReady)return 0;
    if(rc!=hipSuccess)return HIP_PAGED_ATTENTION_HIP_ERROR;
    completed=*host; observed=true; pending=false;
    return 0;
  }
};
thread_local std::map<std::string,std::unique_ptr<RuntimeSelection>> runtime_selections;
constexpr size_t kRuntimeConfigCapacity=256;
thread_local const char *runtime_last_key = nullptr;
thread_local const char *runtime_last_source = nullptr;
}

extern "C" HIP_KERNEL_API const char *hip_paged_attention_runtime_last_key() {
  return runtime_last_key;
}

extern "C" HIP_KERNEL_API const char *hip_paged_attention_runtime_last_source() {
  return runtime_last_source;
}

extern "C" HIP_KERNEL_API int hip_paged_attention_latch_status(
    void *stream_ptr, int32_t *session_status, int code) {
  if (!code) return 0;
  if (!session_status) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  latch_status<<<1, 1, 0, static_cast<hipStream_t>(stream_ptr)>>>(session_status, code);
  return hipGetLastError() == hipSuccess ? 0 : HIP_PAGED_ATTENTION_HIP_ERROR;
}

static int runtime_impl(
    void *stream_ptr, const hip_paged_attention_f16_desc *input,
    void *workspace, size_t workspace_bytes,
    hip_paged_attention_runtime_info *host_info,
    hip_paged_attention_runtime_info *device_info, int32_t *session_status,
    bool stage_metadata_inputs,
    const hip_paged_attention_mrope_f16_desc *mrope_input = nullptr,
    const void *key_cache_source = nullptr, const void *value_cache_source = nullptr) {
  runtime_last_key = nullptr;
  runtime_last_source = nullptr;
  if (!input || (bool(host_info) != bool(device_info)))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  if (!input->tokens) return 0;
  hip_paged_attention_f16_desc d = *input;
  RuntimeLayout runtime;
  int rc = runtime_layout(d, runtime, mrope_input);
  if (rc) return rc;
  if (!workspace || workspace_bytes < runtime.bytes)
    return HIP_PAGED_ATTENTION_WORKSPACE_TOO_SMALL;
  if (reinterpret_cast<uintptr_t>(workspace) % kAlignment)
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  // Reject scratch aliasing before staging metadata or writing the summary.
  // The ordinary native storage check below covers the active compute region;
  // this additional check also protects the compatibility staging tail.
  hip_paged_attention_f16_desc sizing = d;
  sizing.phase = HIP_PAGED_ATTENTION_PREFILL;
  sizing.local_window_size = -1;
  Layout sizes;
  hip_paged_attention_mrope_f16_desc fused{};
  if (mrope_input) {
    fused = *mrope_input;
    fused.page = sizing;
    rc = mrope_layout(fused, sizes);
  } else {
    rc = layout(sizing, sizes);
  }
  if (rc) return rc;
  // Include the entire staging tail in the existing read/write alias checks.
  sizes.bytes = runtime.bytes;
  rc = mrope_input ? mrope_storage(fused, sizes, workspace, workspace_bytes)
                   : storage(sizing, sizes, workspace, workspace_bytes);
  if (rc) return rc;
  if (key_cache_source) {
    Range scratch, source, output_range;
    if (!range(workspace, runtime.bytes, scratch) ||
        !range(d.o, sizes.query_bytes, output_range))
      return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
    for (const void *p : {key_cache_source, value_cache_source})
      if (!range(p, sizes.pool_bytes, source) || overlaps(scratch, source) ||
          overlaps(output_range, source))
        return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  }
  auto *base = static_cast<unsigned char *>(workspace);
  const auto stream = static_cast<hipStream_t>(stream_ptr);
  // Compiled HIP compute operands already satisfy the device-accessible
  // metadata contract. Only the legacy native entry accepts host metadata.
  if (stage_metadata_inputs) {
    rc = stage_runtime_metadata(stream, d.cum, (size_t(d.batch) + 1) * sizeof(int32_t),
        reinterpret_cast<int32_t *>(base + runtime.cum), &d.cum);
    if (!rc) rc = stage_runtime_metadata(stream, d.past_seqlens, size_t(d.batch) * sizeof(int32_t),
        reinterpret_cast<int32_t *>(base + runtime.past), &d.past_seqlens);
    if (!rc) rc = stage_runtime_metadata(stream, d.block_table,
        size_t(d.batch) * d.table_columns * sizeof(int32_t),
        reinterpret_cast<int32_t *>(base + runtime.table), &d.block_table);
    if (rc) return rc;
  }
  // The supplied mapped RuntimeState slots are retained by the ABI but are
  // never read as live GPU hints. Device phase control uses workspace storage;
  // host tuning snapshots use an event-owned allocation with no later writer.
  auto *current=reinterpret_cast<hip_paged_attention_runtime_info*>(base+runtime.info);
  const char *mode=std::getenv("HIPDNN_PAGED_ATTENTION_AUTOTUNE_MODE");
  const bool online=mode && std::strcmp(mode,"online")==0;
  if(mode && *mode && !online && std::strcmp(mode,"lookup") && std::strcmp(mode,"auto"))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  int device=0;
  if(hipGetDevice(&device)!=hipSuccess)return HIP_PAGED_ATTENTION_HIP_ERROR;
  const bool ambiguous=d.tokens>1 && d.tokens<=d.batch;
  d.phase=d.tokens==1 ? HIP_PAGED_ATTENTION_DECODE : HIP_PAGED_ATTENTION_PREFILL;
  fused.page=d;
  char capacity_key[768];
  if(!hipdnn_ep::pagedRuntimeCapacityKey(capacity_key,sizeof(capacity_key),d,
      mrope_input?&fused:nullptr,online))return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  // The dispatch identity contains bounds, never current request maxima.
  const std::string private_key=std::to_string(device)+":"+std::to_string(reinterpret_cast<uintptr_t>(stream))+":"+capacity_key;
  auto entry=runtime_selections.find(private_key);
  if(entry==runtime_selections.end()) {
    if(runtime_selections.size()>=kRuntimeConfigCapacity)runtime_selections.erase(runtime_selections.begin());
    auto value=std::make_unique<RuntimeSelection>();
    rc=value->init();if(rc)return rc;
    value->key=capacity_key;
    entry=runtime_selections.emplace(private_key,std::move(value)).first;
  }
  auto &state=*entry->second;
  rc=state.poll();if(rc)return rc;
  auto class_key=[&](const hip_paged_attention_runtime_info &info) {
    return std::string(info.max_queries<=1?"decode:":"prefill:")+std::to_string(hipdnn_ep::pagedRuntimeKvClass(info.max_kv))+":q"+std::to_string(info.max_queries);
  };
  const std::string observed=state.observed?class_key(state.completed):"";
  auto cached=state.classes.find(observed);
  const bool warm=state.observed && cached!=state.classes.end();
  // Do not overwrite an in-flight snapshot. Query->copy->enqueue->record is
  // single-thread/stream ordered; event completion grants the sole host read.
  const bool snapshot=!state.pending;
  auto launch=[&](const GqaPagedConfig &config,const GqaPagedConfig *other=nullptr,bool adaptive=false,bool other_adaptive=false) {
    fused.page=d;
    return mrope_input
      ? mrope_configured_impl(stream_ptr,&fused,workspace,runtime.native_bytes,&config,sizeof(config),session_status,
          key_cache_source,value_cache_source,current,other,warm&&snapshot?state.device:nullptr,adaptive,other_adaptive)
      : configured_impl(stream_ptr,&d,workspace,runtime.native_bytes,&config,sizeof(config),session_status,
          key_cache_source,value_cache_source,current,other,warm&&snapshot?state.device:nullptr,adaptive,other_adaptive);
  };
  if(warm) {
    // Completed snapshots select a performance family only. The current GPU
    // summary selects writes, even after abrupt lengths or ragged phase changes.
    d.phase=ambiguous?(state.completed.max_queries<=1?HIP_PAGED_ATTENTION_DECODE:HIP_PAGED_ATTENTION_PREFILL):d.phase;
    auto sizing=d;
    if(sizing.head_dim==256 && sizing.local_window_size>0)sizing.local_window_size=-1;
    const bool fast=gqa_paged_fast_geometry(sizing);
    GqaPagedConfig config=cached->second.config;
    if(!fast)config={};
    else if(!gqa_paged_config_valid(sizing,config))config=gqa_paged_default(sizing);
    GqaPagedConfig other{};bool other_adaptive=false;
    if(ambiguous && fast) {
      auto other_desc=sizing;other_desc.phase=d.phase==HIP_PAGED_ATTENTION_DECODE?HIP_PAGED_ATTENTION_PREFILL:HIP_PAGED_ATTENTION_DECODE;
      other=gqa_paged_default(other_desc);
      const std::string prefix=other_desc.phase==HIP_PAGED_ATTENTION_DECODE?"decode:":"prefill:";
      const auto found=state.classes.find(prefix+std::to_string(hipdnn_ep::pagedRuntimeKvClass(state.completed.max_kv))+":q"+std::to_string(other_desc.phase==HIP_PAGED_ATTENTION_DECODE?1:d.tokens));
      if(found!=state.classes.end() && gqa_paged_config_valid(other_desc,found->second.config)){other=found->second.config;other_adaptive=found->second.adaptive_decode;}
    }
    runtime_last_key=state.key.c_str();runtime_last_source=cached->second.source.c_str();
    rc=launch(config,ambiguous&&fast?&other:nullptr,cached->second.adaptive_decode,other_adaptive);
    if(rc) { (void)hipStreamSynchronize(stream);return rc; }
    // The validator publishes the current summary; completion grants its
    // sole host reader before the next GPU writer can reuse this slot.
    if(snapshot) {
      if(hipEventRecord(state.event,stream)!=hipSuccess) {
        (void)hipStreamSynchronize(stream);return HIP_PAGED_ATTENTION_HIP_ERROR;
      }
      state.pending=true;
    }
    return 0;
  }
  collect_runtime_info<<<1,1,0,stream>>>(d,session_status,current,snapshot?state.device:nullptr);
  if(hipGetLastError()!=hipSuccess)return HIP_PAGED_ATTENTION_HIP_ERROR;
  if(snapshot) {
    if(hipEventRecord(state.event,stream)!=hipSuccess) {
      (void)hipStreamSynchronize(stream);return HIP_PAGED_ATTENTION_HIP_ERROR;
    }
    state.pending=true;
  }
  // First preparation or a newly observed length class may synchronize. This
  // is distinct from steady calls; previously measured classes are reused.
  hip_paged_attention_runtime_info info{};
  if(hipMemcpyAsync(&info,current,sizeof(info),hipMemcpyDeviceToHost,stream)!=hipSuccess ||
      hipStreamSynchronize(stream)!=hipSuccess)return HIP_PAGED_ATTENTION_HIP_ERROR;
  rc=state.poll();if(rc)return rc;
  if(info.status)return info.status;
  d.phase=info.max_queries<=1?HIP_PAGED_ATTENTION_DECODE:HIP_PAGED_ATTENTION_PREFILL;
  fused.page=d;
  Layout native;
  rc=mrope_input?mrope_layout(fused,native):layout(d,native);if(rc)return rc;
  char exact_key[768];
  if(!hipdnn_ep::pagedRuntimeKey(exact_key,sizeof(exact_key),d,info,mrope_input?&fused:nullptr,online))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  const auto identity=class_key(info);
  auto previous=state.classes.find(identity);
  if(previous!=state.classes.end()) {
    // Reuse the immutable class record without growing diagnostic strings
    // after errors or a completed-snapshot class change.
    state.source=previous->second.source;
    runtime_last_key=state.key.c_str();runtime_last_source=state.source.c_str();
    return launch(previous->second.config,nullptr,previous->second.adaptive_decode);
  }
  hipdnn_ep::PagedAttentionResult selected;
  if(!mrope_input && !gqa_paged_fast_geometry(d)) selected={{},"fallback:main-generic"};
  else {
    // Capacity aliases are explicitly different from legacy actual-length keys.
    char family_key[768];
    if(!hipdnn_ep::pagedRuntimeCapacityKey(family_key,sizeof(family_key),d,
        mrope_input?&fused:nullptr,online))return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
    selected=online?hipdnn_ep::PagedAttentionResult{gqa_paged_default(d),"online"}:hipdnn_ep::resolvePagedAttention(d,family_key);
    if(!online && selected.source.rfind("lookup:",0)!=0)selected=hipdnn_ep::resolvePagedAttention(d,exact_key);
    if(selected.source.rfind("lookup:",0)!=0) {
      selected.config=gqa_paged_default(d);
      rc=launch(selected.config);if(rc)return rc;
      auto *status=session_status?session_status:reinterpret_cast<int32_t*>(base);
      int32_t code=0;
      if(hipMemcpyAsync(&code,status,sizeof(code),hipMemcpyDeviceToHost,stream)!=hipSuccess ||
          hipStreamSynchronize(stream)!=hipSuccess)return HIP_PAGED_ATTENTION_HIP_ERROR;
      if(code)return code;
      GqaPagedArgs pg={d.block_table,d.cum,d.past_seqlens,reinterpret_cast<int32_t*>(base+native.post),status,
          d.page_size,d.table_columns,d.kv_num_heads,gqa_paged_page_shift(d.page_size)};
      pg.runtime_adaptive_decode=true;
      rc=gqa_paged_attention_f16_tune(stream_ptr,d,mrope_input?base+native.query:d.q,
          reinterpret_cast<float*>(base+native.partial),pg,&selected.config);
      if(rc)return rc;
      selected.source+="->autotune:runtime-prepare";
      if(state.classes.size()>=kRuntimeConfigCapacity && !state.classes.count(identity))state.classes.erase(state.classes.begin());
      state.classes[identity]=selected;
      state.classes[identity].adaptive_decode=d.phase==HIP_PAGED_ATTENTION_DECODE;
      if(state.classes[identity].adaptive_decode)state.classes[identity].source+="->gpu-adaptive-cap";
      state.classes[identity].source+="->runtime-capacity-steady";
      state.source=selected.source;runtime_last_key=state.key.c_str();runtime_last_source=state.source.c_str();
      last_config=selected.config;last_config_valid=true;
      rc=gqa_paged_attention_f16_launch(stream_ptr,d,mrope_input?base+native.query:d.q,
          reinterpret_cast<float*>(base+native.partial),pg,selected.config);
      return rc?HIP_PAGED_ATTENTION_HIP_ERROR:0;
    }
  }
  if(state.classes.size()>=kRuntimeConfigCapacity && !state.classes.count(identity))state.classes.erase(state.classes.begin());
  state.classes[identity]=selected;
  state.classes[identity].adaptive_decode=false;
  state.classes[identity].source+="->runtime-capacity-steady";
  state.source=selected.source;runtime_last_key=state.key.c_str();runtime_last_source=state.source.c_str();
  return launch(selected.config);

}

extern "C" HIP_KERNEL_API int hip_paged_attention_f16_runtime(
    void *stream_ptr, const hip_paged_attention_f16_desc *input,
    void *workspace, size_t workspace_bytes,
    hip_paged_attention_runtime_info *host_info,
    hip_paged_attention_runtime_info *device_info, int32_t *session_status,
    const void *key_cache_source, const void *value_cache_source) {
  return runtime_impl(stream_ptr, input, workspace, workspace_bytes,
                      host_info, device_info, session_status, false, nullptr, key_cache_source, value_cache_source);
}

extern "C" HIP_KERNEL_API int hip_paged_attention_mrope_f16_runtime_workspace_size(
    const hip_paged_attention_mrope_f16_desc *desc, size_t *bytes) {
  if (!desc || !bytes) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  *bytes = 0;
  if (!desc->page.tokens) return 0;
  RuntimeLayout runtime;
  const int rc = runtime_layout(desc->page, runtime, desc);
  if (!rc) *bytes = runtime.bytes;
  return rc;
}

extern "C" HIP_KERNEL_API int hip_paged_attention_mrope_f16_runtime(
    void *stream, const hip_paged_attention_mrope_f16_desc *desc,
    void *workspace, size_t workspace_bytes,
    hip_paged_attention_runtime_info *host_info,
    hip_paged_attention_runtime_info *device_info, int32_t *session_status,
    const void *key_cache_source, const void *value_cache_source) {
  if (!desc) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  return runtime_impl(stream, &desc->page, workspace, workspace_bytes,
                      host_info, device_info, session_status, false, desc, key_cache_source, value_cache_source);
}

extern "C" HIP_KERNEL_API size_t hip_paged_attention_scratch_bytes(
    int64_t h, int64_t g, int64_t tokens, int64_t dim, int64_t batch,
    int64_t page_size, int64_t columns) {
  if (h < 1 || h > INT32_MAX || g < 1 || g > INT32_MAX || tokens < 1 || tokens > INT32_MAX ||
      dim < 1 || dim > INT32_MAX || batch < 1 || batch > INT32_MAX ||
      page_size < 1 || page_size > INT32_MAX || columns < 1 || columns > INT32_MAX) return 0;
  hip_paged_attention_f16_desc d{};
  d.batch = int(batch); d.tokens = int(tokens); d.num_heads = int(h); d.kv_num_heads = int(g);
  d.head_dim = int(dim); d.num_pages = 1; d.page_size = int(page_size); d.table_columns = int(columns);
  d.local_window_size = -1;
  RuntimeLayout runtime;
  return runtime_layout(d, runtime) ? 0 : runtime.bytes;
}

extern "C" HIP_KERNEL_API int hip_paged_attention(
    void *stream, const void *q, const void *k, const void *v, void *kp, void *vp,
    const void *cum, const void *past, const void *table, void *out,
    int64_t h, int64_t g, int64_t tokens, int64_t dim, int64_t batch,
    int64_t pages, int64_t page_size, int64_t columns, float scale,
    void *scratch, size_t scratch_bytes) {
  if (!tokens) return 0;
  if (!hip_paged_attention_scratch_bytes(h, g, tokens, dim, batch, page_size, columns) ||
      pages < 1 || pages > INT32_MAX) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  hip_paged_attention_f16_desc d{};
  d.q = q; d.k_new = k; d.v_new = v; d.k_pool = kp; d.v_pool = vp; d.o = out;
  d.cum = static_cast<const int32_t *>(cum); d.past_seqlens = static_cast<const int32_t *>(past);
  d.block_table = static_cast<const int32_t *>(table);
  d.batch = int(batch); d.tokens = int(tokens); d.num_heads = int(h); d.kv_num_heads = int(g);
  d.head_dim = int(dim); d.num_pages = int(pages); d.page_size = int(page_size);
  d.table_columns = int(columns); d.local_window_size = -1; d.scale = scale;
  return runtime_impl(stream, &d, scratch, scratch_bytes, nullptr, nullptr, nullptr, true);
}
