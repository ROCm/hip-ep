/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "../op_state.h"
#include "cache_utils.h"
#include "error_check_macros.h"
#include "hip_arch_compat.h"
#include "hip_custom_kernels.h"
#include "runtime_types.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <unordered_map>

#define HIP_CHECK(cmd) HIP_CHECK_GOTO(cmd, cleanup)
#define HIPBLAS_CHECK(cmd) HIPBLAS_CHECK_GOTO(cmd, cleanup)

//===----------------------------------------------------------------------===//
// com.microsoft.MultiHeadAttention runtime
//===----------------------------------------------------------------------===//
//
// Implements the standard "Q_K_V_BSNH" path of MS MultiHeadAttention (ORT
// contrib op): self-/cross-attention with three separate rank-3 inputs
//
//   query : [B, S_q,  N * H]   fp16
//   key   : [B, S_kv, N * H]   fp16
//   value : [B, S_kv, N * H]   fp16
//   output: [B, S_q,  N * H]   fp16
//
// Algorithm (decomposed hipBLASLt pipeline, same shape as GQA's decomposed
// path but simpler because N_q == N_kv so no KV-expansion step is needed):
//
//   0. Bias add: Q/K/V += bias[q | k | v]      (only if bias is present)
//   1. Q transpose [B, S_q,  N, H] -> [B, N, S_q,  H]   (skipped when S_q==1)
//   2. K transpose [B, S_kv, N, H] -> [B, N, S_kv, H]   (skipped when S_kv==1)
//   3. V transpose [B, S_kv, N, H] -> [B, N, S_kv, H]   (skipped when S_kv==1)
//   4. Score GEMM: S_f32 = (Q @ K^T) * scale   (fp16->fp32, batched B*N)
//   5. Causal mask  (only if unidirectional == 1), then key padding mask
//      (only if key_padding_mask is present; masked scores +=
//      mask_filter_value)
//   6. Softmax:    P_f16 = softmax(S_f32)      (fp32->fp16)
//   7. Value GEMM: O_BNSH = P_f16 @ V          (fp16, batched B*N)
//   8. O transpose [B, N, S_q, H] -> [B, S_q, N, H]    (skipped when S_q==1)
//
// All hipBLASLt descriptors and heuristic-selected algorithms are cached in
// a per-session unordered_map keyed on (m, n, k, batch, strides, transA,
// outputFp32). The matmul workspace and the transpose / score / softmax /
// output scratch all share the per-session growable device buffer obtained
// via hipdnn_ep_state_(ensure|get)_workspace.
//
// Unsupported features (any of which currently return -1 with an error log):
//   * Packed QKV (rank-5 query [B, S, N, 3, H] or rank-3 [B, S, 3*N*H])
//   * Packed KV  (rank-5 key [B, S_kv, N, 2, H])
//   * BNSH past_key / past_value (KV cache)
//   * key_padding_mask other than int32 [B] key lengths, [B, S_kv] or
//     [B, S_q, S_kv] (e.g. the [2B] / [3B] start-and-end forms)
//   * attention_bias
//   * cache_indirection (beam search)
//   * present_key / present_value / qk outputs
//   * Non-fp16 element types
//
// These would each be straightforward incremental extensions (most reuse
// kernels we already have for GQA), but they are deliberately left out so
// that any test exercising an unsupported case fails loudly with a clear
// log instead of silently producing wrong numbers. Generated graphs ignore the
// wrapper's return value, so every failure is also raised in the state's
// error flag, which inference_compute returns.

namespace {

//===----------------------------------------------------------------------===//
// MHA hipBLASLt GEMM descriptor cache (per RuntimeState session)
//===----------------------------------------------------------------------===//

struct MhaGemmKey {
  int64_t m;
  int64_t n;
  int64_t k;
  int64_t batch;
  int64_t strideA;
  int64_t strideB;
  int64_t strideC;
  bool transA;
  bool outputFp32;

  bool operator==(const MhaGemmKey &o) const {
    return m == o.m && n == o.n && k == o.k && batch == o.batch &&
           strideA == o.strideA && strideB == o.strideB &&
           strideC == o.strideC && transA == o.transA &&
           outputFp32 == o.outputFp32;
  }
};

struct MhaGemmKeyHash {
  template <typename T> static void hash_combine_val(size_t &h, const T &v) {
    h ^= std::hash<T>{}(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  }
  size_t operator()(const MhaGemmKey &k) const noexcept {
    size_t h = 0;
    hash_combine_val(h, k.m);
    hash_combine_val(h, k.n);
    hash_combine_val(h, k.k);
    hash_combine_val(h, k.batch);
    hash_combine_val(h, k.strideA);
    hash_combine_val(h, k.strideB);
    hash_combine_val(h, k.strideC);
    hash_combine_val(h, (int)k.transA);
    hash_combine_val(h, (int)k.outputFp32);
    return h;
  }
};

struct MhaGemmCacheEntry {
  hipblasLtMatmulDesc_t desc;
  hipblasLtMatrixLayout_t layA;
  hipblasLtMatrixLayout_t layB;
  hipblasLtMatrixLayout_t layC;
  hipblasLtMatrixLayout_t layD;
  hipblasLtMatmulAlgo_t algo;
  size_t workspace_size;
};

struct MhaGemmCache {
  std::unordered_map<MhaGemmKey, MhaGemmCacheEntry, MhaGemmKeyHash> entries;
  // Destroys every cached hipBLASLt descriptor/layout entry. Defined
  // out-of-line below. Runs when the owning op-state slot is torn down
  // (MhaState's deletor).
  ~MhaGemmCache();
};

// Per-instance MultiHeadAttention op-state (see op-state-slots-design.md):
// owns this instance's per-GEMM-shape hipBLASLt descriptor/algorithm cache.
// Replaces the former shared RuntimeState::mha_gemm_cache, so concurrent
// sessions (and distinct MHA layers) no longer share one descriptor map.
struct MhaState : OpStateT<MhaState> {
  MhaGemmCache cache;
};

// Resolve this MHA instance's descriptor cache from its op-state slot. Returns
// nullptr when the slot is unconstructed (init failure) — callers propagate the
// error rather than lazily allocating, since the slot is built at session init.
MhaGemmCache *get_mha_gemm_cache(RuntimeState *state, int op_state_slot) {
  MhaState *ms = MhaState::get_op_state(state, op_state_slot);
  return ms ? &ms->cache : nullptr;
}

//===----------------------------------------------------------------------===//
// hipBLASLt layout helper (same convention as GQA's setLayoutBatch)
//===----------------------------------------------------------------------===//

hipblasStatus_t setLayoutBatch(hipblasLtMatrixLayout_t layout,
                               int32_t batchCount, int64_t stride) {
  hipblasStatus_t status;
  status = hipblasLtMatrixLayoutSetAttribute(
      layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batchCount,
      sizeof(batchCount));
  if (status != HIPBLAS_STATUS_SUCCESS)
    return status;
  status = hipblasLtMatrixLayoutSetAttribute(
      layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride,
      sizeof(stride));
  return status;
}

//===----------------------------------------------------------------------===//
// Build / look up a hipBLASLt GEMM descriptor for a particular shape
//===----------------------------------------------------------------------===//

const MhaGemmCacheEntry *queryOrCreateMhaGemm(RuntimeState *state,
                                              hipblasLtHandle_t handle,
                                              const MhaGemmKey &key,
                                              int op_state_slot) {
  assert(handle && "queryOrCreateMhaGemm: null handle");
  auto *cache = get_mha_gemm_cache(state, op_state_slot);
  if (!cache) {
    fprintf(stderr, "queryOrCreateMhaGemm: no MhaState at slot %d\n",
            op_state_slot);
    return nullptr;
  }
  auto it = cache->entries.find(key);
  if (it != cache->entries.end())
    return &it->second;

  int64_t m = key.m, n = key.n, k = key.k;
  int32_t batch = static_cast<int32_t>(key.batch);

  MhaGemmCacheEntry entry = {};

  hipblasLtMatmulPreference_t pref = nullptr;
  hipblasStatus_t st_status;

#define MHA_CACHE_CHECK(call)                                                  \
  do {                                                                         \
    st_status = (call);                                                        \
    if (st_status != HIPBLAS_STATUS_SUCCESS)                                   \
      goto cache_fail;                                                         \
  } while (0)

  MHA_CACHE_CHECK(
      hipblasLtMatmulDescCreate(&entry.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
  {
    hipblasOperation_t opA = key.transA ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    hipblasOperation_t opN = HIPBLAS_OP_N;
    MHA_CACHE_CHECK(hipblasLtMatmulDescSetAttribute(
        entry.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)));
    MHA_CACHE_CHECK(hipblasLtMatmulDescSetAttribute(
        entry.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
  }
  {
    int64_t a_rows = key.transA ? k : m;
    int64_t a_cols = key.transA ? m : k;
    MHA_CACHE_CHECK(hipblasLtMatrixLayoutCreate(&entry.layA, HIP_R_16F, a_rows,
                                                a_cols, a_rows));
    MHA_CACHE_CHECK(setLayoutBatch(entry.layA, batch, key.strideA));

    MHA_CACHE_CHECK(
        hipblasLtMatrixLayoutCreate(&entry.layB, HIP_R_16F, k, n, k));
    MHA_CACHE_CHECK(setLayoutBatch(entry.layB, batch, key.strideB));

    hipDataType outType = key.outputFp32 ? HIP_R_32F : HIP_R_16F;
    MHA_CACHE_CHECK(hipblasLtMatrixLayoutCreate(&entry.layC, outType, m, n, m));
    MHA_CACHE_CHECK(setLayoutBatch(entry.layC, batch, key.strideC));
    MHA_CACHE_CHECK(hipblasLtMatrixLayoutCreate(&entry.layD, outType, m, n, m));
    MHA_CACHE_CHECK(setLayoutBatch(entry.layD, batch, key.strideC));
  }
  MHA_CACHE_CHECK(hipblasLtMatmulPreferenceCreate(&pref));
  {
    const size_t max_ws = kMaxWorkspaceBytes;
    MHA_CACHE_CHECK(hipblasLtMatmulPreferenceSetAttribute(
        pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws,
        sizeof(max_ws)));
  }
  {
    hipblasLtMatmulHeuristicResult_t heur;
    int returned = 0;
    MHA_CACHE_CHECK(hipblasLtMatmulAlgoGetHeuristic(
        handle, entry.desc, entry.layA, entry.layB, entry.layC, entry.layD,
        pref, 1, &heur, &returned));
    hipblasLtMatmulPreferenceDestroy(pref);
    pref = nullptr;
    if (returned == 0) {
      fprintf(stderr,
              "MHA: no hipBLASLt algorithm found for GEMM m=%lld n=%lld "
              "k=%lld batch=%lld transA=%d outputFp32=%d\n",
              (long long)m, (long long)n, (long long)k, (long long)batch,
              (int)key.transA, (int)key.outputFp32);
      goto cache_fail;
    }
    entry.algo = heur.algo;
    entry.workspace_size = heur.workspaceSize;
  }
#undef MHA_CACHE_CHECK
  goto cache_done;

cache_fail:
  if (pref)
    hipblasLtMatmulPreferenceDestroy(pref);
  if (entry.layD)
    hipblasLtMatrixLayoutDestroy(entry.layD);
  if (entry.layC)
    hipblasLtMatrixLayoutDestroy(entry.layC);
  if (entry.layB)
    hipblasLtMatrixLayoutDestroy(entry.layB);
  if (entry.layA)
    hipblasLtMatrixLayoutDestroy(entry.layA);
  if (entry.desc)
    hipblasLtMatmulDescDestroy(entry.desc);
  return nullptr;

cache_done:
  auto [ins, _] = cache->entries.emplace(key, entry);
  return &ins->second;
}

MhaGemmCache::~MhaGemmCache() {
  for (auto &kv : entries) {
    auto &e = kv.second;
    if (e.layD)
      hipblasLtMatrixLayoutDestroy(e.layD);
    if (e.layC)
      hipblasLtMatrixLayoutDestroy(e.layC);
    if (e.layB)
      hipblasLtMatrixLayoutDestroy(e.layB);
    if (e.layA)
      hipblasLtMatrixLayoutDestroy(e.layA);
    if (e.desc)
      hipblasLtMatmulDescDestroy(e.desc);
  }
}

} // namespace

//===----------------------------------------------------------------------===//
// Per-op state construction (called from the generated op-states init).
//===----------------------------------------------------------------------===//

// Construct this MHA instance's op-state slot (see op-state-slots-design.md).
// No compile-time params: the descriptor cache fills lazily per GEMM shape. The
// construct fn stores the state into op_states[slot] itself.
extern "C" int8_t
hipdnn_ep_op_state_construct_multi_head_attention(RuntimeState *state,
                                                  int32_t slot) {
  hipdnn_ep_op_state_set(state, slot, MhaState::create().release());
  return 0;
}

//===----------------------------------------------------------------------===//
// Public runtime wrapper - signature must match the declaration in
// hipdnn_ep_runtime.h and the lowering in MultiHeadAttentionLowering.cpp.
//===----------------------------------------------------------------------===//

static int multi_head_attention_impl(
    RuntimeState *state, int op_state_slot, void *query, void *key, void *value,
    void *bias, void *key_padding_mask, void *attention_bias, void *past_key,
    void *past_value, void *past_sequence_length, void *cache_indirection,
    void *row_ids, void *col_ids, void *output, void *present_key,
    void *present_value, void *qk, int64_t num_heads, float mask_filter_value,
    float scale, int64_t unidirectional, int64_t batch_size, int64_t seq_len_q,
    int64_t seq_len_kv, int64_t query_hidden, int64_t v_hidden,
    int64_t head_size, int64_t query_rank, int64_t element_size_bytes,
    int64_t key_padding_mask_rank, int64_t key_padding_mask_dim0,
    int64_t key_padding_mask_dim1, int64_t key_padding_mask_dim2,
    int64_t bias_len, int64_t key_batch, int64_t key_hidden,
    int64_t value_batch, int64_t value_seq_len, int64_t output_batch,
    int64_t output_seq_len, int64_t output_hidden, int64_t row_ids_len,
    int64_t col_ids_len) {
  OP_PROFILE(
      "multi_head_attention",
      [&] {
        // The rank-3 lowering passes head_size 0; name the size derived below.
        const int64_t h = head_size > 0   ? head_size
                          : num_heads > 0 ? query_hidden / num_heads
                                          : 0;
        char b[80];
        snprintf(b, sizeof(b), "b=%lld,sq=%lld,skv=%lld,n=%lld,h=%lld%s%s",
                 (long long)batch_size, (long long)seq_len_q,
                 (long long)seq_len_kv, (long long)num_heads, (long long)h,
                 unidirectional ? ",causal" : "", row_ids ? ",ids" : "");
        return std::string(b);
      },
      state);

  RUNTIME_DEBUG_LOG(
      "[multi_head_attention] enter: B=%lld sq=%lld skv=%lld N=%lld "
      "Hq=%lld Hv=%lld H=%lld query_rank=%lld elem=%lld scale=%.6f "
      "unidir=%lld\n",
      (long long)batch_size, (long long)seq_len_q, (long long)seq_len_kv,
      (long long)num_heads, (long long)query_hidden, (long long)v_hidden,
      (long long)head_size, (long long)query_rank,
      (long long)element_size_bytes, (double)scale, (long long)unidirectional);

  RUNTIME_DEBUG_LOG(
      "[multi_head_attention] ptrs: q=%p k=%p v=%p bias=%p mask=%p "
      "attn_bias=%p past_k=%p past_v=%p past_seq=%p cache_ind=%p "
      "out=%p present_k=%p present_v=%p qk=%p\n",
      query, key, value, bias, key_padding_mask, attention_bias, past_key,
      past_value, past_sequence_length, cache_indirection, output, present_key,
      present_value, qk);

  // ---- Validate inputs against the implemented (Q_K_V_BSNH fp16) subset ----
  if (!query || !output) {
    fprintf(stderr, "error: [multi_head_attention] query or output is null\n");
    return -1;
  }
  if (element_size_bytes != 2) {
    fprintf(stderr,
            "error: [multi_head_attention] only fp16 (elem=2) is supported "
            "(got elem=%lld)\n",
            (long long)element_size_bytes);
    return -1;
  }
  // Rank 4: Q, K and V are all [B, N, S, H]. The output is [B, Sq, N*H] either
  // way.
  const bool heads_major = query_rank == 4;
  if (query_rank != 3 && !heads_major) {
    fprintf(stderr,
            "error: [multi_head_attention] only a rank-3 query [B,S,N*H] or "
            "rank-4 Q/K/V [B,N,S,H] is supported (got rank=%lld - packed QKV "
            "/ BSN3H not yet implemented)\n",
            (long long)query_rank);
    return -1;
  }
  if (heads_major && (bias || bias_len != 0 || row_ids || col_ids)) {
    fprintf(stderr,
            "error: [multi_head_attention] rank-4 Q/K/V [B,N,S,H] take no "
            "projection bias and no id mask\n");
    return -1;
  }
  if (!key || !value) {
    fprintf(stderr,
            "error: [multi_head_attention] only separate Q/K/V (Q_K_V_BSNH) "
            "is supported; packed QKV in query is not yet implemented "
            "(key=%p value=%p)\n",
            key, value);
    return -1;
  }
  if (attention_bias || past_key || past_value || past_sequence_length ||
      cache_indirection) {
    fprintf(stderr,
            "error: [multi_head_attention] attention_bias / past KV / "
            "cache_indirection are not yet implemented (attn_bias=%p "
            "past_k=%p past_v=%p past_seq=%p cache_ind=%p)\n",
            attention_bias, past_key, past_value, past_sequence_length,
            cache_indirection);
    return -1;
  }
  // Only the per-batch forms index cleanly: [B] lengths, [B,Skv], [B,Sq,Skv].
  // A rank-1 mask of 2B / 3B elements carries start offsets as well and is
  // not implemented. The kernel indexes the mask with these extents, so every
  // one must match the problem, not only the batch.
  // An empty mask arrives with a null pointer, so the rank decides whether one
  // was supplied: the lowering passes 0 when there is no mask. A supplied mask
  // must have a device pointer and a valid shape.
  if (key_padding_mask || key_padding_mask_rank != 0) {
    bool mask_ok = key_padding_mask != nullptr && key_padding_mask_rank >= 1 &&
                   key_padding_mask_rank <= 3 &&
                   key_padding_mask_dim0 == batch_size;
    if (mask_ok && key_padding_mask_rank == 2)
      mask_ok = key_padding_mask_dim1 == seq_len_kv;
    if (mask_ok && key_padding_mask_rank == 3)
      mask_ok = key_padding_mask_dim1 == seq_len_q &&
                key_padding_mask_dim2 == seq_len_kv;
    if (!mask_ok) {
      fprintf(
          stderr,
          "error: [multi_head_attention] unsupported key_padding_mask "
          "(rank=%lld dims=%lld,%lld,%lld; batch=%lld sq=%lld skv=%lld); "
          "only int32 [B], [B,Skv] and [B,Sq,Skv] are implemented\n",
          (long long)key_padding_mask_rank, (long long)key_padding_mask_dim0,
          (long long)key_padding_mask_dim1, (long long)key_padding_mask_dim2,
          (long long)batch_size, (long long)seq_len_q, (long long)seq_len_kv);
      return -1;
    }
  }
  // Query q keeps key k only when row_ids[q] == col_ids[k]; a length-1 id
  // vector broadcasts.
  const bool has_ids = row_ids != nullptr;
  if (has_ids != (col_ids != nullptr) ||
      (has_ids &&
       ((row_ids_len != 1 && row_ids_len != seq_len_q) ||
        (col_ids_len != 1 &&
         col_ids_len != (seq_len_kv > 0 ? seq_len_kv : seq_len_q))))) {
    fprintf(stderr,
            "[multi_head_attention] ERROR: id mask needs both id vectors, of "
            "length 1 or the axis they index (row_ids=%p len %lld, col_ids=%p "
            "len %lld, sq=%lld, skv=%lld)\n",
            row_ids, (long long)row_ids_len, col_ids, (long long)col_ids_len,
            (long long)seq_len_q, (long long)seq_len_kv);
    return -1;
  }
  if (present_key || present_value || qk) {
    fprintf(stderr,
            "error: [multi_head_attention] present_key / present_value / qk "
            "outputs are not yet implemented (present_k=%p present_v=%p "
            "qk=%p)\n",
            present_key, present_value, qk);
    return -1;
  }
  if (num_heads <= 0 || batch_size <= 0 || seq_len_q <= 0 || seq_len_kv <= 0 ||
      query_hidden <= 0) {
    fprintf(stderr,
            "error: [multi_head_attention] invalid shape (B=%lld sq=%lld "
            "skv=%lld N=%lld query_hidden=%lld)\n",
            (long long)batch_size, (long long)seq_len_q, (long long)seq_len_kv,
            (long long)num_heads, (long long)query_hidden);
    return -1;
  }

  // Derive head_size when the lowering passed the sentinel 0 (rank-3 path).
  // For Q_K_V_BSNH: Q hidden = N * H. We require Hq == Hv (same head_size)
  // - independent Hq / Hv is future work that needs separate Score/Value GEMM
  // shape paths.
  int64_t H = head_size;
  if (H <= 0) {
    if (query_hidden % num_heads != 0) {
      fprintf(stderr,
              "error: [multi_head_attention] query_hidden (%lld) not "
              "divisible by num_heads (%lld); cannot derive head_size\n",
              (long long)query_hidden, (long long)num_heads);
      return -1;
    }
    H = query_hidden / num_heads;
  }
  // Hq == Hv only: value carries v_hidden = N * H as well.
  if (v_hidden != query_hidden) {
    fprintf(stderr,
            "error: [multi_head_attention] v_hidden (%lld) != query_hidden "
            "(%lld); different Hq and Hv is not yet implemented\n",
            (long long)v_hidden, (long long)query_hidden);
    return -1;
  }

  const int64_t B = batch_size;
  const int64_t N = num_heads;
  const int64_t Sq = seq_len_q;
  const int64_t Skv = seq_len_kv;
  const int64_t hidden = N * H;
  if (hidden != query_hidden) {
    fprintf(stderr,
            "error: [multi_head_attention] derived hidden (N*H=%lld*%lld="
            "%lld) != query_hidden (%lld)\n",
            (long long)N, (long long)H, (long long)hidden,
            (long long)query_hidden);
    return -1;
  }
  // Every path (bias add, mask, flash, decomposed) reads key and value as
  // [B, Skv, hidden] using the query's batch, so their own extents must match.
  if (key_batch != B || key_hidden != hidden || value_batch != B ||
      value_seq_len != Skv) {
    fprintf(stderr,
            "error: [multi_head_attention] key [%lld,%lld,%lld] / value "
            "[%lld,%lld,%lld] do not match [B=%lld, Skv=%lld, hidden=%lld]\n",
            (long long)key_batch, (long long)Skv, (long long)key_hidden,
            (long long)value_batch, (long long)value_seq_len,
            (long long)v_hidden, (long long)B, (long long)Skv,
            (long long)hidden);
    return -1;
  }
  if (output_batch != B || output_seq_len != Sq || output_hidden != hidden) {
    fprintf(stderr,
            "error: [multi_head_attention] output [%lld,%lld,%lld] does not "
            "match [B=%lld, Sq=%lld, hidden=%lld]\n",
            (long long)output_batch, (long long)output_seq_len,
            (long long)output_hidden, (long long)B, (long long)Sq,
            (long long)hidden);
    return -1;
  }
  // The bias is read as 3 * hidden elements of the query's type (the lowering
  // passes -1 for a bias of another rank, element type or length 0). An empty
  // bias has a null pointer, so the length decides whether one was supplied:
  // 0 with no pointer is an absent bias.
  if ((bias || bias_len != 0) && bias_len != 3 * hidden) {
    fprintf(stderr,
            "error: [multi_head_attention] bias must be a rank-1 tensor of "
            "3*hidden=%lld elements of the query type (got length %lld)\n",
            (long long)(3 * hidden), (long long)bias_len);
    return -1;
  }

  // The transposes, masks, softmax and flash kernel take 32-bit extents.
  // transpose_mid_dims_kernel indexes with a signed int,
  // src_off = batch_idx * per_batch + idx, where per_batch is Seq * N * H, so
  // the full Q/output and K/V element counts have to fit, not just one batch.
  // The same launch uses grid.y = B, which the device caps at 65535. Only the
  // transposes launch that way, and they run only when Sq > 1 or Skv > 1, so a
  // decode is not limited by B. A wider extent would wrap the offset or fail
  // the launch, so reject it here, before any workspace is sized or any kernel
  // is launched.
  {
    constexpr int64_t kMaxInt32 = std::numeric_limits<int32_t>::max();
    constexpr int64_t kMaxGridY = 65535;
    const bool transposes = Sq > 1 || Skv > 1;
    // True when a * b fits in signed 32 bits. A zero factor indexes nothing.
    auto fits32 = [&](int64_t a, int64_t b) {
      if (a < 0 || b < 0)
        return false;
      if (a == 0 || b == 0)
        return true;
      return a <= kMaxInt32 && b <= kMaxInt32 && a <= kMaxInt32 / b;
    };
    // B * seq * hidden, after fits32(seq, hidden) has made seq * hidden safe.
    auto fitsBatched = [&](int64_t seq) {
      return fits32(seq, hidden) &&
             (seq == 0 || hidden == 0 || fits32(B, seq * hidden));
    };
    // launch_transpose_mid_dims rounds (per_batch + 255) / 256 in a signed
    // int. per_batch is seq * hidden, and a sequence of 1 skips the transpose.
    // fitsBatched has already kept that product inside int32.
    constexpr int64_t kTransposeRound = 255;
    auto transposeLaunchFits = [&](int64_t seq) {
      return seq <= 1 || seq * hidden <= kMaxInt32 - kTransposeRound;
    };
    if ((transposes && B > kMaxGridY) || N > kMaxInt32 || Sq > kMaxInt32 ||
        Skv > kMaxInt32 || H > kMaxInt32 || hidden > kMaxInt32 ||
        !fitsBatched(Sq) || !fitsBatched(Skv) || !transposeLaunchFits(Sq) ||
        !transposeLaunchFits(Skv)) {
      fprintf(stderr,
              "error: [multi_head_attention] extents exceed 32-bit indexing "
              "or the transpose grid (B=%lld N=%lld Sq=%lld Skv=%lld H=%lld)\n",
              (long long)B, (long long)N, (long long)Sq, (long long)Skv,
              (long long)H);
      return -1;
    }
  }
  // ONNX spec default: scale = 1/sqrt(head_size) when not supplied. Compiler
  // lowers a missing attribute to 0.0f (sentinel meaning "auto-compute at
  // runtime", same convention as GQA).
  if (scale == 0.0f) {
    scale = 1.0f / sqrtf(static_cast<float>(H));
  }

  // ---- Runtime resources ----
  hipStream_t stream =
      reinterpret_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));
  if (!stream) {
    fprintf(stderr, "error: [multi_head_attention] failed to get HIP stream\n");
    return -1;
  }
  hipblasLtHandle_t ltHandle = reinterpret_cast<hipblasLtHandle_t>(
      hipdnn_ep_state_get_hipblas_handle(state));
  if (!ltHandle) {
    fprintf(stderr, "error: [multi_head_attention] failed to get "
                    "hipBLASLt handle\n");
    return -1;
  }

  const size_t align = 64;
  auto align_up = [&](size_t v) { return (v + align - 1) & ~(align - 1); };

  // ---- Input-projection bias ---------------------------------------------
  // bias is [hidden (q) | hidden (k) | hidden (v)]. Both attention paths take
  // the biased Q/K/V copies written to the head of the workspace in place of
  // the inputs, so everything downstream (including the skipped-transpose
  // aliases) is unchanged.
  const size_t sz_bias_q = bias ? align_up(B * Sq * hidden * 2) : 0;
  const size_t sz_bias_kv = bias ? align_up(B * Skv * hidden * 2) : 0;
  const size_t sz_bias = sz_bias_q + 2 * sz_bias_kv;
  auto add_bias = [&](char *ws_base) -> int {
    if (!bias)
      return 0;
    const char *b = static_cast<const char *>(bias);
    const size_t slice = static_cast<size_t>(hidden) * 2;
    char *q_b = ws_base;
    char *k_b = ws_base + sz_bias_q;
    char *v_b = ws_base + sz_bias_q + sz_bias_kv;
    OP_ROCTX_MARK("hip_ep.op.multi_head_attention.prep.bias");
    if (hip_mha_add_bias(stream, query, b, q_b, B * Sq,
                         static_cast<int>(hidden)) != 0 ||
        hip_mha_add_bias(stream, key, b + slice, k_b, B * Skv,
                         static_cast<int>(hidden)) != 0 ||
        hip_mha_add_bias(stream, value, b + 2 * slice, v_b, B * Skv,
                         static_cast<int>(hidden)) != 0) {
      fprintf(stderr, "error: [multi_head_attention] bias add failed\n");
      return -1;
    }
    query = q_b;
    key = k_b;
    value = v_b;
    return 0;
  };

  // ---- Fused flash-attention prefill fast path -------------------------
  // Non-causal self-attention prefill (the Qwen VLM vision encoder: B=1,
  // N=16, Sq=Skv=7296, H=72). The decomposed path below materializes the fp32
  // score matrix S[B,N,Sq,Skv] (~3.4 GB here) in DRAM and is entirely
  // HBM-bandwidth bound. hip_mha_flash_prefill keeps the running softmax state
  // in registers and never writes S: only K/V need transposing to BNSD; Q and
  // O stay in their native BSND layout (no Q/O transpose). Always on for
  // eligible shapes; the decomposed path below still handles the ineligible
  // cases (decode Sq==1, causal/unidirectional, head dims neither flash kernel
  // takes).
  //
  // The kernels are built on the RDNA-only wave32 WMMA intrinsic, which
  // compiles to __builtin_trap() on CDNA (wave64, e.g. MI350) and aborts the
  // HSA queue on launch, so wave64 takes the decomposed path instead. Neither
  // kernel has a key padding mask, so masked calls take the decomposed path
  // too, and both put one head per grid.y block, which the device caps at
  // 65535; more heads stay on the decomposed path, which strides its mask
  // kernel.
  const bool flash_ok = Sq > 1 && unidirectional != 1 && !key_padding_mask &&
                        N <= 65535 && !hipdnn_device_is_wave64();
  // The BSND kernel has no id mask and takes its own head dims;
  // hip_mha_flash_prefill takes the id mask but only the head dims it has a
  // tile for. A BSND launch the kernel would decline (rc 1) is not prepared:
  // on a long key range that would mean a workspace and two K/V transposes
  // for nothing. The biased copies sit at 64-byte offsets of the workspace,
  // so only unbiased inputs need their alignment checked; on a long key range
  // the kernel reads the transposed K/V copies instead of the inputs.
  auto aligned16 = [](const void *p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
  };
  const bool bsnd_ok = flash_ok && !has_ids &&
                       hip_mha_flash_prefill_bsnd_supports(
                           static_cast<int>(Skv), static_cast<int>(H), scale) &&
                       aligned16(output) && (bias || aligned16(query));
  const bool bsnd_kv_in_place_ok = bias || (aligned16(key) && aligned16(value));
  const bool prefill_ok =
      flash_ok && hip_mha_flash_prefill_supports_head_dim(static_cast<int>(H));
  // Growing the workspace frees the old buffer, so the biased copies are
  // written once the workspace has its final size for the path taken, each
  // time from the op's inputs. A call that falls through to the decomposed
  // path gets the inputs back and is biased there again.
  void *const query_in = query;
  void *const key_in = key;
  void *const value_in = value;
  auto bias_into = [&](char *ws_base) {
    query = query_in;
    key = key_in;
    value = value_in;
    return add_bias(ws_base);
  };
  if (heads_major) {
    // Q, K and V are per head already, and the BSND kernel reads all three in
    // place. A call it would decline takes the decomposed path, which works on
    // this layout.
    if (bsnd_ok && bsnd_kv_in_place_ok) {
      OP_ROCTX_MARK("hip_ep.op.multi_head_attention.attn.flash_bnsd");
      const int rc = hip_mha_flash_prefill_bnsd(
          stream, query, key, value, output, static_cast<int>(B),
          static_cast<int>(N), static_cast<int>(Sq), static_cast<int>(Skv),
          static_cast<int>(H), scale);
      if (rc == 0) {
        RUNTIME_DEBUG_LOG(
            "[multi_head_attention] flash BNSD (Q/K/V per head): B=%lld "
            "N=%lld Sq=%lld Skv=%lld H=%lld scale=%.6f\n",
            (long long)B, (long long)N, (long long)Sq, (long long)Skv,
            (long long)H, (double)scale);
        return 0;
      }
      if (rc < 0) {
        fprintf(stderr,
                "error: [multi_head_attention] BNSD flash kernel failed "
                "(rc=%d): B=%lld N=%lld Sq=%lld Skv=%lld H=%lld\n",
                rc, (long long)B, (long long)N, (long long)Sq, (long long)Skv,
                (long long)H);
        return rc;
      }
    }
  } else if (bsnd_ok || prefill_ok) {
    // Q, K, V and O are all BSND here. The BSND kernel reads Q and writes O in
    // place and takes K/V either in place or transposed to BNSD.
    //
    // Every block of a head reads all of that head's keys, and in place those
    // sit a whole position (N * H) apart, at one offset within each. Over a
    // long key range those staging loads cost more than the two transposes
    // that put a head's keys back to back; shorter key ranges keep the
    // in-place read and skip the transposes.
    constexpr size_t kKvContigMinBytes = size_t{8} << 20; // K, one batch item
    const bool kv_contig = (size_t)Skv * N * H * 2 >= kKvContigMinBytes;
    // Logs the outcome of a BSND launch and passes its rc through.
    auto bsnd_result = [&](int bsnd_rc, const char *kv_layout) {
      if (bsnd_rc == 0) {
        RUNTIME_DEBUG_LOG(
            "[multi_head_attention] flash BSND (%s K/V): B=%lld N=%lld "
            "Sq=%lld Skv=%lld H=%lld scale=%.6f\n",
            kv_layout, (long long)B, (long long)N, (long long)Sq,
            (long long)Skv, (long long)H, (double)scale);
      } else if (bsnd_rc < 0) {
        fprintf(stderr,
                "error: [multi_head_attention] BSND flash kernel (%s K/V) "
                "failed (rc=%d): B=%lld N=%lld Sq=%lld Skv=%lld H=%lld\n",
                kv_layout, bsnd_rc, (long long)B, (long long)N, (long long)Sq,
                (long long)Skv, (long long)H);
      }
      return bsnd_rc;
    };
    if (bsnd_ok && !kv_contig && bsnd_kv_in_place_ok) {
      if (bias) {
        if (hipdnn_ep_state_ensure_workspace(state, sz_bias) != 0) {
          fprintf(stderr,
                  "error: [multi_head_attention] flash path failed to ensure "
                  "workspace of %zu bytes\n",
                  sz_bias);
          return -1;
        }
        char *bw = static_cast<char *>(hipdnn_ep_state_get_workspace(state));
        if (!bw) {
          fprintf(stderr, "error: [multi_head_attention] flash workspace "
                          "pointer is null\n");
          return -1;
        }
        if (bias_into(bw) != 0)
          return -1;
      }
      OP_ROCTX_MARK("hip_ep.op.multi_head_attention.attn.flash_bsnd");
      const int bsnd_rc = bsnd_result(
          hip_mha_flash_prefill_bsnd(
              stream, query, key, value, output, static_cast<int>(B),
              static_cast<int>(N), static_cast<int>(Sq), static_cast<int>(Skv),
              static_cast<int>(H), scale),
          "in-place");
      if (bsnd_rc <= 0)
        return bsnd_rc;
    }

    // Without hip_mha_flash_prefill to fall back on, the transposed K/V only
    // serve the BSND kernel on a long key range; a short one it cannot read
    // in place goes straight to the decomposed path.
    if (prefill_ok || (bsnd_ok && kv_contig)) {
      const size_t sz_kv = align_up((size_t)B * N * Skv * H * 2);
      const size_t fa_ws = sz_bias + sz_kv * 2;
      if (hipdnn_ep_state_ensure_workspace(state, fa_ws) != 0) {
        fprintf(stderr,
                "error: [multi_head_attention] flash path failed to ensure "
                "workspace of %zu bytes\n",
                fa_ws);
        return -1;
      }
      char *fa = static_cast<char *>(hipdnn_ep_state_get_workspace(state));
      if (!fa) {
        fprintf(stderr, "error: [multi_head_attention] flash workspace "
                        "pointer is null\n");
        return -1;
      }
      if (bias_into(fa) != 0)
        return -1;
      void *d_Kbnsh = fa + sz_bias;
      void *d_Vbnsh = fa + sz_bias + sz_kv;

      // Transpose K/V from BSND [B,Skv,N,H] to BNSD [B,N,Skv,H] (fp16).
      OP_ROCTX_MARK("hip_ep.op.multi_head_attention.prep.transpose");
      if (hip_gqa_transpose_mid_dims(stream, key, d_Kbnsh, static_cast<int>(B),
                                     static_cast<int>(Skv), static_cast<int>(N),
                                     static_cast<int>(H), 2) != 0 ||
          hip_gqa_transpose_mid_dims(stream, value, d_Vbnsh,
                                     static_cast<int>(B), static_cast<int>(Skv),
                                     static_cast<int>(N), static_cast<int>(H),
                                     2) != 0) {
        fprintf(stderr, "error: [multi_head_attention] flash path K/V "
                        "transpose failed\n");
        return -1;
      }

      if (bsnd_ok && kv_contig) {
        OP_ROCTX_MARK("hip_ep.op.multi_head_attention.attn.flash_bsnd_kv");
        const int bsnd_rc = bsnd_result(
            hip_mha_flash_prefill_bsnd_kv(
                stream, query, d_Kbnsh, d_Vbnsh, output, static_cast<int>(B),
                static_cast<int>(N), static_cast<int>(Sq),
                static_cast<int>(Skv), static_cast<int>(H), scale),
            "per-head");
        if (bsnd_rc <= 0)
          return bsnd_rc;
      }

      if (prefill_ok) {
        // Q is BSND [B,Sq,N,H] == the kernel's expected [B,sq,N,d]; O written
        // in place (BSND). K/V cache is the just-transposed BNSD with
        // max_seq = Skv.
        OP_ROCTX_MARK("hip_ep.op.multi_head_attention.attn.flash_prefill");
        int rc = hip_mha_flash_prefill(
            stream, query, d_Kbnsh, d_Vbnsh, output, static_cast<int>(B),
            static_cast<int>(N), static_cast<int>(Sq), static_cast<int>(Skv),
            static_cast<int>(H), static_cast<int>(Skv), scale, row_ids, col_ids,
            static_cast<int>(row_ids_len), static_cast<int>(col_ids_len));
        if (rc != 0) {
          fprintf(stderr,
                  "error: [multi_head_attention] hip_mha_flash_prefill failed "
                  "(rc=%d) for B=%lld N=%lld Sq=%lld Skv=%lld H=%lld\n",
                  rc, (long long)B, (long long)N, (long long)Sq, (long long)Skv,
                  (long long)H);
          return -1;
        }
        RUNTIME_DEBUG_LOG(
            "[multi_head_attention] flash success: B=%lld N=%lld Sq=%lld "
            "Skv=%lld H=%lld scale=%.6f\n",
            (long long)B, (long long)N, (long long)Sq, (long long)Skv,
            (long long)H, (double)scale);
        return 0;
      }
    }
  }
  query = query_in;
  key = key_in;
  value = value_in;

  // ---- Score-plane limits of the decomposed path ----
  // The shared softmax and causal-mask kernels take the score-plane stride
  // (Sq * Skv) and the row count (B * N * Sq) as 32-bit ints. Past that, a
  // later head reads outside the score buffer and writes before the
  // probability buffer, so refuse the shape rather than narrow. The size
  // bound keeps the byte counts below from wrapping.
  {
    constexpr int64_t kMaxInt32 = std::numeric_limits<int32_t>::max();
    constexpr int64_t kMaxScoreElems = int64_t{1} << 58;
    // hip_gqa_causal_mask_f32 rounds (Sq * Skv + 255) / 256 in a signed int.
    // A plane that merely fits in int32 still overflows that sum.
    constexpr int64_t kCausalRound = 255;
    const bool stride_ok = Sq <= kMaxInt32 / Skv;
    const bool rows_ok = stride_ok && B * N <= kMaxInt32 / Sq;
    const bool causal_ok = unidirectional != 1 ||
                           (stride_ok && Sq * Skv <= kMaxInt32 - kCausalRound);
    if (!stride_ok || !rows_ok || !causal_ok ||
        B * N * Sq * Skv > kMaxScoreElems) {
      fprintf(stderr,
              "error: [multi_head_attention] the attention score matrix is too "
              "large for the decomposed path (B=%lld N=%lld Sq=%lld "
              "Skv=%lld); Sq*Skv and B*N*Sq must each fit in 32 bits\n",
              (long long)B, (long long)N, (long long)Sq, (long long)Skv);
      return -1;
    }
  }
  // ---- Scratch layout (all backed by the shared workspace buffer) ----
  // 64-byte aligned sub-buffers in a single contiguous allocation:
  //   [ biased Q, K, V (fp16, BSNH)     -- only when bias is present
  //   | Q_BNSH (fp16, B*N*Sq *H)        -- skipped when S_q==1
  //   | K_BNSH (fp16, B*N*Skv*H)        -- skipped when S_kv==1
  //   | V_BNSH (fp16, B*N*Skv*H)        -- skipped when S_kv==1
  //   | S_f32  (fp32, B*N*Sq *Skv)
  //   | P_f16  (fp16, B*N*Sq *Skv)
  //   | O_BNSH (fp16, B*N*Sq *H)        -- skipped when S_q==1
  //   | gemm_workspace (kMaxWorkspaceBytes from hipBLASLt heuristic)
  //   ]
  // When a transpose is skipped, the source memref is BSHD [B,1,N,H] which is
  // bit-identical to BNSH [B,N,1,H] (different logical reshape, same memory
  // order), so we can point straight at the input buffer instead of copying.
  // Rank-4 Q/K/V are BNSH to begin with; only O is transposed for them.
  const bool need_q_trans = (Sq > 1) && !heads_major;
  const bool need_kv_trans = (Skv > 1) && !heads_major;
  const bool need_o_trans = (Sq > 1);
  const size_t sz_q_bnsh = need_q_trans ? align_up(B * N * Sq * H * 2) : 0;
  const size_t sz_k_bnsh = need_kv_trans ? align_up(B * N * Skv * H * 2) : 0;
  const size_t sz_v_bnsh = need_kv_trans ? align_up(B * N * Skv * H * 2) : 0;
  const size_t sz_s_f32 = align_up(B * N * Sq * Skv * 4);
  const size_t sz_p_f16 = align_up(B * N * Sq * Skv * 2);
  const size_t sz_o_bnsh = need_o_trans ? align_up(B * N * Sq * H * 2) : 0;
  const size_t sz_gemm_ws = align_up(kMaxWorkspaceBytes);
  const size_t total_ws = sz_bias + sz_q_bnsh + sz_k_bnsh + sz_v_bnsh +
                          sz_s_f32 + sz_p_f16 + sz_o_bnsh + sz_gemm_ws;

  if (hipdnn_ep_state_ensure_workspace(state, total_ws) != 0) {
    fprintf(stderr,
            "error: [multi_head_attention] failed to ensure workspace of "
            "%zu bytes\n",
            total_ws);
    return -1;
  }
  char *ws = static_cast<char *>(hipdnn_ep_state_get_workspace(state));
  if (!ws) {
    fprintf(stderr,
            "error: [multi_head_attention] workspace pointer is null after "
            "ensure_workspace\n");
    return -1;
  }
  if (add_bias(ws) != 0)
    return -1;
  size_t off = sz_bias;
  void *d_Qbnsh = nullptr;
  void *d_Kbnsh = nullptr;
  void *d_Vbnsh = nullptr;
  void *d_O_bnsh = nullptr;
  if (sz_q_bnsh) {
    d_Qbnsh = ws + off;
    off += sz_q_bnsh;
  } else {
    d_Qbnsh = query;
  }
  if (sz_k_bnsh) {
    d_Kbnsh = ws + off;
    off += sz_k_bnsh;
  } else {
    d_Kbnsh = key;
  }
  if (sz_v_bnsh) {
    d_Vbnsh = ws + off;
    off += sz_v_bnsh;
  } else {
    d_Vbnsh = value;
  }
  void *d_S_f32 = ws + off;
  off += sz_s_f32;
  void *d_P_f16 = ws + off;
  off += sz_p_f16;
  if (sz_o_bnsh) {
    d_O_bnsh = ws + off;
    off += sz_o_bnsh;
  } else {
    d_O_bnsh = output;
  }
  void *gemm_ws = ws + off;
  const size_t gemm_ws_bytes = sz_gemm_ws;

  RUNTIME_DEBUG_LOG(
      "[multi_head_attention] workspace=%zu bytes (q=%zu k=%zu v=%zu "
      "s=%zu p=%zu o=%zu gemm=%zu); need_q_trans=%d need_kv_trans=%d "
      "need_o_trans=%d\n",
      total_ws, sz_q_bnsh, sz_k_bnsh, sz_v_bnsh, sz_s_f32, sz_p_f16, sz_o_bnsh,
      sz_gemm_ws, (int)need_q_trans, (int)need_kv_trans, (int)need_o_trans);

  int result = 0;

  // ---- Step 1-3: Transpose Q / K / V from BSHD [B,S,N,H] to BNSD [B,N,S,H]
  // hip_gqa_transpose_mid_dims swaps the middle two dims: input is treated
  // as [batch_size, dim1, dim2, D]. For Q with dim1=Sq, dim2=N this produces
  // [B, N, Sq, H]; same shape with Skv for K and V.
  if (need_q_trans || need_kv_trans)
    OP_ROCTX_MARK("hip_ep.op.multi_head_attention.prep.transpose");
  if (need_q_trans) {
    // MHA path is fp16-only; element_size_bytes=2.
    HIP_CHECK(hip_gqa_transpose_mid_dims(
        stream, query, d_Qbnsh, static_cast<int>(B), static_cast<int>(Sq),
        static_cast<int>(N), static_cast<int>(H), /*element_size_bytes=*/2));
  }
  if (need_kv_trans) {
    HIP_CHECK(hip_gqa_transpose_mid_dims(
        stream, key, d_Kbnsh, static_cast<int>(B), static_cast<int>(Skv),
        static_cast<int>(N), static_cast<int>(H), /*element_size_bytes=*/2));
    HIP_CHECK(hip_gqa_transpose_mid_dims(
        stream, value, d_Vbnsh, static_cast<int>(B), static_cast<int>(Skv),
        static_cast<int>(N), static_cast<int>(H), /*element_size_bytes=*/2));
  }

  // ---- Step 4: Score GEMM: S = Q @ K^T * scale, fp16->fp32 ---------------
  // Following GQA's score-GEMM convention (hipBLASLt is column-major):
  //   A = K, transA=true; B = Q, transA=false
  //   m = Skv, n = Sq, k = H
  //   per-batch (b*N + n) strides: A=Skv*H, B=Sq*H, C=Skv*Sq
  // Produces fp32 S of shape [B*N, Sq, Skv] with row-stride Skv per query.
  {
    MhaGemmKey scoreKey = {};
    scoreKey.m = Skv;
    scoreKey.n = Sq;
    scoreKey.k = H;
    scoreKey.batch = B * N;
    scoreKey.transA = true;
    scoreKey.outputFp32 = true;
    scoreKey.strideA = Skv * H;
    scoreKey.strideB = Sq * H;
    scoreKey.strideC = Skv * Sq;

    const MhaGemmCacheEntry *scoreState =
        queryOrCreateMhaGemm(state, ltHandle, scoreKey, op_state_slot);
    if (!scoreState) {
      fprintf(stderr,
              "error: [multi_head_attention] failed to build Score GEMM "
              "state for B*N=%lld Skv=%lld Sq=%lld H=%lld\n",
              (long long)(B * N), (long long)Skv, (long long)Sq, (long long)H);
      result = -1;
      goto cleanup;
    }

    float scoreAlpha = scale;
    float beta = 0.0f;
    hipblasLtMatmulAlgo_t sAlgo = scoreState->algo;
    OP_ROCTX_MARK("hip_ep.op.multi_head_attention.attn.qk_gemm");
    HIPBLAS_CHECK(hipblasLtMatmul(
        ltHandle, scoreState->desc, &scoreAlpha, d_Kbnsh, scoreState->layA,
        d_Qbnsh, scoreState->layB, &beta, d_S_f32, scoreState->layC, d_S_f32,
        scoreState->layD, &sAlgo, gemm_ws, gemm_ws_bytes, stream));
  }

  // ---- Step 5: Optional causal mask (fp32) ------------------------------
  // S has logical shape [B*N, Sq, Skv]; head_stride = Sq*Skv.
  // The kernel puts one head per grid.y block, and grid.y is capped at 65535,
  // so launch it over groups of at most that many heads.
  if (unidirectional == 1) {
    OP_ROCTX_MARK("hip_ep.op.multi_head_attention.attn.mask");
    constexpr int64_t kMaxMaskHeads = 65535;
    for (int64_t h0 = 0; h0 < B * N; h0 += kMaxMaskHeads) {
      const int64_t heads = std::min(kMaxMaskHeads, B * N - h0);
      HIP_CHECK(hip_gqa_causal_mask_f32(
          stream, static_cast<float *>(d_S_f32) + h0 * Sq * Skv,
          static_cast<int>(heads), static_cast<int>(Skv), static_cast<int>(Sq),
          static_cast<int>(Sq * Skv),
          /*past_len=*/0, /*local_window_size=*/0));
    }
  }
  if (key_padding_mask) {
    OP_ROCTX_MARK("hip_ep.op.multi_head_attention.attn.padding_mask");
    HIP_CHECK(hip_mha_key_padding_mask_f32(
        stream, d_S_f32, key_padding_mask,
        static_cast<int>(key_padding_mask_rank), static_cast<int>(B),
        static_cast<int>(N), static_cast<int>(Sq), static_cast<int>(Skv),
        mask_filter_value));
  }
  if (has_ids) {
    OP_ROCTX_MARK("hip_ep.op.multi_head_attention.attn.id_mask");
    HIP_CHECK(hip_mha_id_mask_f32(
        stream, d_S_f32, static_cast<int>(B * N), static_cast<int>(Sq),
        static_cast<int>(Skv), row_ids, col_ids, static_cast<int>(row_ids_len),
        static_cast<int>(col_ids_len)));
  }

  // ---- Step 6: Softmax (fp32 -> fp16) -----------------------------------
  // total_head_queries = B*N*Sq (one block per (head, query row)).
  OP_ROCTX_MARK("hip_ep.op.multi_head_attention.attn.softmax");
  HIP_CHECK(hip_gqa_softmax_f32_to_f16(
      stream, d_S_f32, d_P_f16, static_cast<int>(B * N * Sq),
      static_cast<int>(Skv), static_cast<int>(Sq),
      /*input_batch_stride=*/static_cast<int>(Sq * Skv),
      /*output_batch_stride=*/static_cast<int>(Sq * Skv),
      /*head_sink=*/nullptr, /*num_heads=*/static_cast<int>(N),
      /*use_smooth_softmax=*/0));

  // ---- Step 7: Value GEMM: O = P @ V, fp16 ------------------------------
  // hipBLASLt column-major: A = V (transA=false), B = P (transA=false)
  //   m = H, n = Sq, k = Skv
  //   per-batch (b*N + n) strides: A=Skv*H, B=Sq*Skv, C=Sq*H
  // Produces fp16 O of shape [B*N, Sq, H] (BNSH layout).
  {
    MhaGemmKey valueKey = {};
    valueKey.m = H;
    valueKey.n = Sq;
    valueKey.k = Skv;
    valueKey.batch = B * N;
    valueKey.transA = false;
    valueKey.outputFp32 = false;
    valueKey.strideA = Skv * H;
    valueKey.strideB = Sq * Skv;
    valueKey.strideC = Sq * H;

    const MhaGemmCacheEntry *valueState =
        queryOrCreateMhaGemm(state, ltHandle, valueKey, op_state_slot);
    if (!valueState) {
      fprintf(stderr,
              "error: [multi_head_attention] failed to build Value GEMM "
              "state for B*N=%lld Sq=%lld Skv=%lld H=%lld\n",
              (long long)(B * N), (long long)Sq, (long long)Skv, (long long)H);
      result = -1;
      goto cleanup;
    }

    float valAlpha = 1.0f;
    float beta = 0.0f;
    hipblasLtMatmulAlgo_t vAlgo = valueState->algo;
    OP_ROCTX_MARK("hip_ep.op.multi_head_attention.attn.pv_gemm");
    HIPBLAS_CHECK(hipblasLtMatmul(
        ltHandle, valueState->desc, &valAlpha, d_Vbnsh, valueState->layA,
        d_P_f16, valueState->layB, &beta, d_O_bnsh, valueState->layC, d_O_bnsh,
        valueState->layD, &vAlgo, gemm_ws, gemm_ws_bytes, stream));
  }

  // ---- Step 8: Transpose O from BNSH [B,N,Sq,H] back to BSHD [B,Sq,N,H]
  if (need_o_trans) {
    OP_ROCTX_MARK("hip_ep.op.multi_head_attention.out.transpose");
    HIP_CHECK(hip_gqa_transpose_mid_dims(
        stream, d_O_bnsh, output, static_cast<int>(B), static_cast<int>(N),
        static_cast<int>(Sq), static_cast<int>(H), /*element_size_bytes=*/2));
  }

  RUNTIME_DEBUG_LOG(
      "[multi_head_attention] success: B=%lld N=%lld Sq=%lld Skv=%lld "
      "H=%lld scale=%.6f causal=%d\n",
      (long long)B, (long long)N, (long long)Sq, (long long)Skv, (long long)H,
      (double)scale, (int)(unidirectional == 1));

cleanup:
  return result;
}

// The lowering emits wrap_multi_head_attention. Its signature carries the id
// mask, the full mask extents, the bias length and the key, value and output
// extents, so the runtime can validate them.
extern "C" int wrap_multi_head_attention(
    RuntimeState *state,
    // Per-instance op-state slot (MhaState: this layer's GEMM descriptor cache)
    int op_state_slot, void *query, void *key, void *value, void *bias,
    void *key_padding_mask, void *attention_bias, void *past_key,
    void *past_value, void *past_sequence_length, void *cache_indirection,
    void *row_ids, void *col_ids, void *output, void *present_key,
    void *present_value, void *qk, int64_t num_heads, float mask_filter_value,
    float scale, int64_t unidirectional, int64_t batch_size, int64_t seq_len_q,
    int64_t seq_len_kv, int64_t query_hidden, int64_t v_hidden,
    int64_t head_size, int64_t query_rank, int64_t element_size_bytes,
    int64_t key_padding_mask_rank, int64_t key_padding_mask_dim0,
    int64_t key_padding_mask_dim1, int64_t key_padding_mask_dim2,
    int64_t bias_len, int64_t key_batch, int64_t key_hidden,
    int64_t value_batch, int64_t value_seq_len, int64_t output_batch,
    int64_t output_seq_len, int64_t output_hidden, int64_t row_ids_len,
    int64_t col_ids_len) {
  int status = multi_head_attention_impl(
      state, op_state_slot, query, key, value, bias, key_padding_mask,
      attention_bias, past_key, past_value, past_sequence_length,
      cache_indirection, row_ids, col_ids, output, present_key, present_value,
      qk, num_heads, mask_filter_value, scale, unidirectional, batch_size,
      seq_len_q, seq_len_kv, query_hidden, v_hidden, head_size, query_rank,
      element_size_bytes, key_padding_mask_rank, key_padding_mask_dim0,
      key_padding_mask_dim1, key_padding_mask_dim2, bias_len, key_batch,
      key_hidden, value_batch, value_seq_len, output_batch, output_seq_len,
      output_hidden, row_ids_len, col_ids_len);
  if (status != 0 && state)
    hipdnn_ep_state_set_error_flag(state, status);
  return status;
}
