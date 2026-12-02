/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPDNN_EP_REAL_GQA_FUSED_H
#define HIPDNN_EP_REAL_GQA_FUSED_H

#include <hip/hip_runtime.h>

#include <cstdint>

struct RuntimeState;
struct GqaGemmCache;

// hipBLASLt descriptor cache for the decomposed path of gqa_attend_past,
// owned by one op instance: either the GqaState in its op-state slot, or one
// it creates and destroys itself.
GqaGemmCache *gqa_gemm_cache_create();
void gqa_gemm_cache_destroy(GqaGemmCache *cache);
GqaGemmCache *gqa_gemm_cache_for_slot(RuntimeState *state, int op_state_slot);

// Causal fp16 attention of `sq` BSHD queries [B, sq, H, d] over a given BNSD
// cache [B, G, past_buf_seq, d] (the queries are its last sq rows) into a BSHD
// output [B, sq, H, d]. seqlens_k (int32 [B], total - 1) may be null: then all
// past_buf_seq rows are valid. Passing the same buffer as past_key and
// past_value lets decode read V from the K cache. Runs the fused kernels where
// they apply, else (wave64, other head dims) the decomposed hipBLASLt
// pipeline, which needs gemm_cache. Batch entries with different lengths
// attend one at a time, except in fused decode. Returns 0 on success, nonzero
// on failure.
int gqa_attend_past(RuntimeState *state, hipStream_t stream, const void *query,
                    const void *past_key, const void *past_value,
                    const void *seqlens_k, void *output, int64_t B, int64_t sq,
                    int64_t past_buf_seq, int64_t H, int64_t G, int64_t d,
                    float scale, GqaGemmCache *gemm_cache);

// int32 seqlens_k (kv_seqlen[b] - 1) from int64 kv_seqlen [B], written to the
// state-wide buffer so every layer passes the same pointer (the per-Compute
// seqlens_k cache is keyed on it). A kv_seqlen_key other than the previous
// call's, or -1, invalidates that cache. A length outside [S, T] (S query rows
// over T buffer rows) is clamped into it and fails the run through the
// session's device error flag. Returns that buffer, or null on failure.
const void *gqa_seqlens_from_lengths(RuntimeState *state, hipStream_t stream,
                                     const void *kv_seqlen, int64_t B,
                                     int64_t S, int64_t T,
                                     int32_t kv_seqlen_key);

// seqlens_k[0] (int32, total - 1) on the host for B == 1 through the
// per-Compute cache the fused attention reads too, so all layers sharing one
// seqlens_k buffer pay a single D2H. Returns -2 for B != 1 or on failure.
int32_t gqa_read_seqlens_k(RuntimeState *state, hipStream_t stream,
                           const void *seqlens_k, int64_t B);

#endif // HIPDNN_EP_REAL_GQA_FUSED_H
