/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "../runtime_state_internal.h"
#include "error_check_macros.h"
#include "hip_custom_kernels.h"
#include "kv_mirror.h"
#include "runtime_types.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>

#define HIP_CHECK(cmd) HIP_CHECK_GOTO(cmd, cleanup)
#define HIPBLAS_CHECK(cmd) HIPBLAS_CHECK_GOTO(cmd, cleanup)

// Update rule enum values (must match compiler lowering in
// LinearAttentionLowering.cpp)
static constexpr int64_t kUpdateRuleLinear = 0;
static constexpr int64_t kUpdateRuleGated = 1;
static constexpr int64_t kUpdateRuleDelta = 2;
static constexpr int64_t kUpdateRuleGatedDelta = 3;

// Every tensor is `type`; no gate prologue. wrap_linear_attention's path for an
// ordinary op, and the engine its mixed-type fallback runs on widened copies.
// The fallback calls it per batch row and token block, so the op-level profile,
// debug log and KV mirror hook live in wrap_linear_attention, not here.
static int linear_attention_same_type(
    RuntimeState *state, const void *query, const void *key, const void *value,
    const void *past_state, const void *decay, const void *beta, void *output,
    void *present_state, int64_t Hq, int64_t Hkv, int64_t Nk,
    int64_t decay_per_key_dim, int64_t beta_per_head, float scale,
    int64_t chunk_size, int64_t update_rule, int64_t B, int64_t seq_len,
    int64_t dk, int64_t dv, int64_t type) {
  if (type != HIPDNN_EP_DATATYPE_FLOAT && type != HIPDNN_EP_DATATYPE_HALF &&
      type != HIPDNN_EP_DATATYPE_BFLOAT16) {
    fprintf(stderr,
            "error: [linear_attention] ERROR: unsupported element type %lld "
            "(expect HIPDNN_EP_DATATYPE_FLOAT/HALF/BFLOAT16)\n",
            (long long)type);
    return -1;
  }

  const int64_t elem_size = hipdnn_ep_datatype_size(type);
  if (elem_size <= 0) {
    fprintf(
        stderr,
        "error: [linear_attention] ERROR: invalid elem_size from type %lld\n",
        (long long)type);
    return -1;
  }

  // Validate required inputs
  if (!query || !key || !value || !output || !present_state) {
    fprintf(stderr,
            "error: [linear_attention] ERROR: null required pointer "
            "(query=%p key=%p value=%p output=%p present_state=%p)\n",
            query, key, value, output, present_state);
    return -1;
  }

  // Validate update rule constraints
  if ((update_rule == kUpdateRuleGated ||
       update_rule == kUpdateRuleGatedDelta) &&
      !decay) {
    fprintf(
        stderr,
        "error: [linear_attention] ERROR: decay is required for rule=%lld\n",
        (long long)update_rule);
    return -1;
  }
  if ((update_rule == kUpdateRuleDelta ||
       update_rule == kUpdateRuleGatedDelta) &&
      !beta) {
    fprintf(stderr,
            "error: [linear_attention] ERROR: beta is required for rule=%lld\n",
            (long long)update_rule);
    return -1;
  }

  // The HIP decode kernel supports all four decay/beta layout combinations:
  //   decay_per_key_dim=1 -> [B, T, H_kv * d_k]
  //   decay_per_key_dim=0 -> [B, T, H_kv]        (broadcast across d_k)
  //   beta_per_head=1     -> [B, T, H_kv]
  //   beta_per_head=0     -> [B, T, 1]           (broadcast across H_kv)
  // The flags are forwarded to hip_linear_attention_decode below.

  void *hip_stream = hipdnn_ep_state_get_stream(state);
  if (!hip_stream) {
    fprintf(stderr,
            "error: [linear_attention] ERROR: failed to get HIP stream\n");
    return -1;
  }

  hipblasLtHandle_t blaslt_handle =
      (hipblasLtHandle_t)hipdnn_ep_state_get_hipblas_handle(state);
  if (!blaslt_handle) {
    fprintf(
        stderr,
        "error: [linear_attention] ERROR: failed to get hipBLASLt handle\n");
    return -1;
  }

  // When 0.0 (default), derives d_k = query.shape[-1] / q_num_heads and uses
  // 1/sqrt(d_k). Set explicitly to override.
  if (scale == 0.0f && dk > 0)
    scale = 1.0f / sqrtf((float)dk);

  // Output head count = max(Hq, Hkv).  In standard GQA (Hq >= Hkv) the output
  // is packed in Q-head order; in inverse GQA it is packed in KV-head order.
  const int64_t Hout = Hq >= Hkv ? Hq : Hkv;

  // State size per batch per head: dk * dv elements
  const int64_t state_bytes = dk * dv * elem_size;
  int64_t total_state_bytes = B * Hkv * state_bytes;

  // Per-token stride (in bytes) for each packed [B, T, H*D] tensor. The
  // kernel indexes into the packed layout directly using seq_len as the
  // per-batch stride, so we only need to advance the base pointer by one
  // token between iterations -- no intermediate gather/scatter buffers.
  //
  //   query  : Hq  * dk      key    : Nk   * dk (may be < Hkv*dk)
  //   value  : Hkv * dv      output : Hout * dv (Hout = max(Hq, Hkv))
  //   decay_per_key_dim==1 -> Hkv * dk;   ==0 -> Hkv
  //   beta_per_head==1     -> Hkv;        ==0 -> 1
  //
  // Declared BEFORE the first HIP_CHECK below so the `goto cleanup` paths
  // inside HIP_CHECK don't bypass their initialization. C++ forbids jumping
  // past a variable's initialization to a later label (the "cannot jump from
  // this goto statement to its label" error clang emits on linux; MSVC is
  // historically lax about this and accepted the previous ordering).
  const int64_t q_token_bytes = Hq * dk * elem_size;
  const int64_t k_token_bytes = Nk * dk * elem_size;
  const int64_t v_token_bytes = Hkv * dv * elem_size;
  const int64_t o_token_bytes = Hout * dv * elem_size;
  const int64_t decay_token_bytes =
      (decay_per_key_dim ? Hkv * dk : Hkv) * elem_size;
  const int64_t beta_token_bytes = (beta_per_head ? Hkv : 1) * elem_size;

  int result = 0;

  // Decode and short bursts (speculative verify) run every step in one launch
  // that reads past_state and writes present_state directly, so they skip the
  // state copy below as well as the chunked scan's extra launches.
  if (seq_len <= hipdnn_ep_la_burst_max_tokens()) {
    const int rc = hip_linear_attention_burst(
        hip_stream, query, key, value, decay, beta, past_state, present_state,
        output, B, seq_len, Hq, Hkv, Nk, dk, dv, scale, update_rule,
        decay_per_key_dim, beta_per_head, type, type, /*decay_bias=*/nullptr,
        /*decay_scale=*/nullptr, /*beta_sigmoid=*/0);
    if (rc == 0) {
      RUNTIME_DEBUG_LOG("[linear_attention] burst kernel (%lld token(s))\n",
                        (long long)seq_len);
      goto cleanup;
    }
    if (rc < 0) {
      fprintf(stderr, "[linear_attention] ERROR: burst kernel failed (%d)\n",
              rc);
      result = -1;
      goto cleanup;
    }
  }

  // Initialize present_state from past_state (or zeros) before dispatching any
  // update rule or execution path. Use a compute-stream kernel rather than
  // hipMemcpyAsync(D2D): LA state may live in host-mapped memory, where the
  // copy-engine path degenerates into a synchronous host-staged transfer and
  // drains the compute queue. outer_rank=0 expresses one contiguous row, so
  // this single launch covers the entire state for decode, per-token prefill,
  // chunked prefill, and the chunked-path fallback.
  //
  // Skip initialization when the buffers alias. Under a shared-buffer binding
  // the recurrent state is already in present_state and all paths update it in
  // place, so copying it to itself would be a semantic no-op.
  if (past_state) {
    if (past_state != present_state) {
      const int copy_result = hip_strided_copy(
          hip_stream, present_state, past_state, elem_size,
          /*outer_rank=*/0, /*outer_sizes=*/nullptr,
          /*src_outer_strides=*/nullptr, /*dst_outer_strides=*/nullptr,
          /*row_elems=*/B * Hkv * dk * dv, /*outer_total=*/1);
      if (copy_result != 0) {
        fprintf(stderr,
                "[linear_attention] ERROR: state copy kernel failed (%d)\n",
                copy_result);
        result = -1;
        goto cleanup;
      }
    }
  } else {
    HIP_CHECK(hipMemsetAsync(present_state, 0, total_state_bytes,
                             (hipStream_t)hip_stream));
  }

  // Fast path: prefill (seq_len > 1) of the gated and gated_delta rules is
  // handled by a chunked-parallel affine scan. This replaces ~seq_len
  // per-token launches per layer. The launcher returns 1 when it declines an
  // unsupported config; we then fall back to the per-token loop below.
  if ((update_rule == kUpdateRuleGated ||
       update_rule == kUpdateRuleGatedDelta) &&
      seq_len > 1) {
    // The chunk-parallel path needs a device scratch arena sized to this shape
    // and rule; the two rules run different kernels and need different layouts.
    // It lives in the per-session RuntimeState::la_scratch pool
    // (grow-on-demand, freed in hipdnn_ep_state_cleanup) -- same policy as
    // qmoe/conv scratch -- rather than a process-static buffer. If
    // sizing/growth fails we pass a null scratch and the launcher declines
    // (rc=1 -> per-token loop below).
    void *la_scratch = nullptr;
    size_t la_bytes = hip_linear_attention_prefill_scratch_bytes(
        (int)B, (int)seq_len, (int)Hkv, (int)dk, (int)dv, update_rule);
    if (la_bytes > 0 &&
        hipdnn_ep_state_ensure_la_scratch(state, la_bytes) == 0) {
      la_scratch = hipdnn_ep_state_get_la_scratch(state);
    }
    int rc = hip_linear_attention_prefill_chunked(
        hip_stream, query, key, value, decay, beta, present_state, output, B,
        seq_len, Hq, Hkv, Nk, dk, dv, scale, update_rule, decay_per_key_dim,
        beta_per_head, type, la_scratch, la_bytes);
    if (rc == 0) {
      RUNTIME_DEBUG_LOG(
          "[linear_attention] prefill via chunked-parallel kernel (%lld "
          "token(s))\n",
          (long long)seq_len);
      goto cleanup;
    }
    if (rc < 0) {
      fprintf(stderr,
              "[linear_attention] ERROR: chunked prefill kernel failed (%d)\n",
              rc);
      result = -1;
      goto cleanup;
    }
    RUNTIME_DEBUG_LOG(
        "[linear_attention] chunked prefill declined (rc=%d); falling back to "
        "per-token loop\n",
        rc);
  }

  RUNTIME_DEBUG_LOG(
      "[linear_attention] dispatching %lld token(s) via per-step decode "
      "kernel\n",
      (long long)seq_len);

  // Unified path for decode (seq_len==1) and prefill (seq_len>1):
  // advance the base pointers by t * token_bytes and let the kernel use
  // seq_len as the per-batch stride. decay/beta layout flags are passed
  // through so the kernel can select the appropriate access pattern.
  for (int64_t t = 0; t < seq_len; ++t) {
    const void *q_t = (const char *)query + t * q_token_bytes;
    const void *k_t = (const char *)key + t * k_token_bytes;
    const void *v_t = (const char *)value + t * v_token_bytes;
    const void *decay_t =
        decay ? (const void *)((const char *)decay + t * decay_token_bytes)
              : nullptr;
    const void *beta_t =
        beta ? (const void *)((const char *)beta + t * beta_token_bytes)
             : nullptr;
    void *o_t = (char *)output + t * o_token_bytes;

    int kern_result = hip_linear_attention_decode(
        hip_stream, q_t, k_t, v_t, decay_t, beta_t, present_state, o_t, B,
        seq_len, Hq, Hkv, Nk, dk, dv, scale, update_rule, decay_per_key_dim,
        beta_per_head, type);
    if (kern_result != 0) {
      fprintf(stderr,
              "[linear_attention] ERROR: decode kernel failed at t=%lld "
              "(%d)\n",
              (long long)t, kern_result);
      result = -1;
      goto cleanup;
    }
  }

  RUNTIME_DEBUG_LOG("[linear_attention] completed %lld token(s)\n",
                    (long long)seq_len);

cleanup:
  return result;
}

// Tokens per block of linear_attention_typed's widening fallback.
static constexpr int64_t kMixedBlockTokens = 1024;

// query/key/value/beta/output typed io_type, past_state/decay/present_state
// typed state_type (an fp32 recurrence fed by fp16/bf16 activations); no gate
// prologue. Equal types take linear_attention_same_type.
static int linear_attention_typed(
    RuntimeState *state, const void *query, const void *key, const void *value,
    const void *past_state, const void *decay, const void *beta, void *output,
    void *present_state, int64_t Hq, int64_t Hkv, int64_t Nk,
    int64_t decay_per_key_dim, int64_t beta_per_head, float scale,
    int64_t chunk_size, int64_t update_rule, int64_t B, int64_t seq_len,
    int64_t dk, int64_t dv, int64_t io_type, int64_t state_type) {
  if (io_type == state_type)
    return linear_attention_same_type(
        state, query, key, value, past_state, decay, beta, output,
        present_state, Hq, Hkv, Nk, decay_per_key_dim, beta_per_head, scale,
        chunk_size, update_rule, B, seq_len, dk, dv, state_type);

  const int64_t io_size = hipdnn_ep_datatype_size(io_type);
  const int64_t state_size = hipdnn_ep_datatype_size(state_type);
  if (io_size <= 0 || state_size <= 0) {
    fprintf(stderr,
            "[linear_attention] ERROR: unsupported mixed types io=%lld "
            "state=%lld\n",
            (long long)io_type, (long long)state_type);
    return -1;
  }

  if (seq_len <= hipdnn_ep_la_burst_max_tokens()) {
    float burst_scale = scale;
    if (burst_scale == 0.0f && dk > 0)
      burst_scale = 1.0f / sqrtf((float)dk);
    const int rc = hip_linear_attention_burst(
        hipdnn_ep_state_get_stream(state), query, key, value, decay, beta,
        past_state, present_state, output, B, seq_len, Hq, Hkv, Nk, dk, dv,
        burst_scale, update_rule, decay_per_key_dim, beta_per_head, io_type,
        state_type, /*decay_bias=*/nullptr, /*decay_scale=*/nullptr,
        /*beta_sigmoid=*/0);
    if (rc <= 0) {
      if (rc < 0)
        fprintf(stderr,
                "[linear_attention] ERROR: mixed burst kernel failed (%d)\n",
                rc);
      return rc;
    }
  }

  // The other paths take one element type, so widen the per-token tensors to
  // the state type, run them, and narrow the output. Each batch row runs on
  // its own, in blocks of kMixedBlockTokens tokens, so the widened copies
  // stay one block long however long the prompt is; a block continues from
  // the state the previous one left in present_state.
  const int64_t Hout = Hq >= Hkv ? Hq : Hkv;
  const int64_t block = std::min<int64_t>(seq_len, kMixedBlockTokens);
  const int64_t beta_elems = beta_per_head ? Hkv : 1;
  const int64_t decay_elems = decay_per_key_dim ? Hkv * dk : Hkv;
  const int64_t state_elems = Hkv * dk * dv;
  const int64_t capacity[] = {block * Hq * dk, block * Nk * dk,
                              block * Hkv * dv, beta ? block * beta_elems : 0,
                              block * Hout * dv};
  size_t offsets[5];
  size_t needed = 0;
  for (int i = 0; i < 5; ++i) {
    offsets[i] = needed;
    needed +=
        (static_cast<size_t>(capacity[i] * state_size) + 255) & ~size_t(255);
  }
  if (state->la_mixed_scratch_size < needed) {
    if (state->la_mixed_scratch) {
      if (hipdnn_ep_state_device_free(state, state->la_mixed_scratch) !=
          hipSuccess)
        return -1;
      state->la_mixed_scratch = nullptr;
      state->la_mixed_scratch_size = 0;
    }
    if (hipdnn_ep_state_device_alloc(state, &state->la_mixed_scratch, needed) !=
        hipSuccess) {
      fprintf(stderr,
              "[linear_attention] ERROR: mixed scratch alloc failed (%zu "
              "bytes)\n",
              needed);
      return -1;
    }
    state->la_mixed_scratch_size = needed;
  }
  void *wide[5];
  for (int i = 0; i < 5; ++i)
    wide[i] = capacity[i] > 0
                  ? static_cast<char *>(state->la_mixed_scratch) + offsets[i]
                  : nullptr;

  auto advance = [](const void *p, int64_t elems, int64_t elem_bytes) {
    return p ? static_cast<const char *>(p) + elems * elem_bytes : nullptr;
  };
  for (int64_t b = 0; b < B; ++b) {
    const void *row_past = advance(past_state, b * state_elems, state_size);
    void *row_present =
        const_cast<char *>(advance(present_state, b * state_elems, state_size));
    for (int64_t t0 = 0; t0 < seq_len; t0 += block) {
      const int64_t n = std::min(block, seq_len - t0);
      const int64_t tok = b * seq_len + t0;
      const int64_t counts[] = {n * Hq * dk, n * Nk * dk, n * Hkv * dv,
                                beta ? n * beta_elems : 0, n * Hout * dv};
      const void *io_in[] = {advance(query, tok * Hq * dk, io_size),
                             advance(key, tok * Nk * dk, io_size),
                             advance(value, tok * Hkv * dv, io_size),
                             advance(beta, tok * beta_elems, io_size)};
      for (int i = 0; i < 4; ++i) {
        if (wide[i] && wrap_cast(state, const_cast<void *>(io_in[i]), wide[i],
                                 counts[i], io_type, state_type) != 0)
          return -1;
      }
      if (linear_attention_same_type(
              state, wide[0], wide[1], wide[2],
              t0 == 0 ? row_past : row_present,
              advance(decay, tok * decay_elems, state_size), wide[3], wide[4],
              row_present, Hq, Hkv, Nk, decay_per_key_dim, beta_per_head, scale,
              chunk_size, update_rule, /*B=*/1, n, dk, dv, state_type) != 0)
        return -1;
      void *out_c =
          const_cast<char *>(advance(output, tok * Hout * dv, io_size));
      if (wrap_cast(state, wide[4], out_c, counts[4], state_type, io_type) != 0)
        return -1;
    }
  }
  return 0;
}

// Applies the gate prologue, if any, in front of linear_attention_typed.
static int linear_attention_gated(
    RuntimeState *state, const void *query, const void *key, const void *value,
    const void *past_state, const void *decay, const void *beta, void *output,
    void *present_state, int64_t Hq, int64_t Hkv, int64_t Nk,
    int64_t decay_per_key_dim, int64_t beta_per_head, float scale,
    int64_t chunk_size, int64_t update_rule, int64_t B, int64_t seq_len,
    int64_t dk, int64_t dv, int64_t io_type, int64_t state_type,
    const float *decay_bias, const float *decay_scale, int64_t beta_sigmoid) {
  const bool gated_decay = decay && decay_scale;
  if (!gated_decay && !(beta && beta_sigmoid))
    return linear_attention_typed(
        state, query, key, value, past_state, decay, beta, output,
        present_state, Hq, Hkv, Nk, decay_per_key_dim, beta_per_head, scale,
        chunk_size, update_rule, B, seq_len, dk, dv, io_type, state_type);

  if (gated_decay && (!decay_bias || state_type != HIPDNN_EP_DATATYPE_FLOAT ||
                      decay_per_key_dim)) {
    fprintf(stderr, "[linear_attention] ERROR: gated decay needs a per-head "
                    "decay, decay_bias and an fp32 state\n");
    return -1;
  }
  const bool sigmoid_beta = beta && beta_sigmoid;

  if (seq_len <= hipdnn_ep_la_burst_max_tokens()) {
    float burst_scale = scale;
    if (burst_scale == 0.0f && dk > 0)
      burst_scale = 1.0f / sqrtf((float)dk);
    const int rc = hip_linear_attention_burst(
        hipdnn_ep_state_get_stream(state), query, key, value, decay, beta,
        past_state, present_state, output, B, seq_len, Hq, Hkv, Nk, dk, dv,
        burst_scale, update_rule, decay_per_key_dim, beta_per_head, io_type,
        state_type, gated_decay ? decay_bias : nullptr,
        gated_decay ? decay_scale : nullptr, sigmoid_beta ? 1 : 0);
    if (rc <= 0) {
      if (rc < 0)
        fprintf(stderr,
                "[linear_attention] ERROR: gated burst kernel failed (%d)\n",
                rc);
      return rc;
    }
  }

  // The other paths read plain decay and beta: materialize them first.
  const int64_t io_size = hipdnn_ep_datatype_size(io_type);
  if (io_size <= 0)
    return -1;
  const int64_t tokens = B * seq_len;
  const int64_t n_decay = gated_decay ? tokens * Hkv : 0;
  const int64_t n_beta = sigmoid_beta ? tokens * (beta_per_head ? Hkv : 1) : 0;
  const size_t decay_bytes =
      (static_cast<size_t>(n_decay) * sizeof(float) + 255) & ~size_t(255);
  const size_t needed = decay_bytes + static_cast<size_t>(n_beta * io_size);
  if (needed > 0 && state->la_gate_scratch_size < needed) {
    if (state->la_gate_scratch) {
      if (hipdnn_ep_state_device_free(state, state->la_gate_scratch) !=
          hipSuccess)
        return -1;
      state->la_gate_scratch = nullptr;
      state->la_gate_scratch_size = 0;
    }
    if (hipdnn_ep_state_device_alloc(state, &state->la_gate_scratch, needed) !=
        hipSuccess) {
      fprintf(stderr,
              "[linear_attention] ERROR: gate scratch alloc failed (%zu "
              "bytes)\n",
              needed);
      return -1;
    }
    state->la_gate_scratch_size = needed;
  }
  float *g_out =
      n_decay > 0 ? static_cast<float *>(state->la_gate_scratch) : nullptr;
  void *beta_out =
      n_beta > 0 ? static_cast<char *>(state->la_gate_scratch) + decay_bytes
                 : nullptr;
  if (hip_linear_attention_gate_prep(hipdnn_ep_state_get_stream(state), decay,
                                     decay_bias, decay_scale, g_out, n_decay,
                                     Hkv, beta, beta_out, n_beta, io_type) != 0)
    return -1;
  return linear_attention_typed(
      state, query, key, value, past_state, g_out ? g_out : decay,
      beta_out ? beta_out : beta, output, present_state, Hq, Hkv, Nk,
      decay_per_key_dim, beta_per_head, scale, chunk_size, update_rule, B,
      seq_len, dk, dv, io_type, state_type);
}

extern "C" int wrap_linear_attention(
    RuntimeState *state, const void *query, const void *key, const void *value,
    const void *past_state, const void *decay, const void *beta, void *output,
    void *present_state, int64_t Hq, int64_t Hkv, int64_t Nk,
    int64_t decay_per_key_dim, int64_t beta_per_head, float scale,
    int64_t chunk_size, int64_t update_rule, int64_t B, int64_t seq_len,
    int64_t dk, int64_t dv, int64_t io_type, int64_t state_type,
    const float *decay_bias, const float *decay_scale, int64_t beta_sigmoid) {
  // One profile record and one log pair per op, whichever path it takes.
  OP_PROFILE(
      "linear_attention",
      [&] {
        char b[64];
        snprintf(b, sizeof(b),
                 "b=%lld,sq=%lld,hq=%lld,hkv=%lld,dk=%lld,dv=%lld",
                 (long long)B, (long long)seq_len, (long long)Hq,
                 (long long)Hkv, (long long)dk, (long long)dv);
        return std::string(b);
      },
      state);

  RUNTIME_DEBUG_LOG(
      "[linear_attention] enter: B=%lld seq_len=%lld q_heads=%lld "
      "kv_heads=%lld "
      "n_k=%lld d_k=%lld d_v=%lld scale=%.6f chunk=%lld rule=%lld "
      "io=%s(%lld) state=%s(%lld)\n",
      (long long)B, (long long)seq_len, (long long)Hq, (long long)Hkv,
      (long long)Nk, (long long)dk, (long long)dv, (double)scale,
      (long long)chunk_size, (long long)update_rule,
      hipdnn_ep_datatype_name(io_type), (long long)io_type,
      hipdnn_ep_datatype_name(state_type), (long long)state_type);

  RUNTIME_DEBUG_LOG("[linear_attention] layout: decay_per_key_dim=%lld "
                    "beta_per_head=%lld\n",
                    (long long)decay_per_key_dim, (long long)beta_per_head);

  RUNTIME_DEBUG_LOG("[linear_attention] ptrs: query=%p key=%p value=%p "
                    "past_state=%p decay=%p beta=%p output=%p "
                    "present_state=%p\n",
                    query, key, value, past_state, decay, beta, output,
                    present_state);

  const int result = linear_attention_gated(
      state, query, key, value, past_state, decay, beta, output, present_state,
      Hq, Hkv, Nk, decay_per_key_dim, beta_per_head, scale, chunk_size,
      update_rule, B, seq_len, dk, dv, io_type, state_type, decay_bias,
      decay_scale, beta_sigmoid);

  RUNTIME_DEBUG_LOG("[linear_attention] exit result=%d\n", result);
  // Every path returns here, with all batch rows and token blocks submitted.
  return hipdnn_ep_kv_mirror_after_layer(state, result, present_state);
}
