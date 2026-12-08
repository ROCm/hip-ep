/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "hip_custom_kernels.h"
#include <cstdlib>
#include <cstring>

#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>

namespace {

// Picks the buffer one cache is updated in. When the output is the input
// buffer the update is done in place. A distinct output first receives a copy
// of the whole input cache: blocks this call does not write must still appear
// in the result. Partially overlapping buffers have no defined copy result and
// are rejected.
int resolve_cache_target(void *cache, void *cache_out, size_t bytes,
                         const char *name, void **target) {
  *target = cache;
  if (cache_out == cache)
    return 0;
  const uintptr_t src = reinterpret_cast<uintptr_t>(cache);
  const uintptr_t dst = reinterpret_cast<uintptr_t>(cache_out);
  if (!cache || !cache_out || bytes > UINTPTR_MAX - src ||
      bytes > UINTPTR_MAX - dst || (src < dst + bytes && dst < src + bytes)) {
    fprintf(stderr,
            "error: [REAL] wrap_paged_attention: %s cache buffers are null, "
            "overflow the address range or partially overlap\n",
            name);
    return -1;
  }
  // std::call_once is avoided: this file is also compiled to bitcode that the
  // JIT links without the C++ runtime library.
  static std::atomic_flag warned = ATOMIC_FLAG_INIT;
  if (!warned.test_and_set(std::memory_order_relaxed))
    fprintf(stderr,
            "wrap_paged_attention: cache outputs are distinct buffers "
            "from the cache inputs; copying the caches on every call. "
            "Bind each output to its input buffer to avoid the copy.\n");
  // The native entry copies after metadata validation, guarded by the
  // shared session status. No writes precede that validation.
  *target = cache_out;
  return 0;
}

} // namespace

int wrap_paged_attention(RuntimeState *state, void *query, void *key,
                         void *value, void *key_cache, void *value_cache,
                         void *cumulative_sequence_length, void *past_seqlens,
                         void *block_table, void *cos_cache, void *sin_cache,
                         void *output, void *key_cache_out,
                         void *value_cache_out, int64_t num_heads,
                         int64_t kv_num_heads, int64_t do_rotary,
                         int64_t rotary_interleaved, int64_t local_window_size,
                         float scale, int64_t num_tokens, int64_t query_dim1,
                         int64_t element_size_bytes, int64_t batch,
                         int64_t num_blocks, int64_t block_size,
                         int64_t head_size, int64_t max_blocks) {
  (void)cos_cache;
  (void)sin_cache;
  const auto stream =
      state ? static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state))
            : nullptr;
  auto *status = state ? static_cast<int32_t *>(
                             hipdnn_ep_state_get_error_flag_device_ptr(state))
                       : nullptr;
  auto fail = [&](int code, const char *reason) {
    fprintf(stderr, "error: [REAL] wrap_paged_attention: %s (status=%d)\n",
            reason, code);
    if (stream && status)
      (void)hip_paged_attention_latch_status(stream, status, code);
    return code;
  };
  if (!state)
    return fail(HIP_PAGED_ATTENTION_INVALID_ARGUMENT, "null state");
  if (!stream || !status || batch < 1 || batch > INT32_MAX || num_tokens < 0 ||
      num_tokens > INT32_MAX || num_heads < 1 || num_heads > INT32_MAX ||
      kv_num_heads < 1 || kv_num_heads > INT32_MAX ||
      num_heads % kv_num_heads || num_blocks < 1 || num_blocks > INT32_MAX ||
      block_size < 1 || block_size > INT32_MAX || max_blocks < 1 ||
      max_blocks > INT32_MAX || head_size < 1 || head_size > INT32_MAX ||
      query_dim1 != num_heads * head_size || local_window_size < -1 ||
      local_window_size > INT32_MAX || !std::isfinite(scale))
    return fail(HIP_PAGED_ATTENTION_INVALID_ARGUMENT, "invalid arguments");
  // As in main, interleaving is irrelevant when embedded rotary is disabled.
  (void)rotary_interleaved;
  if (scale < 0 || element_size_bytes != 2 || do_rotary != 0) {
    fprintf(
        stderr,
        "error: [REAL] wrap_paged_attention: expected element_size_bytes=2, "
        "do_rotary=0 and nonnegative scale, got %lld, %lld and %g\n",
        (long long)element_size_bytes, (long long)do_rotary, (double)scale);
    return fail(HIP_PAGED_ATTENTION_UNSUPPORTED, "unsupported configuration");
  }
  if (num_tokens &&
      (!query || !key || !value || !key_cache || !value_cache ||
       !cumulative_sequence_length || !past_seqlens || !block_table || !output))
    return fail(HIP_PAGED_ATTENTION_INVALID_ARGUMENT, "null input or output");
  OP_PROFILE(
      "paged_attention",
      [&] {
        char shape[192];
        std::snprintf(shape, sizeof(shape),
                      "b%lld_t%lld_h%lld_g%lld_d%lld_s%lld_window%lld",
                      (long long)batch, (long long)num_tokens,
                      (long long)num_heads, (long long)kv_num_heads,
                      (long long)head_size, (long long)block_size,
                      (long long)local_window_size);
        return std::string(shape);
      },
      state);
  size_t cache_bytes = 2;
  for (const int64_t dimension :
       {num_blocks, block_size, kv_num_heads, head_size}) {
    if (size_t(dimension) > SIZE_MAX / cache_bytes)
      return fail(HIP_PAGED_ATTENTION_INVALID_ARGUMENT, "cache size overflow");
    cache_bytes *= size_t(dimension);
  }
  void *key_target = nullptr;
  void *value_target = nullptr;
  if (resolve_cache_target(key_cache, key_cache_out, cache_bytes, "key",
                           &key_target) ||
      resolve_cache_target(value_cache, value_cache_out, cache_bytes, "value",
                           &value_target))
    return fail(HIP_PAGED_ATTENTION_INVALID_ARGUMENT, "invalid cache targets");
  if (!num_tokens) {
    const int rc = hip_paged_attention_copy_cache_checked(
        stream, key_cache, value_cache, key_target, value_target, cache_bytes,
        status);
    return rc ? fail(rc, "cache copy failed") : 0;
  }
  const size_t bytes = hip_paged_attention_scratch_bytes(
      num_heads, kv_num_heads, num_tokens, head_size, batch, block_size,
      max_blocks);
  if (!bytes) {
    fprintf(stderr,
            "error: [REAL] wrap_paged_attention: scratch size is zero for "
            "num_heads=%lld kv_num_heads=%lld num_tokens=%lld head_size=%lld "
            "batch=%lld block_size=%lld max_blocks=%lld\n",
            (long long)num_heads, (long long)kv_num_heads,
            (long long)num_tokens, (long long)head_size, (long long)batch,
            (long long)block_size, (long long)max_blocks);
    return fail(HIP_PAGED_ATTENTION_HIP_ERROR, "invalid scratch size");
  }
  if (hipdnn_ep_state_ensure_paged_attention_scratch(state, bytes))
    return fail(HIP_PAGED_ATTENTION_HIP_ERROR, "scratch allocation failed");
  hip_paged_attention_f16_desc d{};
  d.q = query;
  d.k_new = key;
  d.v_new = value;
  d.k_pool = key_target;
  d.v_pool = value_target;
  d.o = output;
  d.cum = static_cast<const int32_t *>(cumulative_sequence_length);
  d.past_seqlens = static_cast<const int32_t *>(past_seqlens);
  d.block_table = static_cast<const int32_t *>(block_table);
  d.batch = int(batch);
  d.tokens = int(num_tokens);
  d.num_heads = int(num_heads);
  d.kv_num_heads = int(kv_num_heads);
  d.head_dim = int(head_size);
  d.num_pages = int(num_blocks);
  d.page_size = int(block_size);
  d.table_columns = int(max_blocks);
  d.local_window_size = int(local_window_size);
  d.scale = scale;
  // The kernel bridge reads fresh metadata and selects the existing measured
  // geometry. Completion consumes the session flag, as in other async ops.
  const int rc = hip_paged_attention_f16_runtime(
      stream, &d, hipdnn_ep_state_get_paged_attention_scratch(state), bytes,
      static_cast<hip_paged_attention_runtime_info *>(
          hipdnn_ep_state_get_paged_attention_info_host(state)),
      static_cast<hip_paged_attention_runtime_info *>(
          hipdnn_ep_state_get_paged_attention_info_device(state)),
      status, key_cache, value_cache);
  if (!rc && _opProf)
    if (const char *key = hip_paged_attention_runtime_last_key())
      _opProf->shape = key;
  return rc ? fail(rc, "native Page call failed") : 0;
}
