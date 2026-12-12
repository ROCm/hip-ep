/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "hip_custom_kernels.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

namespace {

size_t cacheBytes(size_t elementBytes,
                  std::initializer_list<int64_t> dimensions) {
  for (const auto dimension : dimensions) {
    if (dimension <= 0 || uint64_t(dimension) > SIZE_MAX / elementBytes)
      return 0;
    elementBytes *= size_t(dimension);
  }
  return elementBytes;
}

bool disjointCaches(const void *key, const void *value, size_t bytes) {
  const auto first = reinterpret_cast<uintptr_t>(key);
  const auto second = reinterpret_cast<uintptr_t>(value);
  return first && second && bytes && bytes <= UINTPTR_MAX - first &&
         bytes <= UINTPTR_MAX - second &&
         (first < second ? second - first : first - second) >= bytes;
}

bool validCacheBindings(const void *key, const void *value, const void *keyOut,
                        const void *valueOut, size_t bytes) {
  return disjointCaches(key, value, bytes) &&
         (keyOut == key || disjointCaches(key, keyOut, bytes)) &&
         (valueOut == value || disjointCaches(value, valueOut, bytes)) &&
         disjointCaches(key, valueOut, bytes) &&
         disjointCaches(keyOut, value, bytes) &&
         disjointCaches(keyOut, valueOut, bytes);
}

int RecordFailure(void *stream, void *error_flag) {
  const auto status = hipMemsetAsync(error_flag, 0xff, sizeof(int),
                                     static_cast<hipStream_t>(stream));
  if (status != hipSuccess) {
    std::fprintf(stderr,
                 "HIP PagedAttention cannot record execution failure: %s\n",
                 hipGetErrorString(status));
    std::abort();
  }
  return -1;
}

// Picks the buffer one cache is updated in. When the output is the input
// buffer the update is done in place. A distinct output first receives a copy
// of the whole input cache: blocks this call does not write must still appear
// in the result. Partially overlapping buffers have no defined copy result and
// are rejected.
int resolve_cache_target(hipStream_t stream, void *cache, void *cache_out,
                         size_t bytes, const char *name, void **target) {
  *target = cache;
  if (cache_out == cache)
    return 0;
  const uintptr_t src = reinterpret_cast<uintptr_t>(cache);
  const uintptr_t dst = reinterpret_cast<uintptr_t>(cache_out);
  if (!cache || !cache_out || bytes > UINTPTR_MAX - src ||
      bytes > UINTPTR_MAX - dst) {
    fprintf(stderr,
            "error: [REAL] wrap_paged_attention: invalid %s cache range\n",
            name);
    return -1;
  }
  if (src < dst + bytes && dst < src + bytes) {
    fprintf(stderr,
            "error: [REAL] wrap_paged_attention: %s cache input and output "
            "partially overlap\n",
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

int wrap_paged_attention_int8(
    RuntimeState *state, int op_state_slot, void *query, void *key, void *value,
    void *past_key, void *past_value, void *cumulative, void *past_lengths,
    void *table, void *key_scale, void *value_scale, void *output,
    void *present_key, void *present_value, int64_t tokens, int64_t key_tokens,
    int64_t value_tokens, int64_t output_tokens, int64_t batch,
    int64_t cumulative_count, int64_t table_rows, int64_t table_columns,
    int64_t key_blocks, int64_t key_page_size, int64_t value_blocks,
    int64_t value_page_size, int64_t present_key_blocks,
    int64_t present_key_page_size, int64_t present_value_blocks,
    int64_t present_value_page_size, int64_t heads, int64_t kv_heads,
    float scale, int64_t residual_bits) {
  if (!state)
    return -1;
  auto stream = hipdnn_ep_state_get_stream(state);
  auto *error =
      static_cast<int *>(hipdnn_ep_state_get_error_flag_device_ptr(state));
  if (!stream || !error)
    return -1;
  OP_PROFILE(
      "paged_attention_int8",
      [&] {
        char b[96];
        snprintf(b, sizeof(b), "t=%lld,b=%lld,h=%lld,kvh=%lld",
                 (long long)tokens, (long long)batch, (long long)heads,
                 (long long)kv_heads);
        return std::string(b);
      },
      state);
  const auto fail = [&](const char *message) {
    std::fprintf(stderr, "HIP INT8 PagedAttention: %s\n", message);
    return RecordFailure(stream, error);
  };
  const auto execute = [state](int status) {
    hipdnn_ep_state_record_execution_status(state, status);
    return status;
  };
  if (!query || !key || !value || !past_key || !past_value || !cumulative ||
      !past_lengths || !table || !key_scale || !value_scale || !output ||
      tokens <= 0 || tokens > INT_MAX || batch <= 0 || batch > tokens ||
      batch > 65535 || cumulative_count != batch + 1 || table_rows != batch ||
      key_tokens != tokens || value_tokens != tokens ||
      output_tokens != tokens || table_columns <= 0 ||
      table_columns > INT_MAX || key_blocks <= 0 || key_blocks > INT_MAX ||
      key_page_size < 16 || key_page_size > 4096 ||
      (key_page_size & (key_page_size - 1)) != 0 || heads <= 0 ||
      heads > 65535 || kv_heads <= 0 || kv_heads > heads ||
      heads % kv_heads != 0 ||
      key_blocks > INT64_MAX / (key_page_size * kv_heads * 256) ||
      (residual_bits != 0 && residual_bits != 8) || !std::isfinite(scale) ||
      scale < 0 || value_blocks != key_blocks ||
      value_page_size != key_page_size || present_key_blocks != key_blocks ||
      present_value_blocks != key_blocks ||
      present_key_page_size != key_page_size ||
      present_value_page_size != key_page_size || past_key == past_value ||
      past_key != present_key || past_value != present_value)
    return fail("invalid geometry, metadata extents or caller-bound aliases");
  const int cache_components = residual_bits ? 2 : 1;
  if (key_blocks >
      INT64_MAX / (key_page_size * kv_heads * 256 * cache_components))
    return fail("cache byte extent overflows int64");
  if (!disjointCaches(past_key, past_value,
                      cacheBytes(cache_components,
                                 {key_blocks, key_page_size, kv_heads, 256})))
    return fail("invalid or overlapping key/value cache ranges");

  const bool decode = tokens == batch;
  // Long KV tiles amortize short-query launches; prefill tiles stay within
  // the same fixed workspace ceiling.
  int query_tile =
      static_cast<int>(std::min<int64_t>(tokens, decode ? 1 : 512));
  int key_tile = tokens <= 32 ? 16384 : 3072;
  const auto workspace_elements = [&](int queries, int keys) {
    return 3 * static_cast<size_t>(heads) * queries * 256 +
           2 * static_cast<size_t>(kv_heads) * keys * 256 +
           static_cast<size_t>(heads) * queries * keys +
           3 * static_cast<size_t>(heads) * queries;
  };
  constexpr size_t workspace_limit = 256 * 1024 * 1024;
  while (query_tile > 64 && workspace_elements(query_tile, key_tile) >
                                workspace_limit / sizeof(float))
    query_tile /= 2;
  while (key_tile > 4096 && workspace_elements(query_tile, key_tile) >
                                workspace_limit / sizeof(float))
    key_tile /= 2;
  const size_t query_elements = static_cast<size_t>(heads) * query_tile * 256;
  const size_t cache_elements = static_cast<size_t>(kv_heads) * key_tile * 256;
  const size_t score_elements =
      static_cast<size_t>(heads) * query_tile * key_tile;
  const size_t elements = workspace_elements(query_tile, key_tile);
  if (elements > workspace_limit / sizeof(float))
    return fail("attention geometry exceeds the bounded workspace");
  auto *scratch =
      static_cast<float *>(hipdnn_ep_state_reserve_paged_attention_scratch(
          state, elements * sizeof(float)));
  if (!scratch)
    return fail("cannot reserve bounded attention workspace");
  float *packed_query = scratch;
  float *packed_key = packed_query + query_elements;
  float *packed_value = packed_key + cache_elements;
  float *scores = packed_value + cache_elements;
  float *partial = scores + score_elements;
  float *accumulator = partial + query_elements;
  float *statistics = accumulator + query_elements;
  if (execute(hip_paged_int8_append(
          stream, static_cast<const float *>(key),
          static_cast<const float *>(value), static_cast<int8_t *>(past_key),
          static_cast<int8_t *>(past_value),
          static_cast<const int32_t *>(cumulative),
          static_cast<const int32_t *>(past_lengths),
          static_cast<const int32_t *>(table),
          static_cast<const float *>(key_scale),
          static_cast<const float *>(value_scale), static_cast<int>(tokens),
          static_cast<int>(batch), static_cast<int>(table_columns),
          static_cast<int>(key_blocks), static_cast<int>(key_page_size),
          static_cast<int>(kv_heads), error,
          static_cast<int>(residual_bits))) != 0)
    return fail("metadata/scale validation or cache append launch failed");

  // Only tiny control vectors cross to the host. Cache and attention tensors
  // stay on device.
  std::vector<int32_t> lengths(static_cast<size_t>(2 * batch + 1));
  int execution_error = 0;
  const auto hip_stream = static_cast<hipStream_t>(stream);
  const auto cumulative_bytes =
      static_cast<size_t>(batch + 1) * sizeof(int32_t);
  const auto past_bytes = static_cast<size_t>(batch) * sizeof(int32_t);
  // Single-request validation already proves cumulative == [0, tokens].
  if (batch == 1)
    lengths[1] = static_cast<int32_t>(tokens);
  const auto cumulative_status =
      batch == 1 ? hipSuccess
                 : hipMemcpyAsync(lengths.data(), cumulative, cumulative_bytes,
                                  hipMemcpyDeviceToHost, hip_stream);
  const auto past_status =
      hipMemcpyAsync(lengths.data() + batch + 1, past_lengths, past_bytes,
                     hipMemcpyDeviceToHost, hip_stream);
  const auto error_status =
      hipMemcpyAsync(&execution_error, error, sizeof(execution_error),
                     hipMemcpyDeviceToHost, hip_stream);
  if (hipStreamSynchronize(hip_stream) != hipSuccess) {
    std::fprintf(stderr,
                 "HIP INT8 PagedAttention cannot drain host readback\n");
    std::abort();
  }
  if (cumulative_status != hipSuccess || past_status != hipSuccess ||
      error_status != hipSuccess) {
    hipdnn_ep_state_record_execution_status(
        state, HIPDNN_EP_ERR_DEVICE_EXECUTION_FAILED);
    return fail("metadata readback failed");
  }
  if (execution_error)
    return fail("invalid page metadata or nonpositive/nonfinite cache scales");

  const char *experimental_decode =
      std::getenv("HIPDNN_EP_EXPERIMENTAL_PAGED_DECODE");
  if (experimental_decode && experimental_decode[0] == '1' &&
      experimental_decode[1] == '\0' && tokens == 1 && batch == 1 &&
      heads == 24 && kv_heads == 4) {
    const int context = lengths[2] + 1;
    const int splits = context <= 2048 ? 64 : context <= 16384 ? 128 : 512;
    if (static_cast<size_t>(heads) * splits * 258 <= elements) {
      int used = 0;
      if (execute(hip_paged_int8_decode(
              stream, static_cast<const float *>(query),
              static_cast<const int8_t *>(past_key),
              static_cast<const int8_t *>(past_value),
              static_cast<const int32_t *>(cumulative),
              static_cast<const int32_t *>(past_lengths),
              static_cast<const int32_t *>(table),
              static_cast<const float *>(key_scale),
              static_cast<const float *>(value_scale), scratch,
              static_cast<float *>(output), static_cast<int>(table_columns),
              static_cast<int>(key_page_size), splits,
              scale == 0 ? 0.0625f : scale, error,
              static_cast<int>(residual_bits), &used)) != 0)
        return fail("experimental paged decode execution failed");
      if (used)
        return 0;
    }
  }

  const int groups = static_cast<int>(heads / kv_heads);
  for (int request = 0; request < batch; ++request) {
    const int start = lengths[request];
    const int end = lengths[request + 1];
    const int prefix = lengths[static_cast<size_t>(batch + 1 + request)];
    for (int begin = start; begin < end;) {
      const int queries = std::min(query_tile, end - begin);
      const int rows = queries * groups;
      const int total = prefix + (begin - start) + queries;
      const auto *query_begin = static_cast<const float *>(query) +
                                static_cast<int64_t>(begin) * heads * 256;
      auto *output_begin = static_cast<float *>(output) +
                           static_cast<int64_t>(begin) * heads * 256;
      const float *query_matrix = packed_query;
      // One query already has the grouped head layout.
      if (tokens == 1 &&
          (reinterpret_cast<uintptr_t>(query_begin) & 255) == 0) {
        query_matrix = query_begin;
      } else if (execute(hip_paged_int8_pack_query(
                     stream, query_begin, packed_query, queries,
                     static_cast<int>(heads), static_cast<int>(kv_heads),
                     error)) != 0) {
        return fail("query packing failed");
      }
      for (int key_begin = 0; key_begin < total; key_begin += key_tile) {
        const int keys = std::min(key_tile, total - key_begin);
        if (execute(hip_paged_int8_pack_cache(
                stream, static_cast<const int8_t *>(past_key),
                static_cast<const int8_t *>(past_value),
                static_cast<const int32_t *>(table) +
                    static_cast<int64_t>(request) * table_columns,
                static_cast<const float *>(key_scale),
                static_cast<const float *>(value_scale), packed_key,
                packed_value, key_begin, keys, static_cast<int>(key_page_size),
                static_cast<int>(kv_heads), error,
                static_cast<int>(residual_bits))) != 0 ||
            wrap_hipblasLtMatmul(state, op_state_slot, query_matrix, packed_key,
                                 scores, rows, keys, 256, kv_heads,
                                 HIPDNN_EP_DATATYPE_FLOAT,
                                 static_cast<int64_t>(keys) * 256, 0, 1) != 0 ||
            execute(hip_paged_int8_softmax(
                stream, scores, statistics, queries, keys,
                static_cast<int>(heads), static_cast<int>(kv_heads),
                prefix + (begin - start), key_begin,
                scale == 0 ? 0.0625f : scale, error)) != 0 ||
            wrap_hipblasLtMatmul(state, op_state_slot, scores, packed_value,
                                 partial, rows, 256, keys, kv_heads,
                                 HIPDNN_EP_DATATYPE_FLOAT,
                                 static_cast<int64_t>(keys) * 256, 0, 0) != 0 ||
            execute(hip_paged_int8_merge(
                stream, partial, accumulator, statistics, output_begin, queries,
                static_cast<int>(heads), static_cast<int>(kv_heads),
                key_begin == 0, key_begin + keys == total, error)) != 0)
          return fail("tiled attention execution failed");
      }
      begin += queries;
    }
  }
  return 0;
}

static int RunPagedAttentionBf16(
    RuntimeState *state, void *query, void *key, void *value, void *past_key,
    void *past_value, void *cumulative, void *past_lengths, void *table,
    void *cos_cache, void *sin_cache, void *q_norm_weight, void *k_norm_weight,
    void *output, void *present_key, void *present_value, int64_t tokens,
    int64_t key_tokens, int64_t value_tokens, int64_t output_tokens,
    int64_t batch, int64_t cumulative_count, int64_t table_rows,
    int64_t table_columns, int64_t key_blocks, int64_t key_page_size,
    int64_t value_blocks, int64_t value_page_size, int64_t present_key_blocks,
    int64_t present_key_page_size, int64_t present_value_blocks,
    int64_t present_value_page_size, int64_t rotary_length, int64_t sin_length,
    int64_t heads, int64_t kv_heads, int64_t local_window_size, float scale,
    float qk_norm_epsilon, bool separate) {
  if (!state)
    return -1;
  auto stream = hipdnn_ep_state_get_stream(state);
  auto error = hipdnn_ep_state_get_error_flag_device_ptr(state);
  if (!stream || !error)
    return -1;
  OP_PROFILE(
      "paged_attention_bf16",
      [&] {
        char b[96];
        snprintf(b, sizeof(b), "t=%lld,b=%lld", (long long)tokens,
                 (long long)batch);
        return std::string(b);
      },
      state);
  const auto fail = [&](const char *message) {
    std::fprintf(stderr, "HIP BF16 PagedAttention: %s\n", message);
    return RecordFailure(stream, error);
  };
  if (!query ||
      (separate &&
       (!key || !value || key_tokens != tokens || value_tokens != tokens)) ||
      tokens <= 0 || tokens > INT_MAX || output_tokens != tokens ||
      batch <= 0 || batch > tokens || batch > 65535 ||
      cumulative_count != batch + 1 || table_rows != batch ||
      table_columns <= 0 || table_columns > INT_MAX || key_blocks <= 0 ||
      key_blocks > INT_MAX || key_page_size < 16 || key_page_size > 4096 ||
      (key_page_size & (key_page_size - 1)) != 0 ||
      value_blocks != key_blocks || value_page_size != key_page_size ||
      present_key_blocks != key_blocks || present_value_blocks != key_blocks ||
      present_key_page_size != key_page_size ||
      present_value_page_size != key_page_size || past_key == past_value ||
      past_key != present_key || past_value != present_value ||
      rotary_length <= 0 || rotary_length > INT_MAX ||
      sin_length != rotary_length || heads <= 0 || heads > 65535 ||
      kv_heads <= 0 || kv_heads > heads || heads + kv_heads > 65535 ||
      heads % kv_heads != 0 || local_window_size <= 0 ||
      local_window_size > 4096 || !std::isfinite(scale) || scale < 0 ||
      !std::isfinite(qk_norm_epsilon) || qk_norm_epsilon <= 0 ||
      key_blocks > INT64_MAX / (key_page_size * kv_heads * 128 * 2) ||
      static_cast<uint64_t>(tokens) >
          std::numeric_limits<size_t>::max() / sizeof(uint16_t) / heads / 128)
    return fail("invalid geometry, metadata extents or caller-bound aliases");
  if (!disjointCaches(past_key, past_value,
                      cacheBytes(sizeof(uint16_t),
                                 {key_blocks, key_page_size, kv_heads, 128})))
    return fail("invalid or overlapping key/value cache ranges");
  auto *query_scratch = hipdnn_ep_state_reserve_paged_attention_scratch(
      state, static_cast<size_t>(tokens) * heads * 128 * sizeof(uint16_t));
  if (!query_scratch)
    return fail("cannot reserve packed BF16 query workspace");
  const auto *packed = static_cast<const uint16_t *>(query);
  const int query_stride =
      static_cast<int>(separate ? heads : heads + 2 * kv_heads) * 128;
  const int kv_stride =
      separate ? static_cast<int>(kv_heads) * 128 : query_stride;
  const auto status = hip_paged_attention_bf16_strided(
      stream, query, separate ? key : packed + heads * 128,
      separate ? value : packed + (heads + kv_heads) * 128, past_key,
      past_value, static_cast<const int32_t *>(cumulative),
      static_cast<const int32_t *>(past_lengths),
      static_cast<const int32_t *>(table), cos_cache, sin_cache, q_norm_weight,
      k_norm_weight, query_scratch, output, static_cast<int>(tokens),
      static_cast<int>(batch), static_cast<int>(table_columns),
      static_cast<int>(key_blocks), static_cast<int>(key_page_size),
      static_cast<int>(heads), static_cast<int>(kv_heads), query_stride,
      kv_stride, static_cast<int>(rotary_length),
      static_cast<int>(local_window_size), scale, qk_norm_epsilon, error);
  hipdnn_ep_state_record_execution_status(state, status);
  if (status != 0)
    return fail("metadata validation, QK normalization/RoPE or attention "
                "launch failed");
  return 0;
}

int wrap_paged_attention_bf16(
    RuntimeState *state, void *query, void *past_key, void *past_value,
    void *cumulative, void *past_lengths, void *table, void *cos_cache,
    void *sin_cache, void *q_norm_weight, void *k_norm_weight, void *output,
    void *present_key, void *present_value, int64_t tokens,
    int64_t output_tokens, int64_t batch, int64_t cumulative_count,
    int64_t table_rows, int64_t table_columns, int64_t key_blocks,
    int64_t key_page_size, int64_t value_blocks, int64_t value_page_size,
    int64_t present_key_blocks, int64_t present_key_page_size,
    int64_t present_value_blocks, int64_t present_value_page_size,
    int64_t rotary_length, int64_t sin_length, int64_t heads, int64_t kv_heads,
    int64_t local_window_size, float scale, float qk_norm_epsilon) {
  return RunPagedAttentionBf16(
      state, query, nullptr, nullptr, past_key, past_value, cumulative,
      past_lengths, table, cos_cache, sin_cache, q_norm_weight, k_norm_weight,
      output, present_key, present_value, tokens, tokens, tokens, output_tokens,
      batch, cumulative_count, table_rows, table_columns, key_blocks,
      key_page_size, value_blocks, value_page_size, present_key_blocks,
      present_key_page_size, present_value_blocks, present_value_page_size,
      rotary_length, sin_length, heads, kv_heads, local_window_size, scale,
      qk_norm_epsilon, false);
}

int wrap_paged_attention_bf16_separate(
    RuntimeState *state, void *query, void *key, void *value, void *past_key,
    void *past_value, void *cumulative, void *past_lengths, void *table,
    void *cos_cache, void *sin_cache, void *q_norm_weight, void *k_norm_weight,
    void *output, void *present_key, void *present_value, int64_t tokens,
    int64_t key_tokens, int64_t value_tokens, int64_t output_tokens,
    int64_t batch, int64_t cumulative_count, int64_t table_rows,
    int64_t table_columns, int64_t key_blocks, int64_t key_page_size,
    int64_t value_blocks, int64_t value_page_size, int64_t present_key_blocks,
    int64_t present_key_page_size, int64_t present_value_blocks,
    int64_t present_value_page_size, int64_t rotary_length, int64_t sin_length,
    int64_t heads, int64_t kv_heads, int64_t local_window_size, float scale,
    float qk_norm_epsilon) {
  return RunPagedAttentionBf16(
      state, query, key, value, past_key, past_value, cumulative, past_lengths,
      table, cos_cache, sin_cache, q_norm_weight, k_norm_weight, output,
      present_key, present_value, tokens, key_tokens, value_tokens,
      output_tokens, batch, cumulative_count, table_rows, table_columns,
      key_blocks, key_page_size, value_blocks, value_page_size,
      present_key_blocks, present_key_page_size, present_value_blocks,
      present_value_page_size, rotary_length, sin_length, heads, kv_heads,
      local_window_size, scale, qk_norm_epsilon, true);
}

int wrap_paged_attention_separate(
    RuntimeState *state, void *query, void *key, void *value, void *past_key,
    void *past_value, void *cumulative, void *past_lengths, void *table,
    void *output, void *present_key, void *present_value, int64_t tokens,
    int64_t key_tokens, int64_t value_tokens, int64_t output_tokens,
    int64_t batch, int64_t cumulative_count, int64_t table_rows,
    int64_t table_columns, int64_t key_blocks, int64_t key_page_size,
    int64_t value_blocks, int64_t value_page_size, int64_t present_key_blocks,
    int64_t present_key_page_size, int64_t present_value_blocks,
    int64_t present_value_page_size, int64_t heads, int64_t kv_heads,
    float scale, int64_t input_dtype) {
  if (!state)
    return -1;
  auto stream = hipdnn_ep_state_get_stream(state);
  auto error = hipdnn_ep_state_get_error_flag_device_ptr(state);
  if (!stream || !error)
    return -1;
  OP_PROFILE(
      "paged_attention",
      [&] {
        char b[96];
        snprintf(b, sizeof(b), "t=%lld,b=%lld,h=%lld,kvh=%lld",
                 (long long)tokens, (long long)batch, (long long)heads,
                 (long long)kv_heads);
        return std::string(b);
      },
      state);
  if (batch <= 0 || batch >= INT64_MAX || cumulative_count != batch + 1 ||
      table_rows != batch || key_tokens != tokens || value_tokens != tokens ||
      output_tokens != tokens || value_blocks != key_blocks ||
      value_page_size != key_page_size || present_key_blocks != key_blocks ||
      present_value_blocks != key_blocks ||
      present_key_page_size != key_page_size ||
      present_value_page_size != key_page_size ||
      !validCacheBindings(
          past_key, past_value, present_key, present_value,
          cacheBytes(sizeof(uint16_t),
                     {key_blocks, key_page_size, kv_heads, 256}))) {
    std::fprintf(stderr,
                 "HIP separate PagedAttention requires matching metadata, "
                 "Q/K/V and separate key/value caches\n");
    return RecordFailure(stream, error);
  }
  if (past_key != present_key || past_value != present_value) {
    if (input_dtype != HIP_DTYPE_FLOAT16) {
      std::fprintf(stderr,
                   "HIP FP32 separate PagedAttention requires caller-bound "
                   "cache aliases\n");
      return RecordFailure(stream, error);
    }
    return wrap_paged_attention_generic(
        state, query, key, value, past_key, past_value, cumulative,
        past_lengths, table, nullptr, nullptr, output, present_key,
        present_value, heads, kv_heads, 0, 0, -1, scale, tokens, heads * 256,
        sizeof(uint16_t), batch, key_blocks, key_page_size, 256, table_columns);
  }
  void *decode_scratch = nullptr;
  const char *decode_wmma =
      std::getenv("HIPDNN_EP_EXPERIMENTAL_PAGED_DECODE_WMMA");
  if (decode_wmma && std::string(decode_wmma) == "1" &&
      input_dtype == HIP_DTYPE_FLOAT16 && batch == 1 && tokens > 0 &&
      tokens <= 8 && heads > 0 && heads <= 65535) {
    const size_t bytes = static_cast<size_t>(tokens) * heads *
                         HIP_PAGED_DECODE_SPLITS *
                         HIP_PAGED_DECODE_PARTIAL_WIDTH * sizeof(float);
    decode_scratch =
        hipdnn_ep_state_reserve_paged_attention_scratch(state, bytes);
    if (!decode_scratch) {
      std::fprintf(stderr, "HIP paged decode WMMA scratch allocation failed\n");
      return RecordFailure(stream, error);
    }
  }
  int status = hip_paged_attention_separate(
      stream, query, key, value, past_key, past_value,
      static_cast<const int32_t *>(cumulative),
      static_cast<const int32_t *>(past_lengths),
      static_cast<const int32_t *>(table), output, tokens, batch, table_columns,
      key_blocks, key_page_size, heads, kv_heads, scale, error, input_dtype,
      decode_scratch);
  hipdnn_ep_state_record_execution_status(state, status);
  if (status != 0) {
    std::fprintf(stderr, "HIP separate PagedAttention failed: %d\n", status);
    return RecordFailure(stream, error);
  }
  return 0;
}

int wrap_paged_attention(RuntimeState *state, void *query, void *past_key,
                         void *past_value, void *cumulative_lengths,
                         void *past_lengths, void *block_table, void *cos_cache,
                         void *sin_cache, void *output, void *present_key,
                         void *present_value, int64_t tokens, int64_t batch,
                         int64_t table_columns, int64_t num_blocks,
                         int64_t block_size, int64_t num_heads,
                         int64_t kv_num_heads, int64_t rotary_length,
                         int64_t cumulative_count, int64_t table_rows,
                         int64_t value_blocks, int64_t value_block_size,
                         int64_t sin_length, float scale) {
  if (!state)
    return -1;
  auto stream = hipdnn_ep_state_get_stream(state);
  auto error_flag = hipdnn_ep_state_get_error_flag_device_ptr(state);
  if (!stream || !error_flag)
    return -1;
  OP_PROFILE(
      "paged_attention_fused",
      [&] {
        char b[96];
        snprintf(b, sizeof(b), "t=%lld,b=%lld,h=%lld,kvh=%lld",
                 (long long)tokens, (long long)batch, (long long)num_heads,
                 (long long)kv_num_heads);
        return std::string(b);
      },
      state);
  if (batch <= 0 || batch >= INT64_MAX || cumulative_count != batch + 1 ||
      table_rows != batch || value_blocks != num_blocks ||
      value_block_size != block_size || sin_length != rotary_length ||
      !validCacheBindings(past_key, past_value, present_key, present_value,
                          cacheBytes(sizeof(uint16_t), {num_blocks, block_size,
                                                        kv_num_heads, 64}))) {
    std::fprintf(stderr,
                 "HIP PagedAttention requires matching metadata/cache extents, "
                 "and non-overlapping key/value cache bindings\n");
    return RecordFailure(stream, error_flag);
  }
  const int status = hip_paged_attention_fp16(
      stream, query, present_key, present_value,
      static_cast<const int32_t *>(cumulative_lengths),
      static_cast<const int32_t *>(past_lengths),
      static_cast<const int32_t *>(block_table), cos_cache, sin_cache, output,
      tokens, batch, table_columns, num_blocks, block_size, num_heads,
      kv_num_heads, rotary_length, scale, error_flag, past_key, past_value);
  hipdnn_ep_state_record_execution_status(state, status);
  if (status != 0) {
    std::fprintf(stderr, "HIP FP16 PagedAttention failed: %d\n", status);
    return RecordFailure(stream, error_flag);
  }
  return status;
}

int wrap_paged_attention_generic(
    RuntimeState *state, void *query, void *key, void *value, void *key_cache,
    void *value_cache, void *cumulative_sequence_length, void *past_seqlens,
    void *block_table, void *cos_cache, void *sin_cache, void *output,
    void *key_cache_out, void *value_cache_out, int64_t num_heads,
    int64_t kv_num_heads, int64_t do_rotary, int64_t rotary_interleaved,
    int64_t local_window_size, float scale, int64_t num_tokens,
    int64_t query_dim1, int64_t element_size_bytes, int64_t batch,
    int64_t num_blocks, int64_t block_size, int64_t head_size,
    int64_t max_blocks) {
  (void)cos_cache;
  (void)sin_cache;
  const auto stream =
      state ? static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state))
            : nullptr;
  auto *status = state ? static_cast<int32_t *>(
                             hipdnn_ep_state_get_error_flag_device_ptr(state))
                       : nullptr;
  auto fail = [&](int code) {
    fprintf(stderr, "error: [REAL] wrap_paged_attention: status=%d\n", code);
    if (stream && status &&
        hip_paged_attention_latch_status(stream, status, code) != 0)
      code = HIPDNN_EP_ERR_DEVICE_EXECUTION_FAILED;
    if (state)
      hipdnn_ep_state_record_execution_status(state, code);
    return code;
  };
  if (!state || !stream || !status || batch < 1 || batch > INT32_MAX ||
      num_tokens < 0 || num_tokens > INT32_MAX || num_heads < 1 ||
      num_heads > INT32_MAX || kv_num_heads < 1 || kv_num_heads > INT32_MAX ||
      num_heads % kv_num_heads || num_blocks < 1 || num_blocks > INT32_MAX ||
      block_size < 1 || block_size > INT32_MAX || max_blocks < 1 ||
      max_blocks > INT32_MAX || head_size < 1 || head_size > INT32_MAX ||
      query_dim1 != num_heads * head_size || local_window_size < -1 ||
      local_window_size > INT32_MAX || !std::isfinite(scale))
    return fail(HIP_PAGED_ATTENTION_INVALID_ARGUMENT);
  // As in main, interleaving is irrelevant when embedded rotary is disabled.
  (void)rotary_interleaved;
  if (scale < 0 || element_size_bytes != 2 || do_rotary != 0)
    return fail(HIP_PAGED_ATTENTION_UNSUPPORTED);
  if (num_tokens &&
      (!query || !key || !value || !key_cache || !value_cache ||
       !cumulative_sequence_length || !past_seqlens || !block_table || !output))
    return fail(HIP_PAGED_ATTENTION_INVALID_ARGUMENT);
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
  const size_t cache_bytes = cacheBytes(
      sizeof(uint16_t), {num_blocks, block_size, kv_num_heads, head_size});
  if (!validCacheBindings(key_cache, value_cache, key_cache_out,
                          value_cache_out, cache_bytes))
    return fail(HIP_PAGED_ATTENTION_INVALID_ARGUMENT);
  void *key_target = nullptr;
  void *value_target = nullptr;
  if (resolve_cache_target(stream, key_cache, key_cache_out, cache_bytes, "key",
                           &key_target) ||
      resolve_cache_target(stream, value_cache, value_cache_out, cache_bytes,
                           "value", &value_target))
    return fail(HIP_PAGED_ATTENTION_INVALID_ARGUMENT);
  if (!num_tokens) {
    const int rc = hip_paged_attention_copy_cache_checked(
        stream, key_cache, value_cache, key_target, value_target, cache_bytes,
        status);
    return rc ? fail(rc) : 0;
  }
  const size_t bytes = hip_paged_attention_scratch_bytes(
      num_heads, kv_num_heads, num_tokens, head_size, batch, block_size,
      max_blocks);
  if (!bytes || hipdnn_ep_state_ensure_paged_attention_scratch(state, bytes))
    return fail(HIP_PAGED_ATTENTION_HIP_ERROR);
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
  return rc ? fail(rc) : 0;
}
