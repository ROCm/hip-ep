/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "hip/prefill_workspace_abi.h"
#include "hip_custom_kernels.h"
#include "qmoe_expert_cache.h"
#include "runtime_state_internal.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
constexpr size_t kMiB = 1u << 20;
size_t workspace_requests = 0;
size_t cache_allocations = 0;
const char *gpu_budget_mib = "4";

void require(bool condition, const char *message) {
  if (!condition) {
    std::fprintf(stderr, "%s\n", message);
    std::abort();
  }
}
} // namespace

// Link the real cache admission code against deterministic host allocators.
extern "C" hipError_t hipMalloc(void **ptr, size_t size) {
  ++cache_allocations;
  *ptr = std::malloc(size);
  return *ptr ? hipSuccess : 1;
}
extern "C" hipError_t hipFree(void *ptr) {
  std::free(ptr);
  return hipSuccess;
}
extern "C" hipError_t hipHostMalloc(void **ptr, size_t size, unsigned) {
  return hipMalloc(ptr, size);
}
extern "C" hipError_t hipHostFree(void *ptr) { return hipFree(ptr); }
extern "C" hipError_t hipMemGetInfo(size_t *free, size_t *total) {
  *free = *total = 4 * kMiB;
  return hipSuccess;
}
extern "C" hipError_t hipGetLastError() { return hipSuccess; }
extern "C" hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
extern "C" hipError_t hipMemcpy(void *dst, const void *src, size_t size, int) {
  std::memcpy(dst, src, size);
  return hipSuccess;
}
extern "C" hipError_t hipMemcpyAsync(void *dst, const void *src, size_t size,
                                     int kind, hipStream_t) {
  return hipMemcpy(dst, src, size, kind);
}

extern "C" const char *hipdnn_ep_runtime_get_provider_option(RuntimeState *,
                                                             const char *key) {
  return std::strcmp(key, "qmoe_expert_gpu_budget_mb") == 0 ? gpu_budget_mib
                                                            : nullptr;
}
extern "C" int hipdnn_ep_state_ensure_workspace(RuntimeState *state,
                                                size_t requested) {
  ++workspace_requests;
  if (requested > kMiB)
    return HIPDNN_EP_ERR_GPU_ALLOC_FAILED;
  state->workspace_size = requested;
  return 0;
}
extern "C" int hipdnn_ep_state_reserve_qmoe_scratch(RuntimeState *state,
                                                    size_t requested,
                                                    size_t target) {
  require(target >= requested, "scratch target is below the required size");
  state->qmoe_scratch_size = target;
  return 0;
}
size_t hipdnn_ep_direct_device_bytes(RuntimeState *, void *, size_t) {
  return 0;
}
size_t hipdnn_ep_direct_pool_bytes(RuntimeState *, int) { return 0; }
size_t hipdnn_ep_pending_pool_bytes(RuntimeState *, size_t, size_t bytes) {
  return bytes;
}
size_t QMoEScratchShape::bytes(int64_t, bool) const {
  return static_cast<size_t>(tokens) * 16;
}
extern "C" size_t hip_dynamic_sparse_attention_workspace_size(int64_t, int64_t,
                                                              int64_t, int64_t,
                                                              int64_t, int64_t,
                                                              int) {
  return 0;
}
extern "C" size_t hip_sparse_attention_indexer_workspace_size(int64_t, int64_t,
                                                              int64_t, int64_t,
                                                              int64_t,
                                                              int64_t) {
  return 0;
}
extern "C" size_t
hip_packed_sparse_attention_indexer_workspace_size(int64_t tokens, int64_t,
                                                   int64_t, int64_t) {
  return static_cast<size_t>(tokens) * 1024;
}

int main() {
  const uint8_t sentinel = 0;
  DiskConstant disk{};
  disk.data = &sentinel;
  disk.size = 2 * kMiB;
  RuntimeState state{};
  state.disk_constants = &disk;
  state.num_constants = 1;
  hipdnn_qmoe_offload_t offload{{0, -1, -1, -1, -1, -1}, 0, 2};
  QMoEScratchShape shape{2048, 128, 128,  2,     4,    32,
                         2,    2,   true, false, true, false};
  const void *tables[6]{};
  const QMoEExpertHook *hook = nullptr;

  state.reset_prefill_forecast();
  hipdnn_ep_plan_packed_indexer_workspace(&state, shape.tokens, 1, 4, 8192);
  hipdnn_ep_plan_graph_pool(&state, 1, 2 * kMiB);
  require(qmoe_expert_cache_bind(&state, &offload, 2, shape, tables, &hook) ==
              HIPDNN_EP_ERR_GPU_ALLOC_FAILED,
          "forecast OOM must return the GPU allocation error");
  require(!state.qmoe_expert_cache && !state.qmoe_expert_cache_failed &&
              cache_allocations == 0,
          "forecast OOM must leave placement retryable and uncommitted");

  state.reset_prefill_forecast();
  shape.tokens = 32;
  hipdnn_ep_plan_packed_indexer_workspace(&state, shape.tokens, 1, 4, 8192);
  require(state.prefill_workspace_bytes == 32 * 1024 &&
              state.pending_prefill_pool_bytes == 0 &&
              state.prefill_pool_domain == -1,
          "smaller invocation retained a stale forecast");
  gpu_budget_mib = "1";
  require(qmoe_expert_cache_bind(&state, &offload, 2, shape, tables, &hook) ==
                  HIPDNN_EP_ERR_GPU_ALLOC_FAILED &&
              !state.qmoe_expert_cache_failed && cache_allocations == 0,
          "no-fit placement must leave the cache retryable");
  gpu_budget_mib = "4";
  require(qmoe_expert_cache_bind(&state, &offload, 2, shape, tables, &hook) ==
                  0 &&
              state.qmoe_expert_cache && hook && workspace_requests == 3,
          "smaller invocation must successfully place a slot cache");
  state.qmoe_expert_cache_destroy(&state);

  offload.constants[0] = 1;
  require(qmoe_expert_cache_bind(&state, &offload, 2, shape, tables, &hook) !=
                  0 &&
              state.qmoe_expert_cache_failed,
          "invalid disk constants must latch a permanent failure");
  offload.constants[0] = 0;
  require(qmoe_expert_cache_bind(&state, &offload, 2, shape, tables, &hook) !=
                  0 &&
              !state.qmoe_expert_cache,
          "latched metadata errors must bypass subsequent placement");
}
