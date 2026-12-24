/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "cache_utils.h"
#include "hip/device_memory_budget.h"
#include "hip/prefill_workspace_abi.h"
#include "hip_custom_kernels.h"
#include "qmoe_expert_cache.h"
#include "runtime_state_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
constexpr size_t kMiB = 1u << 20;
size_t workspace_requests = 0;
size_t cache_allocations = 0;
size_t host_allocations = 0;
size_t device_queries = 0;
int test_device = 0;
const char *ddr_budget_mib = "0";
const char *gpu_budget_mib = "3";
bool fail_next_cache_allocation = false;
bool fail_free = false;
bool fail_sync = false;
bool fail_copy_sync = false;
int copy_stream_token = 0;
hipdnn_ep::device_budget::Charge workspace_charge{};
size_t largest_query = 0;

void require(bool condition, const char *message) {
  if (!condition) {
    std::fprintf(stderr, "%s\n", message);
    std::abort();
  }
}
} // namespace

// Link the real cache admission code against deterministic host allocators.
extern "C" hipError_t hipMalloc(void **ptr, size_t size) {
  using namespace hipdnn_ep::device_budget;
  ++cache_allocations;
  Charge pending;
  if (!charge(size, pending) || fail_next_cache_allocation) {
    fail_next_cache_allocation = false;
    release(pending);
    *ptr = nullptr;
    return 1;
  }
  *ptr = std::malloc(size);
  if (*ptr && remember(*ptr, pending))
    return hipSuccess;
  std::free(*ptr);
  *ptr = nullptr;
  release(pending);
  return 1;
}
extern "C" hipError_t hipFree(void *ptr) {
  using namespace hipdnn_ep::device_budget;
  if (fail_free)
    return 1;
  release(take(ptr));
  std::free(ptr);
  return hipSuccess;
}
extern "C" hipError_t hipHostMalloc(void **ptr, size_t size, unsigned) {
  ++host_allocations;
  *ptr = std::malloc(size);
  return *ptr ? hipSuccess : 1;
}
extern "C" hipError_t hipHostFree(void *ptr) {
  std::free(ptr);
  return hipSuccess;
}
extern "C" hipError_t hipHostRegister(void *, size_t, unsigned) {
  return hipSuccess;
}
extern "C" hipError_t hipHostUnregister(void *) { return hipSuccess; }
extern "C" hipError_t hipMemGetInfo(size_t *free, size_t *total) {
  *free = *total = 2048 * kMiB;
  return hipSuccess;
}
extern "C" hipError_t hipGetDeviceProperties(hipDeviceProp_t *props, int) {
  ++device_queries;
  props->integrated = 1;
  return hipSuccess;
}
extern "C" hipError_t hipGetDevice(int *device) {
  *device = test_device;
  return hipSuccess;
}
extern "C" hipError_t hipSetDevice(int) { return hipSuccess; }
extern "C" hipError_t hipGetLastError() { return hipSuccess; }
extern "C" hipError_t hipStreamCreateWithFlags(hipStream_t *stream, unsigned) {
  *stream = &copy_stream_token;
  return hipSuccess;
}
extern "C" hipError_t hipStreamDestroy(hipStream_t) { return hipSuccess; }
extern "C" hipError_t hipStreamSynchronize(hipStream_t stream) {
  return fail_sync || (stream == &copy_stream_token && fail_copy_sync)
             ? 1
             : hipSuccess;
}
extern "C" hipError_t hipDeviceSynchronize() {
  return fail_sync || fail_copy_sync ? 1 : hipSuccess;
}
extern "C" hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned) {
  return hipSuccess;
}
extern "C" hipError_t hipEventCreateWithFlags(hipEvent_t *event, unsigned) {
  *event = &copy_stream_token;
  return hipSuccess;
}
extern "C" hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
extern "C" hipError_t hipEventRecord(hipEvent_t, hipStream_t) {
  return hipSuccess;
}
extern "C" hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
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
  if (std::strcmp(key, "qmoe_expert_ddr_budget_mb") == 0)
    return ddr_budget_mib;
  return std::strcmp(key, "qmoe_expert_gpu_budget_mb") == 0 ? gpu_budget_mib
                                                            : nullptr;
}
extern "C" int hipdnn_ep_state_ensure_workspace(RuntimeState *state,
                                                size_t requested) {
  ++workspace_requests;
  using namespace hipdnn_ep::device_budget;
  if (current().account) {
    ScopedAccount shared(current().account, HIP_BUDGET_SHARED_SCRATCH);
    if (requested > state->workspace_size) {
      release(workspace_charge);
      state->workspace_size = 0;
      if (!charge(requested, workspace_charge))
        return HIPDNN_EP_ERR_GPU_ALLOC_FAILED;
    }
  } else if (requested > kMiB) {
    return HIPDNN_EP_ERR_GPU_ALLOC_FAILED;
  }
  if (requested > state->workspace_size)
    state->workspace_size = requested;
  return 0;
}
extern "C" int hipdnn_ep_state_reserve_workspace(RuntimeState *state,
                                                 size_t requested,
                                                 size_t target) {
  require(target >= requested, "scratch target is below the required size");
  if (target > state->workspace_size &&
      hipdnn_ep::device_budget::current().account)
    return hipdnn_ep_state_ensure_workspace(state, target);
  if (target > state->workspace_size)
    state->workspace_size = target;
  return 0;
}
size_t hipdnn_ep_direct_device_bytes(RuntimeState *, void *, size_t) {
  return 0;
}
size_t hipdnn_ep_direct_pool_bytes(RuntimeState *, int) { return 0; }
size_t hipdnn_ep_pending_pool_bytes(RuntimeState *, size_t, size_t bytes) {
  return bytes;
}
size_t QMoEScratchShape::peakBytes(int64_t experts, bool offload) const {
  return bytes(experts, offload);
}
size_t QMoEScratchShape::bytes(int64_t, bool) const {
  largest_query = std::max(largest_query, static_cast<size_t>(tokens));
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
  DiskConstant disk{};
  char path[] = __FILE__;
  disk.path = path;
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
  // With shared scratch, all four MiB now fit exactly at a four MiB
  // limit. Keep this fixture on the slot path without reading a real table.
  gpu_budget_mib = "3";
  require(qmoe_expert_cache_bind(&state, &offload, 2, shape, tables, &hook) ==
                  0 &&
              state.qmoe_expert_cache && hook && workspace_requests == 3,
          "smaller invocation must successfully place a slot cache");
  require(state.workspace_size == state.prefill_workspace_bytes,
          "QMoE scratch must reuse the larger attention workspace");
  require(state.reclaim_idle_experts && hook->num_slots == 3 &&
              !state.reclaim_idle_experts(&state, 0),
          "an unbudgeted session can recover only from idle local pools");
  qmoe_expert_cache_release(&state);
  require(state.reclaim_idle_experts(&state, 0) == kMiB &&
              hipdnn_ep_qmoe_cache_release_one(0, nullptr, kMiB) == kMiB &&
              hook->num_slots == 2,
          "same-device reclaim must retain an unbudgeted cache's minimum pool");
  state.qmoe_expert_cache_destroy(&state);
  require(!state.reclaim_idle_experts &&
              !hipdnn_ep_qmoe_cache_release_one(0, nullptr, kMiB),
          "drop both reclaim callbacks at teardown");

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

  ddr_budget_mib = "4";
  RuntimeState managed{};
  managed.disk_constants = &disk;
  managed.num_constants = 1;
  using namespace hipdnn_ep::device_budget;
  const auto id = create(6 * kMiB + 8192 * 16);
  require(setShape(id, 33024, 8192, 1), "configure model limits");
  require(addWorkspace(id, 3 * kMiB), "aggregate managed graph pools");
  {
    ScopedAccount account(id, HIP_BUDGET_WORKSPACE);
    managed.prefill_workspace_bytes = 7 * kMiB;
    require(qmoe_expert_cache_bind(&managed, &offload, 2, shape, tables,
                                   &hook) == HIPDNN_EP_ERR_GPU_ALLOC_FAILED &&
                !managed.qmoe_expert_cache_failed && !managed.qmoe_expert_cache,
            "a managed forecast failure must be retryable");
    managed.reset_prefill_forecast();
    largest_query = 0;
    fail_next_cache_allocation = true;
    require(qmoe_expert_cache_bind(&managed, &offload, 2, shape, tables,
                                   &hook) == HIPDNN_EP_ERR_GPU_ALLOC_FAILED,
            "managed expert allocation failure must retain the retryable code");
    HipBudgetSnapshot stats{};
    require(!managed.qmoe_expert_cache && !managed.qmoe_expert_cache_failed &&
                snapshot(id, &stats) && !stats.used[HIP_BUDGET_EXPERTS],
            "a failed managed placement must leave no committed experts");
    require(qmoe_expert_cache_bind(&managed, &offload, 2, shape, tables,
                                   &hook) == 0 &&
                hook && snapshot(id, &stats) && stats.used[HIP_BUDGET_EXPERTS],
            "retry must place and charge expert backing on the same account");
    require(stats.used[HIP_BUDGET_SHARED_SCRATCH] == 8192 * 16 &&
                largest_query == 8192 && shape.tokens == 32,
            "admit workspace and expert scratch for the configured chunk");
    require(hook->num_slots == 3 && !reclaim(kMiB, true, 0),
            "cannot reclaim the currently bound pool");
    qmoe_expert_cache_release(&managed);
    managed.stream = reinterpret_cast<hipStream_t>(&managed);
    test_device = 1;
    require(!reclaim(kMiB, true, 0),
            "callback cannot release another GPU's cache");
    test_device = 0;
    fail_sync = true;
    require(!reclaim(kMiB, true, 0), "failed synchronization blocks release");
    fail_sync = false;
    fail_free = true;
    require(!reclaim(kMiB, true, 0) && snapshot(id, &stats) &&
                stats.used[HIP_BUDGET_EXPERTS] == 3 * kMiB &&
                hook->num_slots == 3,
            "failed free preserves backing, mappings and charge");
    fail_free = false;
    require(!reclaim(kMiB + 1, false, 0), "protect minimum viable pool");
    require(reclaim(kMiB, true, 0) == kMiB && snapshot(id, &stats) &&
                stats.used[HIP_BUDGET_EXPERTS] == 2 * kMiB,
            "shrink the last pool by one slot");
    require(qmoe_expert_cache_bind(&managed, &offload, 2, shape, tables,
                                   &hook) == 0 &&
                hook->num_slots == 2,
            "rebind smaller pool");
    qmoe_expert_cache_release(&managed);
    require(!reclaim(1, true, 0), "keep last two slots");
    managed.qmoe_expert_cache_destroy(&managed);
    release(workspace_charge);
    require(device_queries == 1 && host_allocations == 0,
            "budgeted integrated GPU must skip pinned expert mirrors");
    require(snapshot(id, &stats) && !stats.used[HIP_BUDGET_EXPERTS],
            "cache teardown must release expert backing");
  }
  close(id);

  // The first 512 bytes of this source file are two deterministic expert rows.
  // Preload a row, drop its pool and check the bytes after rebuilding or
  // merging.
  disk.size = 512;
  offload.num_nodes = 1024;
  unsigned char expected[512];
  auto *file = std::fopen(path, "rb");
  require(file && std::fread(expected, 1, 512, file) == 512, "read fixture");
  std::fclose(file);
  for (const auto held : {256, 768}) {
    RuntimeState multi{};
    multi.disk_constants = &disk;
    multi.num_constants = 1;
    const auto model = create(1536 * 256 + 8192 * 16);
    require(setShape(model, 33024, 8192, 1), "configure multi-pool model");
    ScopedAccount use(model, HIP_BUDGET_STATE);
    const auto check = [&](int slots) {
      require(
          !qmoe_expert_cache_bind(&multi, &offload, 2, shape, tables, &hook) &&
              hook && hook->num_slots == slots,
          "bind current pool layout");
      int32_t ids[2] = {1, 0};
      require(!hook->prepare(hook->ctx, ids, nullptr, 1, 2, tables),
              "load experts into rebound pool");
      for (int i = 0; i < 2; ++i)
        require(ids[i] >= 0 && ids[i] < slots &&
                    !std::memcmp(static_cast<const char *>(tables[0]) +
                                     ids[i] * 256,
                                 expected + (1 - i) * 256, 256),
                "expert row mismatch after pool replacement");
      qmoe_expert_cache_release(&multi);
    };
    check(768);
    fail_copy_sync = true;
    require(!reclaim(held * 256, false, 0) && hook->num_slots == 768,
            "failed copy stream synchronization must keep expert backing");
    fail_copy_sync = false;
    require(reclaim(held * 256, false, 0) == 768 * 256 && !hook->num_slots,
            "return the entire idle pool and invalidate old hooks");
    Charge output;
    require(charge(held * 256, output), "retry original allocation");
    check(held == 768 ? 768 : 512);
    release(output);
    multi.qmoe_expert_cache_destroy(&multi);
    release(workspace_charge);
    close(model);
  }

  for (int delta : {-1, 0, 255, 256}) {
    RuntimeState single{};
    single.disk_constants = &disk;
    single.num_constants = 1;
    offload.num_nodes = 2;
    const auto model = create(512 + delta + 8192 * 16);
    require(setShape(model, 33024, 8192, 1), "configure minimum capacity");
    ScopedAccount use(model, HIP_BUDGET_STATE);
    const auto status =
        qmoe_expert_cache_bind(&single, &offload, 2, shape, tables, &hook);
    if (delta < 0) {
      require(status == HIPDNN_EP_ERR_GPU_ALLOC_FAILED &&
                  !single.qmoe_expert_cache && !single.qmoe_expert_cache_failed,
              "one byte below minimum");
    } else {
      require(!status && hook && hook->num_slots == 2 + delta / 256,
              "admit exactly the aligned slots that fit");
      qmoe_expert_cache_release(&single);
      single.qmoe_expert_cache_destroy(&single);
    }
    release(workspace_charge);
    HipBudgetSnapshot empty{};
    require(snapshot(model, &empty) && !empty.used[HIP_BUDGET_EXPERTS] &&
                !empty.used[HIP_BUDGET_SHARED_SCRATCH],
            "balanced teardown");
    close(model);
  }
}
