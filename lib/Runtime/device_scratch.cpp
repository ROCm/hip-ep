/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "debug_log.h"
#include "hipdnn_ep_runtime.h"
#include "runtime_state_internal.h"
#include "transient_arena.h"

#if defined(HIPDNN_EP_REAL_RUNTIME)
#include "hip_custom_kernels.h"
#endif

#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

int grow_device_buffer(RuntimeState *state, hipStream_t stream, void *&buffer,
                       size_t &capacity, size_t bytes, const char *name) {
  if (capacity >= bytes)
    return 0;

  if (buffer) {
    if (stream) {
      const hipError_t status = hipStreamSynchronize(stream);
      if (status != hipSuccess) {
        fprintf(stderr, "%s: draining old buffer failed: %s\n", name,
                hipGetErrorString(status));
        return -1;
      }
    }
    const hipError_t status = hipdnn_ep_state_device_free(state, buffer);
    if (status != hipSuccess) {
      fprintf(stderr, "%s: freeing old buffer failed: %s\n", name,
              hipGetErrorString(status));
      return -1;
    }
    buffer = nullptr;
    capacity = 0;
  }

  void *allocation = nullptr;
  const hipError_t status =
      hipdnn_ep_state_device_alloc(state, &allocation, bytes);
  if (status != hipSuccess) {
    fprintf(stderr, "%s: hipMalloc(%zu) failed: %s\n", name, bytes,
            hipGetErrorString(status));
    return -1;
  }
  buffer = allocation;
  capacity = bytes;
  return 0;
}

} // namespace

void hipdnn_ep::TransientArena::track(const void *state, size_t bytes,
                                      bool in_arena) {
  live += bytes;
  live_hwm = std::max(live_hwm, live);
  constexpr double kMiB = 1024.0 * 1024.0;
  RUNTIME_DEBUG_LOG("[ARENA] alloc state=%p bytes=%zu %s arena_used_mb=%.1f "
                    "live_mb=%.1f hwm_mb=%.1f\n",
                    state, bytes, in_arena ? "arena" : "fallback",
                    blocks.used() / kMiB, live / kMiB, live_hwm / kMiB);
}

hipError_t hipdnn_ep_state_device_alloc(RuntimeState *state, void **ptr,
                                        size_t size) {
  auto *a =
      state ? static_cast<hipdnn_ep::TransientArena *>(state->transient_arena)
            : nullptr;
  if (!a)
    return hipMalloc(ptr, size);
  if (std::optional<size_t> offset = a->blocks.allocate(size)) {
    *ptr = a->base + *offset;
    a->track(state, a->blocks.blockBytes(*offset), true);
    return hipSuccess;
  }
  const hipError_t err = hipMalloc(ptr, size);
  if (err == hipSuccess) {
    a->direct_live[*ptr] = size;
    a->track(state, size, false);
  }
  return err;
}

hipError_t hipdnn_ep_state_device_free(RuntimeState *state, void *ptr) {
  if (!ptr)
    return hipSuccess;
  auto *a =
      state ? static_cast<hipdnn_ep::TransientArena *>(state->transient_arena)
            : nullptr;
  if (!a)
    return hipFree(ptr);
  char *p = static_cast<char *>(ptr);
  if (p < a->base || p >= a->base + a->blocks.size()) {
    const hipError_t err = hipFree(ptr);
    if (err != hipSuccess)
      return err;
    auto d = a->direct_live.find(ptr);
    if (d != a->direct_live.end()) {
      a->live -= d->second;
      a->direct_live.erase(d);
    }
    return hipSuccess;
  }
  // hipFree synchronizes the device; returning a block must too, or the next
  // allocation could hand the region to new work while kernels still use it.
  const hipError_t err = hipDeviceSynchronize();
  if (err != hipSuccess)
    return err;
  const size_t offset = static_cast<size_t>(p - a->base);
  a->live -= a->blocks.blockBytes(offset);
  if (!a->blocks.release(offset))
    fprintf(stderr, "[ARENA] free of %p: not a live arena block\n", ptr);
  return err;
}

void *hipdnn_ep_state_get_workspace(RuntimeState *state) {
  return state ? state->workspace : nullptr;
}

size_t hipdnn_ep_state_get_workspace_size(RuntimeState *state) {
  return state ? state->workspace_size : 0;
}

int hipdnn_ep_state_ensure_workspace(RuntimeState *state, size_t needed_size) {
  if (!state) {
    fprintf(stderr, "hipdnn_ep_state_ensure_workspace: null state\n");
    return -1;
  }
  if (state->workspace_size >= needed_size)
    return 0;

  // Preserve amortized growth for operators whose workspace increases per
  // token.
  size_t bytes = needed_size;
  const size_t increment = state->workspace_size / 2;
  if (state->workspace_size <= std::numeric_limits<size_t>::max() - increment) {
    const size_t grown = state->workspace_size + increment;
    if (grown > bytes)
      bytes = grown;
  }
  if (grow_device_buffer(state, state->stream, state->workspace,
                         state->workspace_size, bytes,
                         "hipdnn_ep_state_ensure_workspace") != 0) {
    state->host_error_flag = -1;
    return -1;
  }
  RUNTIME_DEBUG_LOG(
      "[workspace] Allocated shared workspace: %zu bytes (requested %zu)\n",
      bytes, needed_size);
  return 0;
}

#if defined(HIPDNN_EP_REAL_RUNTIME)
int hipdnn_ep_state_ensure_paged_attention_scratch(RuntimeState *state,
                                                   size_t bytes) {
  if (!state) {
    fprintf(stderr, "paged_attention scratch: null state\n");
    return -1;
  }
  if (!state->paged_attention_info_host) {
    void *host = nullptr;
    void *device = nullptr;
    if (hipHostMalloc(&host, 64, hipHostMallocMapped) != hipSuccess) {
      state->host_error_flag = -1;
      return -1;
    }
    if (hipHostGetDevicePointer(&device, host, 0) != hipSuccess) {
      (void)hipHostFree(host);
      state->host_error_flag = -1;
      return -1;
    }
    state->paged_attention_info_host = host;
    state->paged_attention_info_device = device;
  }
  if (grow_device_buffer(state, state->stream, state->paged_attention_scratch,
                         state->paged_attention_scratch_size, bytes,
                         "paged_attention scratch") != 0) {
    state->host_error_flag = -1;
    return -1;
  }
  return 0;
}

void *hipdnn_ep_state_reserve_paged_attention_scratch(RuntimeState *state,
                                                      size_t bytes) {
  if (!state || bytes == 0 || bytes > 256 * 1024 * 1024) {
    fprintf(stderr, "paged_attention: invalid or excessive scratch size\n");
    if (state)
      state->host_error_flag = -1;
    return nullptr;
  }
  if (hipdnn_ep_state_ensure_paged_attention_scratch(state, bytes) != 0)
    return nullptr;
  return state->paged_attention_scratch;
}

void *hipdnn_ep_state_ensure_matmul_nbits_scratch(RuntimeState *state,
                                                  void *stream, size_t bytes) {
  if (!state || !stream || bytes == 0) {
    fprintf(stderr, "matmul_nbits: invalid weight scratch arguments\n");
    if (state)
      state->host_error_flag = -1;
    return nullptr;
  }
  if (grow_device_buffer(state, static_cast<hipStream_t>(stream),
                         state->matmul_nbits_fp16_scratch,
                         state->matmul_nbits_fp16_scratch_size, bytes,
                         "matmul_nbits weight scratch") != 0) {
    state->host_error_flag = -1;
    return nullptr;
  }
  return state->matmul_nbits_fp16_scratch;
}

const void *hipdnn_ep_dequant_matmul_nbits_fp16(
    RuntimeState *state, void *stream, const void *weights, const void *scales,
    const void *zeros, int n, int k, int group_size) {
  if (!state || !stream || !weights || !scales || n <= 0 || k <= 0 ||
      group_size <= 0 ||
      static_cast<size_t>(n) > std::numeric_limits<size_t>::max() /
                                   sizeof(uint16_t) / static_cast<size_t>(k)) {
    fprintf(stderr, "matmul_nbits: invalid fp16 scratch arguments\n");
    if (state)
      state->host_error_flag = -1;
    return nullptr;
  }
  const size_t bytes =
      static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(uint16_t);
  const size_t previous_size = state->matmul_nbits_fp16_scratch_size;
  void *output =
      hipdnn_ep_state_ensure_matmul_nbits_scratch(state, stream, bytes);
  if (!output)
    return nullptr;
  if (previous_size < bytes)
    RUNTIME_DEBUG_LOG("[matmul_nbits] Allocated shared fp16 weight scratch: "
                      "%zu bytes\n",
                      bytes);

  (void)hipGetLastError();
  hip_matmul_nbits_dequant_b_fp16(stream, weights, scales, zeros, output, n, k,
                                  group_size);
  const hipError_t status = hipGetLastError();
  if (status != hipSuccess) {
    fprintf(stderr, "matmul_nbits: dequantizing fp16 scratch failed: %s\n",
            hipGetErrorString(status));
    hipdnn_ep_state_record_execution_status(
        state, HIPDNN_EP_ERR_DEVICE_EXECUTION_FAILED);
    state->host_error_flag = -1;
    return nullptr;
  }
  return output;
}
#endif
