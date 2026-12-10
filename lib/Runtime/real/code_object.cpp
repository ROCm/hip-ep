/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "code_object.h"

#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "runtime_types.h"

#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>

#include <hip/hip_runtime.h>

namespace {

// Loaded hipModule_t + resolved hipFunction_t for one embedded code object.
// Cached to avoid reloading the module on every inference.
struct LoadedKernel {
  hipModule_t module = nullptr;
  hipFunction_t func = nullptr;
};

std::mutex g_kernel_cache_mutex;
std::unordered_map<const void *, LoadedKernel> g_kernel_cache;

const LoadedKernel *getOrLoadKernel(const void *code_object,
                                    const char *func_name) {
  std::lock_guard<std::mutex> lock(g_kernel_cache_mutex);
  auto it = g_kernel_cache.find(code_object);
  if (it != g_kernel_cache.end())
    return &it->second;

  LoadedKernel loaded;
  hipError_t err = hipModuleLoadData(&loaded.module, code_object);
  if (err != hipSuccess) {
    fprintf(stderr, "launch_code_object: hipModuleLoadData failed: %s\n",
            hipGetErrorString(err));
    return nullptr;
  }
  err = hipModuleGetFunction(&loaded.func, loaded.module, func_name);
  if (err != hipSuccess) {
    fprintf(stderr,
            "launch_code_object: hipModuleGetFunction('%s') failed: %s\n",
            func_name, hipGetErrorString(err));
    (void)hipModuleUnload(loaded.module);
    return nullptr;
  }

  auto res = g_kernel_cache.emplace(code_object, loaded);
  return &res.first->second;
}

} // namespace

namespace hipdnn_ep_real {

int launch_code_object(RuntimeState *state, const void *code_object,
                       const char *func_name, int64_t block_size,
                       int64_t grid_size, void *kernargs,
                       size_t kernargs_size) {
  const LoadedKernel *kernel = getOrLoadKernel(code_object, func_name);
  if (!kernel)
    return -1;

  hipStream_t stream =
      static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));

  // The kernel reads its arguments from a single packed buffer; pass it via the
  // driver's "extra" config rather than the per-arg kernelParams array.
  void *config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, kernargs,
                    HIP_LAUNCH_PARAM_BUFFER_SIZE, &kernargs_size,
                    HIP_LAUNCH_PARAM_END};

  // Clear any stale last-error before launch so the post-launch check reflects
  // only this dispatch.
  (void)hipGetLastError();
  hipError_t err = hipModuleLaunchKernel(
      kernel->func, static_cast<unsigned>(grid_size), 1, 1,
      static_cast<unsigned>(block_size), 1, 1, /*sharedMemBytes=*/0, stream,
      /*kernelParams=*/nullptr, config);
  if (err != hipSuccess) {
    fprintf(stderr, "launch_code_object: hipModuleLaunchKernel failed: %s\n",
            hipGetErrorString(err));
    return -1;
  }
  hipError_t launchErr = hipGetLastError();
  if (launchErr != hipSuccess) {
    fprintf(stderr, "launch_code_object: kernel launch error: %s\n",
            hipGetErrorString(launchErr));
    return -1;
  }
  return 0;
}

} // namespace hipdnn_ep_real

// hip.winograd_conv dispatch: the compiler embedded the code object and packed
// the whole argument buffer, so this only launches it.
int wrap_launch_code_object(RuntimeState *state, const void *code_object,
                            const char *func_name, int64_t block_size,
                            int64_t grid_size, void *kernargs, size_t size,
                            void *const *zero_buffers,
                            const int64_t *zero_bytes, int64_t num_zero) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_launch_code_object\n");
    return -1;
  }
  // The generated code drops this status, so a failure must also land in the
  // device error flag that inference_compute reads after the stream sync.
  // Otherwise a missed launch leaves stale outputs that look valid.
  auto finish = [&](int status) {
    if (status != 0)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  if (!code_object || !func_name || !kernargs || block_size <= 0 ||
      grid_size <= 0 || num_zero < 0 ||
      (num_zero > 0 && (!zero_buffers || !zero_bytes))) {
    fprintf(stderr, "Invalid arguments in wrap_launch_code_object\n");
    return finish(-1);
  }

  OP_PROFILE(
      "code_object",
      [&] {
        char b[96];
        snprintf(b, sizeof(b), "%s,grid=%lld,block=%lld", func_name,
                 (long long)grid_size, (long long)block_size);
        return std::string(b);
      },
      state);

  RUNTIME_DEBUG_LOG("[REAL] wrap_launch_code_object(func=%s, block_size=%lld, "
                    "grid_size=%lld, kernargs_size=%zu)\n",
                    func_name, (long long)block_size, (long long)grid_size,
                    size);

  // Pooled scratch holds whatever the previous op left, so the fills run on
  // every launch, on the launch's stream.
  hipStream_t stream =
      static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));
  for (int64_t i = 0; i < num_zero; ++i) {
    hipError_t err = hipMemsetAsync(zero_buffers[i], 0,
                                    static_cast<size_t>(zero_bytes[i]), stream);
    if (err != hipSuccess) {
      fprintf(stderr, "wrap_launch_code_object: hipMemsetAsync failed: %s\n",
              hipGetErrorString(err));
      return finish(-1);
    }
  }

  return finish(hipdnn_ep_real::launch_code_object(
      state, code_object, func_name, block_size, grid_size, kernargs, size));
}
