/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "code_object.h"
#include "runtime_types.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

#include <hip/hip_runtime.h>

// RocMLIR dispatch runtime wrapper (hip.rocmlir).
//
// The generated IR embeds a pre-compiled GPU kernel (ELF/HSACO blob) in
// `kernel_binary`, stages the operand data pointers (inputs first, then output)
// into `kernargs` (a packed buffer of `size` bytes), and passes the launch
// geometry derived from the tuned perfConfig: `block_size` threads per block,
// `grid_size` blocks per grid (rocMLIR's convention, see MIGraphX's
// get_launch_params: global work-items = block_size * grid_size).
//
// The module load and the launch are not specific to rocMLIR: see
// launch_code_object.

int wrap_rocmlir_prefill(RuntimeState *state, void *buffer, int64_t count,
                         int64_t element_bytes, uint64_t pattern) {
  // The generated code drops this status, so a failure must also land in the
  // device error flag that inference_compute reads after the stream sync.
  // Otherwise a missed fill or launch leaves stale outputs that look valid.
  auto finish = [&](int status) {
    if (status != 0)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  if (!state || count < 0) {
    fprintf(stderr, "Invalid arguments in wrap_rocmlir_prefill\n");
    return finish(-1);
  }
  if (element_bytes != 1 && element_bytes != 2 && element_bytes != 4) {
    fprintf(stderr, "wrap_rocmlir_prefill: unsupported element size %lld\n",
            (long long)element_bytes);
    return finish(-1);
  }
  // An empty tensor may carry a null pointer, as in the other wrappers: filling
  // nothing is a no-op, while a null buffer with elements is an error.
  if (count == 0)
    return 0;
  if (!buffer) {
    fprintf(stderr, "wrap_rocmlir_prefill: null buffer\n");
    return finish(-1);
  }
  hipStream_t stream =
      static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));
  auto *device = static_cast<hipDeviceptr_t>(buffer);
  size_t n = static_cast<size_t>(count);
  (void)hipGetLastError();
  hipError_t err;
  switch (element_bytes) {
  case 1:
    err = hipMemsetD8Async(device, static_cast<unsigned char>(pattern), n,
                           stream);
    break;
  case 2:
    err = hipMemsetD16Async(device, static_cast<unsigned short>(pattern), n,
                            stream);
    break;
  case 4:
    err = hipMemsetD32Async(
        device, static_cast<int>(static_cast<uint32_t>(pattern)), n, stream);
    break;
  default:
    fprintf(stderr, "wrap_rocmlir_prefill: unsupported element size %lld\n",
            (long long)element_bytes);
    return finish(-1);
  }
  if (err != hipSuccess) {
    fprintf(stderr, "wrap_rocmlir_prefill: hipMemsetD%lldAsync failed: %s\n",
            (long long)(element_bytes * 8), hipGetErrorString(err));
    return finish(-1);
  }
  return 0;
}

int wrap_rocmlir(RuntimeState *state, const char *kernel_binary,
                 char *func_name, int64_t block_size, int64_t grid_size,
                 void *kernargs, size_t size) {
  // The generated code drops this status, so a failure must also land in the
  // device error flag that inference_compute reads after the stream sync.
  // Otherwise a missed fill or launch leaves stale outputs that look valid.
  auto finish = [&](int status) {
    if (status != 0)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_rocmlir\n");
    return finish(-1);
  }

  OP_PROFILE(
      "rocmlir",
      [&] {
        char b[96];
        snprintf(b, sizeof(b), "%s,grid=%lld,block=%lld",
                 func_name ? func_name : "(null)", (long long)grid_size,
                 (long long)block_size);
        return std::string(b);
      },
      state);

  RUNTIME_DEBUG_LOG("[REAL] wrap_rocmlir(func=%s, block_size=%lld, "
                    "grid_size=%lld, kernargs_size=%zu)\n",
                    func_name ? func_name : "(null)", (long long)block_size,
                    (long long)grid_size, size);

  return finish(hipdnn_ep_real::launch_code_object(
      state, kernel_binary, func_name, block_size, grid_size, kernargs, size));
}
