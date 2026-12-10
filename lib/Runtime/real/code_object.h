/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPDNN_EP_REAL_CODE_OBJECT_H
#define HIPDNN_EP_REAL_CODE_OBJECT_H

// Launcher for GPU kernels that the compiler embeds in the model as
// pre-compiled code objects (ELF/HSACO blobs), as opposed to the custom
// kernels linked into the runtime. Shared by the op wrappers that dispatch
// such kernels; it does not depend on what produced the code object.

#include <cstddef>
#include <cstdint>

struct RuntimeState;

namespace hipdnn_ep_real {

// Launches `func_name` from `code_object` on the state's stream, over a 1-D
// grid of `grid_size` blocks of `block_size` threads. The kernel reads its
// arguments from `kernargs`, a packed buffer of `kernargs_size` bytes.
//
// The loaded module is cached for the life of the process, keyed by the
// `code_object` address alone. So `code_object` must be a constant that
// outlives every launch (a module-level global of the generated code), and
// each code object must be launched through a single `func_name`.
//
// Returns 0 on success and -1 on failure, after printing the cause. `state`
// must not be null. The caller owns error-flag reporting.
int launch_code_object(RuntimeState *state, const void *code_object,
                       const char *func_name, int64_t block_size,
                       int64_t grid_size, void *kernargs, size_t kernargs_size);

} // namespace hipdnn_ep_real

#endif // HIPDNN_EP_REAL_CODE_OBJECT_H
