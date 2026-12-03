/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Compile-time switch for tensor dumping. The compiler emits hip.dump_tensor
// observers only when HIP_EP_TENSOR_DUMP_DIR is non-empty at compile time. The
// artifact records the decision so a cached artifact cannot silently run
// without its dumps. The runtime reads the same variable only to choose the
// output directory.

#ifndef HIP_COMPILER_TENSORDUMP_H
#define HIP_COMPILER_TENSORDUMP_H

// hip/env.h, not hip/debug_log.h: debug_log.h pulls in LLVM headers, which
// must not precede the HIP headers in translation units such as
// MlirCustomOp.cpp (MSVC then fails to parse amd_hip_vector_types.h).
#include "hip/env.h"

namespace hip::compiler {

inline constexpr const char *kTensorDumpDirEnv = "HIP_EP_TENSOR_DUMP_DIR";

// True when the variable is set and non-empty. A value longer than the probe
// buffer still reports its required size on Windows (non-zero), which is
// all this needs.
inline bool tensorDumpRequestedAtCompile() {
  char probe[2];
  return hipdnn_ep::read_env(kTensorDumpDirEnv, probe, sizeof(probe)) > 0;
}

} // namespace hip::compiler

#endif // HIP_COMPILER_TENSORDUMP_H
