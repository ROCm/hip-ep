/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// BlasWarmup - hipBLASLt's kernels of a split's half-precision products
// loaded before the split first runs.
//
// hipBLASLt loads the code objects of a problem type (its data types and
// transposes) as a process first runs a product of that type, in the
// product's call: a vision encoder's first f16 product waits for them each
// process. Their loading is the process's, whichever handle runs the
// product, so a product of the type on a thread of its own, as the split's
// code is prepared, loads them off the split's path.

#ifndef HIPEP_BACKEND_BLAS_WARMUP_H
#define HIPEP_BACKEND_BLAS_WARMUP_H

#include "hip/Frontend/Ggml/SplitGraph.h"

namespace hipep_backend {

/// Starts, once a process and device for each, a background product of the
/// f16 and bf16 types `description`'s products by weights of those types run
/// through hipBLASLt.
void warmHalfProducts(int device,
                      const hip::ggml::capture::SplitDescription &description);

} // namespace hipep_backend

#endif // HIPEP_BACKEND_BLAS_WARMUP_H
