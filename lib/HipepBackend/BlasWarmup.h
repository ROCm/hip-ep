/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// BlasWarmup - hipBLASLt's kernels of a split's products loaded before the
// split first runs.
//
// hipBLASLt loads the code objects of a problem type (its data types and
// transposes) as a process first runs a product of that type, in the
// product's call: a vision encoder's first product of each type waits for
// them each process. Their loading is the process's, whichever handle runs the
// product, so a product of the type on a thread of its own, as the split's
// code is prepared, loads them off the split's path.

#ifndef HIPEP_BACKEND_BLAS_WARMUP_H
#define HIPEP_BACKEND_BLAS_WARMUP_H

#include "hip/Frontend/Ggml/SplitGraph.h"

namespace hipep_backend {

/// Starts, once a process and device for each, a background product of each
/// hipBLASLt type `description`'s products by dense weights run, when it is
/// an encoder's graph (without state): the products the lowering picks for
/// them by their precisions (MulMatProducts.h).
void warmEncoderProducts(
    int device, const hip::ggml::capture::SplitDescription &description);

/// Waits for the background products started so far: the library's code
/// must outlive them (a library unloaded under one crashes the process).
void waitForWarmups();

} // namespace hipep_backend

#endif // HIPEP_BACKEND_BLAS_WARMUP_H
