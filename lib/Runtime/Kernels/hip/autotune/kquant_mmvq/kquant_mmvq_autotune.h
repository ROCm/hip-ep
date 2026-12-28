/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPDNN_EP_KQUANT_MMVQ_AUTOTUNE_H
#define HIPDNN_EP_KQUANT_MMVQ_AUTOTUNE_H

// The launch a K-quant MMVQ product (a decode step's: a column a lane group
// over few activation rows) runs in - the lanes an output column takes and
// the threads a workgroup holds - resolved from a measured table as
// kquant_mmq_autotune.h resolves MMQ's tile width. The resolver and its table
// live in custom_kernels_<arch>; kquant_matmul_kernel.hip's MMVQ launchers
// call it, the sweep (tools/) and the tests through the C-ABI below.

#include "../common/tune_source.h"

#include <cstdint>

namespace hipdnn_ep {

// The products: dense (one weight; parts of one launch alike), a dense
// gated linear unit, and a mixture of experts' routed products, their gated
// linear unit and their weighted sum.
enum KquantMmvqKind : int {
  kKquantMmvqDense = 0,
  kKquantMmvqDenseGlu = 1,
  kKquantMmvqRouted = 2,
  kKquantMmvqRoutedGlu = 3,
  kKquantMmvqRoutedSum = 4,
};

struct KquantMmvqRequest {
  int kind;   // KquantMmvqKind
  int format; // hip_kquant_format_t; a GLU's gate format
  int rows;   // N, output features
  int k;
  int routes; // selected experts a token; 1 unrouted
  // Device facts the caller has: its wave size and the threads a workgroup
  // holds by default.
  int wave_size;
  int default_threads;
};

struct KquantMmvqConfig {
  int lanes;   // lanes an output column: 0 (a wave), 8 or 16
  int threads; // a workgroup's
};

struct KquantMmvqResult {
  KquantMmvqConfig config;
  autotune::TuneSource source;
  float distance; // weighted log2 distance; 0 on Exact and on Heuristic
};

} // namespace hipdnn_ep

extern "C" {

HIP_KERNEL_API void
hip_kquant_mmvq_autotune_resolve(const hipdnn_ep::KquantMmvqRequest *req,
                                 hipdnn_ep::KquantMmvqResult *out);

// The compiled-in policy alone: a wave a column with the default threads,
// and for a routed product the lanes that leave the fewest of K's Q8_1
// groups idle (the whole wave for a row of two waves' groups or more).
HIP_KERNEL_API void
hip_kquant_mmvq_autotune_heuristic(const hipdnn_ep::KquantMmvqRequest *req,
                                   hipdnn_ep::KquantMmvqConfig *out);

// Whether `config` runs the request's product.
HIP_KERNEL_API int
hip_kquant_mmvq_autotune_config_valid(const hipdnn_ep::KquantMmvqRequest *req,
                                      const hipdnn_ep::KquantMmvqConfig *config);

// For the sweep: every product runs in `config` (null: as resolved) when it
// is valid for it.
HIP_KERNEL_API void
hip_kquant_mmvq_autotune_force(const hipdnn_ep::KquantMmvqConfig *config);

HIP_KERNEL_API int hip_kquant_mmvq_autotune_table_loaded();
HIP_KERNEL_API uint32_t hip_kquant_mmvq_autotune_point_count();
HIP_KERNEL_API uint32_t hip_kquant_mmvq_autotune_invalid_points();

} // extern "C"

#endif // HIPDNN_EP_KQUANT_MMVQ_AUTOTUNE_H
