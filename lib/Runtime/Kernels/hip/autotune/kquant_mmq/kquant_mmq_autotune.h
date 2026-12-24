/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPDNN_EP_KQUANT_MMQ_AUTOTUNE_H
#define HIPDNN_EP_KQUANT_MMQ_AUTOTUNE_H

// The tile width a K-quant MMQ product runs in, resolved from a measured
// table as gqa_autotune.h resolves GQA's launch configs. The resolver and
// its table live in custom_kernels_<arch>; kquant_mmq_plan.hip calls it for
// every product, the sweep (tools/) and the tests through the C-ABI below.

#include "../common/tune_source.h"

#include <cstdint>

namespace hipdnn_ep {

// The tile widths MMQ instantiates (kquant_mmq_launch.h's kTileWidths).
constexpr int kKquantMmqTileWidthCount = 8;
constexpr int kKquantMmqTileWidths[kKquantMmqTileWidthCount] = {
    16, 32, 48, 64, 80, 96, 112, 128};

struct KquantMmqRequest {
  int format; // hip_kquant_format_t
  int routed; // a mixture of experts' product
  // The columns the tile is chosen for: a dense product's activation rows,
  // a routed one's rows an expert sees on average.
  int columns;
  int rows; // N, output features
  int k;
  int experts; // 1 unrouted
  // The format's row tile at each of kKquantMmqTileWidths, 0 where it has
  // none: a width runs a product whose rows its row tile divides. (Kernel
  // facts the caller has; hip_kquant_mmq_tile_rows reports them.)
  int tile_rows[kKquantMmqTileWidthCount];
};

struct KquantMmqConfig {
  // 0: no width's row tile divides the rows, so the product runs in the
  // bounded tile.
  int tile_width;
};

struct KquantMmqResult {
  KquantMmqConfig config;
  autotune::TuneSource source;
  float distance; // weighted log2 distance; 0 on Exact and on Heuristic
};

} // namespace hipdnn_ep

extern "C" {

HIP_KERNEL_API void
hip_kquant_mmq_autotune_resolve(const hipdnn_ep::KquantMmqRequest *req,
                                hipdnn_ep::KquantMmqResult *out);

// The compiled-in policy alone (llama.cpp's: the narrowest width that covers
// the columns in the fewest tiles), for the sweep to mark the width a table
// entry must beat.
HIP_KERNEL_API void
hip_kquant_mmq_autotune_heuristic(const hipdnn_ep::KquantMmqRequest *req,
                                  hipdnn_ep::KquantMmqConfig *out);

// Whether `tile_width` runs the request's product.
HIP_KERNEL_API int
hip_kquant_mmq_autotune_width_valid(const hipdnn_ep::KquantMmqRequest *req,
                                    int tile_width);

HIP_KERNEL_API int hip_kquant_mmq_autotune_table_loaded();
HIP_KERNEL_API uint32_t hip_kquant_mmq_autotune_point_count();
HIP_KERNEL_API uint32_t hip_kquant_mmq_autotune_invalid_points();

} // extern "C"

#endif // HIPDNN_EP_KQUANT_MMQ_AUTOTUNE_H
