/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

/* Invariant tests for K-quant MMQ's nearest-neighbour tile-width lookup, on
 * the real embedded table (lut/gfx1151.fb), GPU-free, through the same
 * extern "C" resolver custom_kernels_<arch> ships.
 *
 * As test_gqa_autotune.cpp, the assertions hold for any well-formed table
 * measured over the sweep's built-in grid: products of the grid resolve from
 * the table, others from their nearest point, and no product resolves to a
 * width whose row tile does not divide its rows. The row tiles are the
 * request's (kernel facts the caller has); the test makes them up.
 */
#include "kquant_mmq_autotune.h"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

using hipdnn_ep::kKquantMmqTileWidthCount;
using hipdnn_ep::kKquantMmqTileWidths;
using hipdnn_ep::KquantMmqConfig;
using hipdnn_ep::KquantMmqRequest;
using hipdnn_ep::KquantMmqResult;
using hipdnn_ep::autotune::TuneSource;

static int failures = 0;

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__);   \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

// hip_kquant_format_t (hip/kquant_abi.h).
constexpr int kQ4K = 0;
constexpr int kQ5_1 = 7;
constexpr int kIq1M = 19;

static KquantMmqRequest request(int format, int routed, int columns, int rows,
                                int k, int experts, int tileRows = 64) {
  KquantMmqRequest req{format, routed, columns, rows, k, experts, {}};
  for (int &r : req.tile_rows)
    r = tileRows;
  return req;
}

static KquantMmqResult resolve(const KquantMmqRequest &req) {
  KquantMmqResult out;
  hip_kquant_mmq_autotune_resolve(&req, &out);
  return out;
}

int main() {
#ifdef _WIN32
  _putenv_s("HIPDNN_EP_KQUANT_MMQ_ARCH", "gfx1151");
#else
  setenv("HIPDNN_EP_KQUANT_MMQ_ARCH", "gfx1151", 1);
#endif

  CHECK(hip_kquant_mmq_autotune_table_loaded() == 1,
        "the gfx1151 table did not load");
  CHECK(hip_kquant_mmq_autotune_point_count() > 0, "the table is empty");
  CHECK(hip_kquant_mmq_autotune_invalid_points() == 0,
        "the table has rejected points");

  // Products of the sweep's grid are measured points; widths that run them.
  for (const KquantMmqRequest &req :
       {request(kQ4K, 0, 512, 4096, 4096, 1),
        request(kQ4K, 0, 16, 14336, 4096, 1),
        // 512 tokens to 8 of 512 experts: 8 rows an expert, 9 at least.
        request(kQ5_1, 1, 9, 512, 2048, 512)}) {
    const KquantMmqResult r = resolve(req);
    CHECK(r.source == TuneSource::Exact, "a grid product did not resolve "
                                         "exactly");
    CHECK(hip_kquant_mmq_autotune_width_valid(&req, r.config.tile_width) == 1,
          "a grid product resolved to a width that does not run it");
  }

  // Between grid points: the nearest one.
  {
    const KquantMmqResult r = resolve(request(kQ4K, 0, 300, 4608, 3072, 1));
    CHECK(r.source == TuneSource::Nearest && r.distance > 0.0f,
          "an unmeasured product did not resolve to its nearest point");
  }

  // Columns between the table's points take the narrowest width of the
  // chosen width's tile count: no narrower width covers them in as few
  // tiles.
  for (const int columns : {105, 129, 288, 1950}) {
    const KquantMmqRequest req = request(kQ4K, 0, columns, 5120, 5120, 1);
    const int width = resolve(req).config.tile_width;
    const int tiles = (columns + width - 1) / width;
    for (const int narrower : kKquantMmqTileWidths)
      CHECK(narrower >= width || (columns + narrower - 1) / narrower > tiles,
            "a narrower width covers the columns in as few tiles");
  }

  // A row tile at one width only: whatever the table measured, the answer
  // runs the product.
  for (int only = 0; only < kKquantMmqTileWidthCount; ++only) {
    KquantMmqRequest req = request(kQ4K, 0, 512, 4096, 4096, 1, 0);
    req.tile_rows[only] = 64;
    const KquantMmqResult r = resolve(req);
    CHECK(r.config.tile_width == kKquantMmqTileWidths[only],
          "the only width that runs the product was not chosen");
  }

  // No width runs the product: the bounded tile (0), from the heuristic.
  {
    const KquantMmqResult r = resolve(request(kQ4K, 0, 512, 4096, 4096, 1, 0));
    CHECK(r.source == TuneSource::Heuristic && r.config.tile_width == 0,
          "a product no width runs did not take the bounded tile");
  }

  // A format the table has no point for falls to the heuristic: the
  // narrowest width covering the columns in the fewest tiles.
  {
    const KquantMmqRequest req = request(kIq1M, 0, 100, 4096, 4096, 1);
    const KquantMmqResult r = resolve(req);
    CHECK(r.source == TuneSource::Heuristic && r.config.tile_width == 112,
          "an unmeasured format did not take the heuristic width");
    KquantMmqConfig c;
    hip_kquant_mmq_autotune_heuristic(&req, &c);
    CHECK(c.tile_width == 112, "the heuristic width is not the narrowest");
  }

  if (failures)
    std::fprintf(stderr, "%d failure(s)\n", failures);
  else
    std::printf("kquant_mmq autotune: all checks passed (%u points)\n",
                hip_kquant_mmq_autotune_point_count());
  return failures ? 1 : 0;
}
