/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

/* Invariant tests for K-quant MMVQ's nearest-neighbour launch lookup, on the
 * real embedded table (lut/gfx1151.fb), GPU-free, through the same
 * extern "C" resolver custom_kernels_<arch> ships: a measured product
 * resolves exactly, any product to a launch it can run, and a forced launch
 * (the sweep's) wins while forced.
 */
#include "kquant_mmvq_autotune.h"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

using hipdnn_ep::KquantMmvqConfig;
using hipdnn_ep::KquantMmvqRequest;
using hipdnn_ep::KquantMmvqResult;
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
constexpr int kQ5_0 = 6;
constexpr int kQ8_0 = 3;

static KquantMmvqRequest request(int kind, int format, int rows, int k,
                                 int routes, int wave = 32) {
  return KquantMmvqRequest{kind, format, rows, k, routes, wave, 32};
}

static KquantMmvqResult resolve(const KquantMmvqRequest &req) {
  KquantMmvqResult out;
  hip_kquant_mmvq_autotune_resolve(&req, &out);
  return out;
}

int main() {
#ifdef _WIN32
  _putenv_s("HIPDNN_EP_KQUANT_MMVQ_ARCH", "gfx1151");
#else
  setenv("HIPDNN_EP_KQUANT_MMVQ_ARCH", "gfx1151", 1);
#endif

  CHECK(hip_kquant_mmvq_autotune_table_loaded() == 1,
        "the gfx1151 table did not load");
  CHECK(hip_kquant_mmvq_autotune_point_count() > 0, "the table is empty");
  CHECK(hip_kquant_mmvq_autotune_invalid_points() == 0,
        "the table has rejected points");

  // Products the sweep measured (GGUF models' decode products).
  for (const KquantMmvqRequest &req :
       {request(hipdnn_ep::kKquantMmvqDense, kQ8_0, 2688, 4096, 1),
        request(hipdnn_ep::kKquantMmvqRouted, kQ5_0, 1856, 2688, 6)}) {
    const KquantMmvqResult r = resolve(req);
    CHECK(r.source == TuneSource::Exact,
          "a measured product did not resolve exactly");
    CHECK(hip_kquant_mmvq_autotune_config_valid(&req, &r.config) == 1,
          "a measured product resolved to a launch it cannot run");
  }

  // Any product resolves to a launch it runs; a 64-lane wave too.
  for (const KquantMmvqRequest &req :
       {request(hipdnn_ep::kKquantMmvqDenseGlu, kQ4K, 777, 1536, 1),
        request(hipdnn_ep::kKquantMmvqRoutedSum, kQ4K, 3000, 768, 8),
        request(hipdnn_ep::kKquantMmvqRoutedGlu, kQ4K, 512, 2048, 8, 64)}) {
    const KquantMmvqResult r = resolve(req);
    CHECK(hip_kquant_mmvq_autotune_config_valid(&req, &r.config) == 1,
          "a product resolved to a launch it cannot run");
  }

  // The heuristic: a wave a column with the default threads, and for a
  // routed row of few Q8_1 groups the lanes leaving the fewest idle.
  KquantMmvqConfig heuristic;
  KquantMmvqRequest small =
      request(hipdnn_ep::kKquantMmvqRouted, kQ4K, 512, 768, 8);
  hip_kquant_mmvq_autotune_heuristic(&small, &heuristic);
  CHECK(heuristic.lanes == 8 && heuristic.threads == 32,
        "24 groups take 8 lanes");
  KquantMmvqRequest wide =
      request(hipdnn_ep::kKquantMmvqRouted, kQ4K, 512, 2688, 8);
  hip_kquant_mmvq_autotune_heuristic(&wide, &heuristic);
  CHECK(heuristic.lanes == 0, "84 groups take a wave");

  // A routed row of two groups (a latent attention's per-head products):
  // two lanes, whatever the table measured for longer rows; a wave or a
  // group of 8 idles most of its lanes there, and only routed products have
  // the narrower groups.
  KquantMmvqRequest twoGroups =
      request(hipdnn_ep::kKquantMmvqRouted, kQ8_0, 256, 64, 32);
  hip_kquant_mmvq_autotune_heuristic(&twoGroups, &heuristic);
  CHECK(heuristic.lanes == 2, "2 groups take 2 lanes");
  KquantMmvqResult r = resolve(twoGroups);
  CHECK(r.config.lanes == 2 || r.config.lanes == 4,
        "a routed row of 2 groups resolved to a wide lane group");
  const KquantMmvqConfig waveWide{0, 32};
  const KquantMmvqConfig eightLanes{8, 32};
  const KquantMmvqConfig twoLanes{2, 32};
  CHECK(hip_kquant_mmvq_autotune_config_valid(&twoGroups, &waveWide) == 0 &&
            hip_kquant_mmvq_autotune_config_valid(&twoGroups, &eightLanes) ==
                0,
        "a lane group over twice a routed row's groups was accepted");
  KquantMmvqRequest denseTwoGroups =
      request(hipdnn_ep::kKquantMmvqDense, kQ8_0, 256, 64, 1);
  CHECK(hip_kquant_mmvq_autotune_config_valid(&denseTwoGroups, &twoLanes) ==
            0,
        "a dense product accepted a group of 2 lanes");

  // A forced launch wins while it runs the product, and only then.
  const KquantMmvqConfig forced{16, 128};
  hip_kquant_mmvq_autotune_force(&forced);
  r = resolve(small);
  CHECK(r.config.lanes == 16 && r.config.threads == 128,
        "the forced launch did not win");
  KquantMmvqRequest wave16 = small;
  wave16.wave_size = 16;
  r = resolve(wave16);
  CHECK(r.config.lanes != 16, "a launch wider than the wave was forced");
  hip_kquant_mmvq_autotune_force(nullptr);

  if (failures) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::printf("KquantMmvqAutotuneUnitTest: all checks passed\n");
  return 0;
}
