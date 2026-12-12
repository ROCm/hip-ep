/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

/* Invariant tests for hip_token_major_gqa's nearest-neighbour table lookup,
 * on the real embedded table (lut/gfx1151.fb), GPU-free, through the same
 * extern "C" resolver custom_kernels_<arch> ships.
 *
 * As test_gqa_autotune.cpp, the assertions hold for any well-formed table
 * measured over the sweep's built-in grid rather than pinning its configs:
 * shapes of the grid resolve from the table, others from their nearest
 * point, and nothing resolves to a config the request cannot run.
 */
#include "token_major_gqa_autotune.h"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

using hipdnn_ep::TokenMajorGqaConfig;
using hipdnn_ep::TokenMajorGqaKernel;
using hipdnn_ep::TokenMajorGqaRequest;
using hipdnn_ep::TokenMajorGqaResult;
using hipdnn_ep::autotune::TuneSource;

static int failures = 0;

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__);   \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

static TokenMajorGqaRequest request(int d, int H, int G, int sq, int skv,
                                    bool wmma = true) {
  return TokenMajorGqaRequest{d, /*batch=*/1, H, G, sq, skv, wmma ? 1 : 0};
}

static TokenMajorGqaResult resolve(const TokenMajorGqaRequest &req) {
  TokenMajorGqaResult out;
  hip_token_major_gqa_autotune_resolve(&req, &out);
  return out;
}

static bool runnable(const TokenMajorGqaRequest &req,
                     const TokenMajorGqaResult &r) {
  return hip_token_major_gqa_autotune_config_valid(&req, &r.config) != 0;
}

int main() {
#ifdef _WIN32
  _putenv_s("HIPDNN_EP_TOKEN_MAJOR_GQA_ARCH", "gfx1151");
#else
  setenv("HIPDNN_EP_TOKEN_MAJOR_GQA_ARCH", "gfx1151", 1);
#endif

  CHECK(hip_token_major_gqa_autotune_table_loaded() == 1,
        "the gfx1151 table did not load");
  CHECK(hip_token_major_gqa_autotune_point_count() > 0, "the table is empty");
  CHECK(hip_token_major_gqa_autotune_invalid_points() == 0,
        "the table has rejected points");

  // Shapes of the sweep's grid are measured points.
  for (const auto &req :
       {request(128, 32, 8, 512, 8192), request(256, 24, 2, 512, 32768),
        request(64, 64, 8, 1, 2048), request(128, 40, 10, 16, 2048)}) {
    const TokenMajorGqaResult r = resolve(req);
    CHECK(r.source == TuneSource::Exact,
          "a grid shape did not resolve exactly");
    CHECK(runnable(req, r), "a grid shape resolved to an unrunnable config");
  }

  // A length between grid points, and a geometry the grid lacks, resolve to
  // their nearest measured point.
  {
    const TokenMajorGqaResult r = resolve(request(128, 32, 8, 300, 5000));
    CHECK(r.source == TuneSource::Nearest && r.distance > 0.0f,
          "an unmeasured length did not resolve to its nearest point");
    const TokenMajorGqaResult g = resolve(request(128, 12, 3, 512, 4096));
    CHECK(g.source == TuneSource::Nearest,
          "an unmeasured geometry did not resolve from its head width");
  }

  // Without the matrix-core kernel no answer names it.
  for (const int sq : {1, 16, 512, 2048}) {
    for (const int d : {64, 128, 256}) {
      const TokenMajorGqaRequest req = request(d, 32, 8, sq, 4096, false);
      const TokenMajorGqaResult r = resolve(req);
      CHECK(r.config.kernel == TokenMajorGqaKernel::Tile,
            "a request without WMMA resolved to WMMA");
    }
  }

  // A head width the table lacks falls to the heuristic, which names the
  // tile kernel where the matrix-core one has no instantiation.
  {
    const TokenMajorGqaRequest req = request(80, 32, 8, 512, 4096);
    const TokenMajorGqaResult r = resolve(req);
    CHECK(r.source == TuneSource::Heuristic,
          "an unmeasured head width did not fall to the heuristic");
    CHECK(r.config.kernel == TokenMajorGqaKernel::Tile,
          "WMMA named for a head width without an instantiation");
  }

  // The heuristic: decode on the tile kernel, prompts on the matrix cores.
  {
    const TokenMajorGqaRequest decode = request(128, 32, 8, 1, 4096);
    const TokenMajorGqaRequest prompt = request(128, 32, 8, 512, 4096);
    TokenMajorGqaConfig c;
    hip_token_major_gqa_autotune_heuristic(&decode, &c);
    CHECK(c.kernel == TokenMajorGqaKernel::Tile, "heuristic decode not tile");
    hip_token_major_gqa_autotune_heuristic(&prompt, &c);
    CHECK(c.kernel == TokenMajorGqaKernel::Wmma, "heuristic prompt not WMMA");
    CHECK(hip_token_major_gqa_autotune_config_valid(&prompt, &c) == 1,
          "the heuristic named an unrunnable config");
    TokenMajorGqaRequest unavailable = prompt;
    unavailable.wmma_available = 0;
    const TokenMajorGqaConfig wmma{TokenMajorGqaKernel::Wmma};
    CHECK(hip_token_major_gqa_autotune_config_valid(&unavailable, &wmma) == 0,
          "WMMA accepted for a call the kernel does not take");
  }

  if (failures)
    std::fprintf(stderr, "%d failure(s)\n", failures);
  else
    std::printf("token_major_gqa autotune: all checks passed (%u points)\n",
                hip_token_major_gqa_autotune_point_count());
  return failures ? 1 : 0;
}
