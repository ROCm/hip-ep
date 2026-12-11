/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip_token_major_gqa's offline autotune resolver: host code in the per-arch
// custom_kernels_<arch> library with its embedded table, as
// gqa_autotune.cpp. The lookup, most-impactful axis first:
//
//   1. head_dim -- matched exactly: each head width is its own
//      instantiation of both kernels.
//   2. geometry -- the points of the exact (num_heads, kv_num_heads) pair
//      when the table measured it, else every point of the head width (the
//      head terms of the distance then pick the closest measured pair).
//   3. lengths -- the nearest point in weighted log2 space over num_heads,
//      kv_num_heads, batch, seq_q and seq_kv. Distance 0 is an Exact hit.
//
// A point whose config the request cannot run (the matrix-core kernel does
// not take the call, or lacks the instantiation) is skipped for the
// next-nearest. No usable point, or no table, leaves the request to the
// compiled-in heuristic, which always names a runnable config. Unlike GQA's
// table there are no per-head-width fallback rows: the query length decides
// the kernel, so one config per head width would be wrong for decode or for
// prompts; the whole head width's points serve instead.

#include "token_major_gqa_autotune.h"

#include "../common/nearest_lut.h"
#include "token_major_gqa_autotune_generated.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <memory>
#include <unordered_map>
#include <vector>

namespace hipdnn_ep {
namespace {

namespace fbs = hipdnn_ep::token_major_gqa_autotune::fbs;

constexpr uint32_t kSchemaVersion = 1;
// Bump with a change to what a config means or to the kernels it names.
constexpr const char kKernelAbi[] = "token-major-gqa-v1";
constexpr const char kLogVariable[] = "HIPDNN_TOKEN_MAJOR_GQA_LUT_LOG";
constexpr const char kGpuFreeArchVariable[] = "HIPDNN_EP_TOKEN_MAJOR_GQA_ARCH";

// The heuristic gives steps of at least this many query tokens to the
// matrix cores.
constexpr int kWmmaMinTokens = 16;

bool logOn() {
  static const bool on = autotune::envEnabled(kLogVariable);
  return on;
}

void logLine(const char *line) {
  if (autotune::logLineFirstSeen(line))
    std::fprintf(stderr, "%s\n", line);
}

// ---------------------------------------------------------------------------
// Kernel facts (token_major_gqa_wmma.hip's instantiations)
// ---------------------------------------------------------------------------

bool wmmaKnobs(int keyTile, int queryRows) {
  return (keyTile == 32 || keyTile == 64) &&
         (queryRows == 32 || queryRows == 64);
}

bool wmmaInstantiated(int headDim, int keyTile, int queryRows) {
  return (headDim == 64 || headDim == 128 || headDim == 256) &&
         wmmaKnobs(keyTile, queryRows);
}

bool validConfig(const TokenMajorGqaRequest &request,
                 const TokenMajorGqaConfig &config) {
  if (config.kernel == TokenMajorGqaKernel::Tile)
    return true;
  return request.wmma_available &&
         wmmaInstantiated(request.head_dim, config.key_tile,
                          config.query_rows);
}

// The matrix-core kernel for steps of 16 tokens or more, in the
// instantiation each head width ran best in on gfx1151 over a 512-token step
// against a 16K cache: wider heads want fewer keys a step (the values'
// accumulators fill the registers), narrower ones more. llama.cpp's tile
// kernel otherwise.
TokenMajorGqaConfig heuristic(const TokenMajorGqaRequest &request) {
  TokenMajorGqaConfig config{TokenMajorGqaKernel::Wmma, 32, 64};
  if (request.head_dim <= 64)
    config = {TokenMajorGqaKernel::Wmma, 64, 32};
  else if (request.head_dim <= 128)
    config = {TokenMajorGqaKernel::Wmma, 64, 64};
  if (request.seq_q < kWmmaMinTokens || !validConfig(request, config))
    return {TokenMajorGqaKernel::Tile, 0, 0};
  return config;
}

// ---------------------------------------------------------------------------
// Table
// ---------------------------------------------------------------------------

// A measured point, its logs taken once at load.
struct Point {
  float logs[5]; // num_heads, kv_num_heads, batch, seq_q, seq_kv
  uint16_t config;
};

struct Table {
  std::vector<TokenMajorGqaConfig> pool;
  // (head_dim, num_heads, kv_num_heads) -> its points.
  std::unordered_map<uint64_t, std::vector<Point>> byGeometry;
  // head_dim -> every point of the head width.
  std::unordered_map<uint32_t, std::vector<Point>> byHeadDim;
  float weights[5] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  bool loaded = false;
  uint32_t points = 0;
  uint32_t invalidPoints = 0;
};

uint64_t geometryKey(unsigned headDim, unsigned numHeads, unsigned kvHeads) {
  return static_cast<uint64_t>(headDim) |
         (static_cast<uint64_t>(numHeads) << 16) |
         (static_cast<uint64_t>(kvHeads) << 32);
}

bool compatible(const fbs::TokenMajorGqaAutotuneLut *lut) {
  if (lut->schema_version() != kSchemaVersion) {
    if (logOn())
      std::fprintf(stderr,
                   "[token-major-gqa-lut] schema %u != %u, ignoring table\n",
                   lut->schema_version(), kSchemaVersion);
    return false;
  }
  if (!lut->kernel_abi() || lut->kernel_abi()->str() != kKernelAbi) {
    if (logOn())
      std::fprintf(stderr,
                   "[token-major-gqa-lut] kernel_abi mismatch, ignoring table\n");
    return false;
  }
  if (lut->gpu_arch() && !lut->gpu_arch()->str().empty()) {
    const std::string actual = autotune::currentGpuArch(kGpuFreeArchVariable);
    if (actual != lut->gpu_arch()->str()) {
      if (logOn())
        std::fprintf(stderr,
                     "[token-major-gqa-lut] arch \"%s\" != device \"%s\", "
                     "ignoring\n",
                     lut->gpu_arch()->c_str(), actual.c_str());
      return false;
    }
  }
  return true;
}

// A config names a kernel, and a matrix-core config an instantiation's knobs.
bool configConsistent(const fbs::TokenMajorGqaTuneConfig &c) {
  if (c.kernel() == fbs::TokenMajorGqaKernel::Tile)
    return c.key_tile() == 0 && c.query_rows() == 0;
  return c.kernel() == fbs::TokenMajorGqaKernel::Wmma &&
         wmmaKnobs(c.key_tile(), c.query_rows());
}

void loadBuffer(Table &t, const unsigned char *data, size_t size) {
  if (!data || size == 0)
    return;
  flatbuffers::Verifier verifier(data, size);
  if (!fbs::VerifyTokenMajorGqaAutotuneLutBuffer(verifier)) {
    if (logOn())
      std::fprintf(stderr, "[token-major-gqa-lut] buffer failed verification\n");
    return;
  }
  const fbs::TokenMajorGqaAutotuneLut *lut =
      fbs::GetTokenMajorGqaAutotuneLut(data);
  if (!lut || !lut->points() || !lut->configs() || !compatible(lut))
    return;
  const float weights[5] = {lut->weight_num_heads(), lut->weight_kv_num_heads(),
                            lut->weight_batch(), lut->weight_seq_q(),
                            lut->weight_seq_kv()};
  for (const float w : weights) {
    if (!(w > 0.0f)) {
      if (logOn())
        std::fprintf(stderr, "[token-major-gqa-lut] non-positive weight\n");
      return;
    }
  }
  std::copy(std::begin(weights), std::end(weights), t.weights);

  std::vector<bool> usableConfig;
  for (const fbs::TokenMajorGqaTuneConfig *c : *lut->configs()) {
    usableConfig.push_back(configConsistent(*c));
    t.pool.push_back(TokenMajorGqaConfig{
        c->kernel() == fbs::TokenMajorGqaKernel::Wmma
            ? TokenMajorGqaKernel::Wmma
            : TokenMajorGqaKernel::Tile,
        c->key_tile(), c->query_rows()});
  }
  for (const fbs::TokenMajorGqaTunePoint *p : *lut->points()) {
    const unsigned index = p->config();
    if (index >= t.pool.size() || !usableConfig[index] || p->head_dim() == 0 ||
        p->num_heads() == 0 || p->kv_num_heads() == 0 || p->batch() == 0 ||
        p->seq_q() == 0 || p->seq_kv() == 0 ||
        p->num_heads() % p->kv_num_heads() != 0) {
      ++t.invalidPoints;
      continue;
    }
    Point point;
    point.logs[0] = std::log2(static_cast<float>(p->num_heads()));
    point.logs[1] = std::log2(static_cast<float>(p->kv_num_heads()));
    point.logs[2] = std::log2(static_cast<float>(p->batch()));
    point.logs[3] = std::log2(static_cast<float>(p->seq_q()));
    point.logs[4] = std::log2(static_cast<float>(p->seq_kv()));
    point.config = static_cast<uint16_t>(index);
    t.byGeometry[geometryKey(p->head_dim(), p->num_heads(), p->kv_num_heads())]
        .push_back(point);
    t.byHeadDim[p->head_dim()].push_back(point);
    ++t.points;
  }
  t.loaded = true;
  if (logOn())
    std::fprintf(stderr,
                 "[token-major-gqa-lut] loaded %u points in %zu geometries "
                 "(%u rejected), for %s\n",
                 t.points, t.byGeometry.size(), t.invalidPoints,
                 lut->gpu_arch() ? lut->gpu_arch()->c_str() : "?");
}

} // namespace
} // namespace hipdnn_ep

// Emitted by lib/Runtime/Kernels/CMakeLists.txt (_emit_lut_registry): one
// blob per family-member arch whose lut/<arch>.fb exists; the first one
// compatible() accepts loads.
extern "C" const unsigned char *const kTokenMajorGqaLutBlobs[];
extern "C" const size_t kTokenMajorGqaLutBlobSizes[];
extern "C" const size_t kTokenMajorGqaLutBlobCount;

namespace hipdnn_ep {
namespace {

Table &table() {
  static const std::unique_ptr<Table> t = [] {
    auto fresh = std::make_unique<Table>();
    for (size_t i = 0; i < kTokenMajorGqaLutBlobCount && !fresh->loaded; ++i)
      loadBuffer(*fresh, kTokenMajorGqaLutBlobs[i],
                 kTokenMajorGqaLutBlobSizes[i]);
    if (!fresh->loaded && logOn())
      std::fprintf(stderr, "[token-major-gqa-lut] no table for this device; "
                           "calls use the heuristic\n");
    return fresh;
  }();
  return *t;
}

void describe(char *buffer, size_t size, const char *how,
              const TokenMajorGqaRequest &r, const TokenMajorGqaResult &out) {
  const int written = std::snprintf(
      buffer, size,
      "[token-major-gqa-lut] %s d=%d B=%d H=%d G=%d sq=%d skv=%d -> ", how,
      r.head_dim, r.batch, r.num_heads, r.kv_num_heads, r.seq_q, r.seq_kv);
  if (written < 0 || static_cast<size_t>(written) >= size)
    return;
  if (out.config.kernel == TokenMajorGqaKernel::Tile)
    std::snprintf(buffer + written, size - written, "tile");
  else
    std::snprintf(buffer + written, size - written, "wmma(keys=%d,rows=%d)",
                  out.config.key_tile, out.config.query_rows);
  if (out.source == autotune::TuneSource::Nearest) {
    const size_t used = std::strlen(buffer);
    std::snprintf(buffer + used, size - used, " d=%.3f", out.distance);
  }
}

} // namespace
} // namespace hipdnn_ep

extern "C" {

void hip_token_major_gqa_autotune_resolve(
    const hipdnn_ep::TokenMajorGqaRequest *req,
    hipdnn_ep::TokenMajorGqaResult *out) {
  using namespace hipdnn_ep;
  const Table &t = table();
  if (t.loaded && req->head_dim > 0) {
    const float query[5] = {
        std::log2(static_cast<float>(std::max(req->num_heads, 1))),
        std::log2(static_cast<float>(std::max(req->kv_num_heads, 1))),
        std::log2(static_cast<float>(std::max(req->batch, 1))),
        std::log2(static_cast<float>(std::max(req->seq_q, 1))),
        std::log2(static_cast<float>(std::max(req->seq_kv, 1)))};
    auto distance2 = [&](const Point &p) {
      float sum = 0.0f;
      for (int i = 0; i < 5; ++i) {
        const float d = t.weights[i] * (query[i] - p.logs[i]);
        sum += d * d;
      }
      return sum;
    };
    auto usable = [&](const Point &p) {
      return validConfig(*req, t.pool[p.config]);
    };
    const std::vector<Point> *group = nullptr;
    const auto exact = t.byGeometry.find(
        geometryKey(static_cast<unsigned>(req->head_dim),
                    static_cast<unsigned>(std::max(req->num_heads, 0)),
                    static_cast<unsigned>(std::max(req->kv_num_heads, 0))));
    if (exact != t.byGeometry.end()) {
      group = &exact->second;
    } else {
      const auto width = t.byHeadDim.find(static_cast<uint32_t>(req->head_dim));
      if (width != t.byHeadDim.end())
        group = &width->second;
    }
    size_t chosen = 0;
    float chosenDistance2 = 0.0f;
    if (group && autotune::nearestUsable(*group, distance2, usable, chosen,
                                         chosenDistance2)) {
      out->config = t.pool[(*group)[chosen].config];
      out->source = chosenDistance2 == 0.0f ? autotune::TuneSource::Exact
                                            : autotune::TuneSource::Nearest;
      out->distance = std::sqrt(chosenDistance2);
      if (logOn()) {
        char line[192];
        describe(line, sizeof(line),
                 autotune::tune_source_name(out->source), *req, *out);
        logLine(line);
      }
      return;
    }
  }
  out->config = heuristic(*req);
  out->source = autotune::TuneSource::Heuristic;
  out->distance = 0.0f;
  if (logOn()) {
    char line[192];
    describe(line, sizeof(line), "heuristic", *req, *out);
    logLine(line);
  }
}

void hip_token_major_gqa_autotune_heuristic(
    const hipdnn_ep::TokenMajorGqaRequest *req,
    hipdnn_ep::TokenMajorGqaConfig *out) {
  *out = hipdnn_ep::heuristic(*req);
}

int hip_token_major_gqa_autotune_config_valid(
    const hipdnn_ep::TokenMajorGqaRequest *req,
    const hipdnn_ep::TokenMajorGqaConfig *config) {
  return hipdnn_ep::validConfig(*req, *config) ? 1 : 0;
}

int hip_token_major_gqa_autotune_table_loaded() {
  return hipdnn_ep::table().loaded ? 1 : 0;
}

uint32_t hip_token_major_gqa_autotune_point_count() {
  return hipdnn_ep::table().points;
}

uint32_t hip_token_major_gqa_autotune_invalid_points() {
  return hipdnn_ep::table().invalidPoints;
}

} // extern "C"
