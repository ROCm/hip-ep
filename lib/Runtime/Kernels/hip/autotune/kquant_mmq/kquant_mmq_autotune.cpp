/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// K-quant MMQ's offline autotune resolver: host code in the per-arch
// custom_kernels_<arch> library with its embedded table, as
// gqa_autotune.cpp. The lookup:
//
//   1. format and routing -- matched exactly: each format is its own
//      kernel instantiation, and a routed product's grid spans every
//      expert's tiles.
//   2. the nearest point in weighted log2 space over columns (the columns
//      the tile is chosen for), rows, k and experts. Distance 0 is an Exact
//      hit.
//
// A point whose width does not run the product (its row tile does not
// divide the rows) is skipped for the next-nearest. No usable point, or no
// table, leaves the product to the compiled-in heuristic, llama.cpp's
// choice, which always names a runnable width (or the bounded tile).

#include "kquant_mmq_autotune.h"

#include "../common/nearest_lut.h"
#include "kquant_mmq_autotune_generated.h"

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

namespace fbs = hipdnn_ep::kquant_mmq_autotune::fbs;

constexpr uint32_t kSchemaVersion = 1;
// Bump with a change to the tile kernels that invalidates measured winners.
constexpr const char kKernelAbi[] = "kquant-mmq-v1";
constexpr const char kLogVariable[] = "HIPDNN_KQUANT_MMQ_LUT_LOG";
constexpr const char kGpuFreeArchVariable[] = "HIPDNN_EP_KQUANT_MMQ_ARCH";

bool logOn() {
  static const bool on = autotune::envEnabled(kLogVariable);
  return on;
}

int widthIndex(int width) {
  for (int i = 0; i < kKquantMmqTileWidthCount; ++i)
    if (kKquantMmqTileWidths[i] == width)
      return i;
  return -1;
}

bool validWidth(const KquantMmqRequest &request, int width) {
  const int index = widthIndex(width);
  if (index < 0)
    return false;
  const int tileRows = request.tile_rows[index];
  return tileRows > 0 && request.rows % tileRows == 0;
}

// The narrowest width that covers the columns in the fewest tiles and runs
// the product; 0 (the bounded tile) if none runs it.
int heuristicWidth(const KquantMmqRequest &request) {
  int best = 0;
  int bestTiles = 0;
  for (const int width : kKquantMmqTileWidths) {
    if (!validWidth(request, width))
      continue;
    const int tiles = (request.columns + width - 1) / width;
    if (best == 0 || tiles < bestTiles) {
      best = width;
      bestTiles = tiles;
    }
  }
  return best;
}

// The narrowest width that runs the product in as many column tiles as
// `width`: a width measured at other columns (the table's points are powers
// of two) keeps its tile count but not its padding - 129 columns in two
// tiles of 80, not of 128.
int tightenedWidth(const KquantMmqRequest &request, int width) {
  if (width <= 0)
    return width;
  const int tiles = (request.columns + width - 1) / width;
  for (const int narrower : kKquantMmqTileWidths)
    if (narrower < width && validWidth(request, narrower) &&
        (request.columns + narrower - 1) / narrower == tiles)
      return narrower;
  return width;
}

// A measured point, its logs taken once at load.
struct Point {
  float logs[4]; // columns, rows, k, experts
  uint8_t width;
};

struct Table {
  // (format, routed) -> its points.
  std::unordered_map<uint32_t, std::vector<Point>> groups;
  float weights[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  bool loaded = false;
  uint32_t points = 0;
  uint32_t invalidPoints = 0;
};

uint32_t groupKey(unsigned format, bool routed) {
  return format | (routed ? 0x100u : 0u);
}

bool compatible(const fbs::KquantMmqAutotuneLut *lut) {
  if (lut->schema_version() != kSchemaVersion) {
    if (logOn())
      std::fprintf(stderr, "[kquant-mmq-lut] schema %u != %u, ignoring table\n",
                   lut->schema_version(), kSchemaVersion);
    return false;
  }
  if (!lut->kernel_abi() || lut->kernel_abi()->str() != kKernelAbi) {
    if (logOn())
      std::fprintf(stderr,
                   "[kquant-mmq-lut] kernel_abi mismatch, ignoring table\n");
    return false;
  }
  if (lut->gpu_arch() && !lut->gpu_arch()->str().empty()) {
    const std::string actual = autotune::currentGpuArch(kGpuFreeArchVariable);
    if (actual != lut->gpu_arch()->str()) {
      if (logOn())
        std::fprintf(stderr,
                     "[kquant-mmq-lut] arch \"%s\" != device \"%s\", "
                     "ignoring\n",
                     lut->gpu_arch()->c_str(), actual.c_str());
      return false;
    }
  }
  return true;
}

void loadBuffer(Table &t, const unsigned char *data, size_t size) {
  if (!data || size == 0)
    return;
  flatbuffers::Verifier verifier(data, size);
  if (!fbs::VerifyKquantMmqAutotuneLutBuffer(verifier)) {
    if (logOn())
      std::fprintf(stderr, "[kquant-mmq-lut] buffer failed verification\n");
    return;
  }
  const fbs::KquantMmqAutotuneLut *lut = fbs::GetKquantMmqAutotuneLut(data);
  if (!lut || !lut->points() || !compatible(lut))
    return;
  const float weights[4] = {lut->weight_columns(), lut->weight_rows(),
                            lut->weight_k(), lut->weight_experts()};
  for (const float w : weights) {
    if (!(w > 0.0f)) {
      if (logOn())
        std::fprintf(stderr, "[kquant-mmq-lut] non-positive weight\n");
      return;
    }
  }
  std::copy(std::begin(weights), std::end(weights), t.weights);
  for (const fbs::KquantMmqTunePoint *p : *lut->points()) {
    if (widthIndex(p->tile_width()) < 0 || p->routed() > 1 ||
        p->columns() == 0 || p->rows() == 0 || p->k() == 0 ||
        p->experts() == 0 || (p->routed() == 0 && p->experts() != 1)) {
      ++t.invalidPoints;
      continue;
    }
    Point point;
    point.logs[0] = std::log2(static_cast<float>(p->columns()));
    point.logs[1] = std::log2(static_cast<float>(p->rows()));
    point.logs[2] = std::log2(static_cast<float>(p->k()));
    point.logs[3] = std::log2(static_cast<float>(p->experts()));
    point.width = p->tile_width();
    t.groups[groupKey(p->format(), p->routed() != 0)].push_back(point);
    ++t.points;
  }
  t.loaded = true;
  if (logOn())
    std::fprintf(stderr,
                 "[kquant-mmq-lut] loaded %u points in %zu groups (%u "
                 "rejected), for %s\n",
                 t.points, t.groups.size(), t.invalidPoints,
                 lut->gpu_arch() ? lut->gpu_arch()->c_str() : "?");
}

} // namespace
} // namespace hipdnn_ep

// Emitted by lib/Runtime/Kernels/CMakeLists.txt (_emit_lut_registry).
extern "C" const unsigned char *const kKquantMmqLutBlobs[];
extern "C" const size_t kKquantMmqLutBlobSizes[];
extern "C" const size_t kKquantMmqLutBlobCount;

namespace hipdnn_ep {
namespace {

Table &table() {
  static const std::unique_ptr<Table> t = [] {
    auto fresh = std::make_unique<Table>();
    for (size_t i = 0; i < kKquantMmqLutBlobCount && !fresh->loaded; ++i)
      loadBuffer(*fresh, kKquantMmqLutBlobs[i], kKquantMmqLutBlobSizes[i]);
    if (!fresh->loaded && logOn())
      std::fprintf(stderr, "[kquant-mmq-lut] no table for this device; "
                           "products use the heuristic\n");
    return fresh;
  }();
  return *t;
}

void log(const char *how, const KquantMmqRequest &r,
         const KquantMmqResult &out) {
  char line[192];
  std::snprintf(line, sizeof(line),
                "[kquant-mmq-lut] %s format=%d routed=%d columns=%d rows=%d "
                "k=%d experts=%d -> %d",
                how, r.format, r.routed, r.columns, r.rows, r.k, r.experts,
                out.config.tile_width);
  if (out.source == autotune::TuneSource::Nearest) {
    const size_t used = std::strlen(line);
    std::snprintf(line + used, sizeof(line) - used, " d=%.3f", out.distance);
  }
  if (autotune::logLineFirstSeen(line))
    std::fprintf(stderr, "%s\n", line);
}

} // namespace
} // namespace hipdnn_ep

extern "C" {

void hip_kquant_mmq_autotune_resolve(const hipdnn_ep::KquantMmqRequest *req,
                                     hipdnn_ep::KquantMmqResult *out) {
  using namespace hipdnn_ep;
  const Table &t = table();
  if (t.loaded) {
    const auto group = t.groups.find(
        groupKey(static_cast<unsigned>(req->format), req->routed != 0));
    if (group != t.groups.end()) {
      const float query[4] = {
          std::log2(static_cast<float>(std::max(req->columns, 1))),
          std::log2(static_cast<float>(std::max(req->rows, 1))),
          std::log2(static_cast<float>(std::max(req->k, 1))),
          std::log2(static_cast<float>(std::max(req->experts, 1)))};
      auto distance2 = [&](const Point &p) {
        float sum = 0.0f;
        for (int i = 0; i < 4; ++i) {
          const float d = t.weights[i] * (query[i] - p.logs[i]);
          sum += d * d;
        }
        return sum;
      };
      auto usable = [&](const Point &p) { return validWidth(*req, p.width); };
      size_t chosen = 0;
      float chosenDistance2 = 0.0f;
      if (autotune::nearestUsable(group->second, distance2, usable, chosen,
                                  chosenDistance2)) {
        out->config.tile_width =
            tightenedWidth(*req, group->second[chosen].width);
        out->source = chosenDistance2 == 0.0f ? autotune::TuneSource::Exact
                                              : autotune::TuneSource::Nearest;
        out->distance = std::sqrt(chosenDistance2);
        if (logOn())
          log(autotune::tune_source_name(out->source), *req, *out);
        return;
      }
    }
  }
  out->config.tile_width = heuristicWidth(*req);
  out->source = autotune::TuneSource::Heuristic;
  out->distance = 0.0f;
  if (logOn())
    log("heuristic", *req, *out);
}

void hip_kquant_mmq_autotune_heuristic(const hipdnn_ep::KquantMmqRequest *req,
                                       hipdnn_ep::KquantMmqConfig *out) {
  out->tile_width = hipdnn_ep::heuristicWidth(*req);
}

int hip_kquant_mmq_autotune_width_valid(const hipdnn_ep::KquantMmqRequest *req,
                                        int tile_width) {
  return hipdnn_ep::validWidth(*req, tile_width) ? 1 : 0;
}

int hip_kquant_mmq_autotune_table_loaded() {
  return hipdnn_ep::table().loaded ? 1 : 0;
}

uint32_t hip_kquant_mmq_autotune_point_count() {
  return hipdnn_ep::table().points;
}

uint32_t hip_kquant_mmq_autotune_invalid_points() {
  return hipdnn_ep::table().invalidPoints;
}

} // extern "C"
