/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// K-quant MMVQ's offline autotune resolver: host code in the per-arch
// custom_kernels_<arch> library with its embedded table, as
// kquant_mmq_autotune.cpp. The lookup:
//
//   1. kind and format -- matched exactly: each is its own kernel
//      instantiation.
//   2. the nearest point in weighted log2 space over rows, k and routes.
//      Distance 0 is an Exact hit.
//
// A point whose config does not run the product (lanes wider than a wave,
// threads no whole number of waves) is skipped for the next-nearest. No
// usable point, or no table, leaves the product to the compiled-in
// heuristic. Resolves are cached per product: a decode step runs hundreds.

#include "kquant_mmvq_autotune.h"

#include "../common/nearest_lut.h"
#include "kquant_mmvq_autotune_generated.h"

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

namespace fbs = hipdnn_ep::kquant_mmvq_autotune::fbs;

constexpr uint32_t kSchemaVersion = 1;
// Bump with a change to the MMVQ kernels that invalidates measured winners.
constexpr const char kKernelAbi[] = "kquant-mmvq-v1";
constexpr const char kLogVariable[] = "HIPDNN_KQUANT_MMVQ_LUT_LOG";
constexpr const char kGpuFreeArchVariable[] = "HIPDNN_EP_KQUANT_MMVQ_ARCH";
constexpr int kQ8GroupValues = 32;

bool logOn() {
  static const bool on = autotune::envEnabled(kLogVariable);
  return on;
}

bool routedKind(int kind) {
  return kind == kKquantMmvqRouted || kind == kKquantMmvqRoutedGlu ||
         kind == kKquantMmvqRoutedSum;
}

// The lane groups a product runs in besides a wave: 8 or 16 lanes, and for a
// routed product's row of few Q8_1 groups also 2 or 4.
bool instantiatedLanes(int kind, int lanes) {
  return lanes == 0 || lanes == 8 || lanes == 16 ||
         (routedKind(kind) && (lanes == 2 || lanes == 4));
}

bool validConfig(const KquantMmvqRequest &request,
                 const KquantMmvqConfig &config) {
  const int wave = request.wave_size;
  if (wave <= 0 || !instantiatedLanes(request.kind, config.lanes) ||
      (config.lanes != 0 && config.lanes >= wave))
    return false;
  // A routed row's lanes split its Q8_1 groups: a group of more than twice
  // as many lanes idles over half of them on every row, whatever a point
  // measured for longer rows.
  const int64_t groups = request.k / kQ8GroupValues;
  if (routedKind(request.kind) &&
      (config.lanes ? config.lanes : wave) > 2 * groups)
    return false;
  return config.threads >= wave && config.threads <= 1024 &&
         config.threads % wave == 0;
}

KquantMmvqConfig heuristicConfig(const KquantMmvqRequest &request) {
  KquantMmvqConfig config{0, request.default_threads};
  if (!routedKind(request.kind))
    return config;
  // As the routed kernels split a row: the whole wave for two waves' groups
  // or more, else the lanes that leave the fewest slots idle, the wider on a
  // tie.
  const int64_t groups = request.k / kQ8GroupValues;
  const int wave = request.wave_size;
  if (groups >= 2 * wave)
    return config;
  const auto slots = [groups](int64_t lanes) {
    return (groups + lanes - 1) / lanes * lanes;
  };
  int64_t bestSlots = slots(wave);
  for (const int lanes : {16, 8, 4, 2}) {
    if (lanes < wave && slots(lanes) < bestSlots) {
      config.lanes = lanes;
      bestSlots = slots(lanes);
    }
  }
  return config;
}

// A measured point, its logs taken once at load.
struct Point {
  float logs[3]; // rows, k, routes
  KquantMmvqConfig config;
};

struct Table {
  // (kind, format) -> its points.
  std::unordered_map<uint32_t, std::vector<Point>> groups;
  float weights[3] = {1.0f, 1.0f, 1.0f};
  bool loaded = false;
  uint32_t points = 0;
  uint32_t invalidPoints = 0;
};

uint32_t groupKey(unsigned kind, unsigned format) {
  return format | (kind << 8);
}

bool compatible(const fbs::KquantMmvqAutotuneLut *lut) {
  if (lut->schema_version() != kSchemaVersion) {
    if (logOn())
      std::fprintf(stderr,
                   "[kquant-mmvq-lut] schema %u != %u, ignoring table\n",
                   lut->schema_version(), kSchemaVersion);
    return false;
  }
  if (!lut->kernel_abi() || lut->kernel_abi()->str() != kKernelAbi) {
    if (logOn())
      std::fprintf(stderr,
                   "[kquant-mmvq-lut] kernel_abi mismatch, ignoring table\n");
    return false;
  }
  if (lut->gpu_arch() && !lut->gpu_arch()->str().empty()) {
    const std::string actual = autotune::currentGpuArch(kGpuFreeArchVariable);
    if (actual != lut->gpu_arch()->str()) {
      if (logOn())
        std::fprintf(stderr,
                     "[kquant-mmvq-lut] arch \"%s\" != device \"%s\", "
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
  if (!fbs::VerifyKquantMmvqAutotuneLutBuffer(verifier)) {
    if (logOn())
      std::fprintf(stderr, "[kquant-mmvq-lut] buffer failed verification\n");
    return;
  }
  const fbs::KquantMmvqAutotuneLut *lut = fbs::GetKquantMmvqAutotuneLut(data);
  if (!lut || !lut->points() || !compatible(lut))
    return;
  const float weights[3] = {lut->weight_rows(), lut->weight_k(),
                            lut->weight_routes()};
  for (const float w : weights) {
    if (!(w > 0.0f)) {
      if (logOn())
        std::fprintf(stderr, "[kquant-mmvq-lut] non-positive weight\n");
      return;
    }
  }
  std::copy(std::begin(weights), std::end(weights), t.weights);
  for (const fbs::KquantMmvqTunePoint *p : *lut->points()) {
    if (p->kind() > kKquantMmvqRoutedSum ||
        !instantiatedLanes(p->kind(), p->lanes()) ||
        p->threads() == 0 || p->threads() > 1024 || p->routes() == 0 ||
        p->rows() == 0 || p->k() == 0 ||
        (!routedKind(p->kind()) && p->routes() != 1)) {
      ++t.invalidPoints;
      continue;
    }
    Point point;
    point.logs[0] = std::log2(static_cast<float>(p->rows()));
    point.logs[1] = std::log2(static_cast<float>(p->k()));
    point.logs[2] = std::log2(static_cast<float>(p->routes()));
    point.config = {p->lanes(), p->threads()};
    t.groups[groupKey(p->kind(), p->format())].push_back(point);
    ++t.points;
  }
  t.loaded = true;
  if (logOn())
    std::fprintf(stderr,
                 "[kquant-mmvq-lut] loaded %u points in %zu groups (%u "
                 "rejected), for %s\n",
                 t.points, t.groups.size(), t.invalidPoints,
                 lut->gpu_arch() ? lut->gpu_arch()->c_str() : "?");
}

} // namespace
} // namespace hipdnn_ep

// Emitted by lib/Runtime/Kernels/CMakeLists.txt (_emit_lut_registry).
extern "C" const unsigned char *const kKquantMmvqLutBlobs[];
extern "C" const size_t kKquantMmvqLutBlobSizes[];
extern "C" const size_t kKquantMmvqLutBlobCount;

namespace hipdnn_ep {
namespace {

Table &table() {
  static const std::unique_ptr<Table> t = [] {
    auto fresh = std::make_unique<Table>();
    for (size_t i = 0; i < kKquantMmvqLutBlobCount && !fresh->loaded; ++i)
      loadBuffer(*fresh, kKquantMmvqLutBlobs[i], kKquantMmvqLutBlobSizes[i]);
    if (!fresh->loaded && logOn())
      std::fprintf(stderr, "[kquant-mmvq-lut] no table for this device; "
                           "products use the heuristic\n");
    return fresh;
  }();
  return *t;
}

// The sweep's forced config (hip_kquant_mmvq_autotune_force).
KquantMmvqConfig forced{-1, 0};

void log(const char *how, const KquantMmvqRequest &r,
         const KquantMmvqResult &out) {
  char line[192];
  std::snprintf(line, sizeof(line),
                "[kquant-mmvq-lut] %s kind=%d format=%d rows=%d k=%d "
                "routes=%d -> lanes=%d threads=%d",
                how, r.kind, r.format, r.rows, r.k, r.routes,
                out.config.lanes, out.config.threads);
  if (out.source == autotune::TuneSource::Nearest) {
    const size_t used = std::strlen(line);
    std::snprintf(line + used, sizeof(line) - used, " d=%.3f", out.distance);
  }
  if (autotune::logLineFirstSeen(line))
    std::fprintf(stderr, "%s\n", line);
}

void resolve(const KquantMmvqRequest &req, KquantMmvqResult &out) {
  const Table &t = table();
  if (t.loaded) {
    const auto group = t.groups.find(groupKey(
        static_cast<unsigned>(req.kind), static_cast<unsigned>(req.format)));
    if (group != t.groups.end()) {
      const float query[3] = {
          std::log2(static_cast<float>(std::max(req.rows, 1))),
          std::log2(static_cast<float>(std::max(req.k, 1))),
          std::log2(static_cast<float>(std::max(req.routes, 1)))};
      auto distance2 = [&](const Point &p) {
        float sum = 0.0f;
        for (int i = 0; i < 3; ++i) {
          const float d = t.weights[i] * (query[i] - p.logs[i]);
          sum += d * d;
        }
        return sum;
      };
      auto usable = [&](const Point &p) { return validConfig(req, p.config); };
      size_t chosen = 0;
      float chosenDistance2 = 0.0f;
      if (autotune::nearestUsable(group->second, distance2, usable, chosen,
                                  chosenDistance2)) {
        out.config = group->second[chosen].config;
        out.source = chosenDistance2 == 0.0f ? autotune::TuneSource::Exact
                                             : autotune::TuneSource::Nearest;
        out.distance = std::sqrt(chosenDistance2);
        if (logOn())
          log(autotune::tune_source_name(out.source), req, out);
        return;
      }
    }
  }
  out.config = heuristicConfig(req);
  out.source = autotune::TuneSource::Heuristic;
  out.distance = 0.0f;
  if (logOn())
    log("heuristic", req, out);
}

} // namespace
} // namespace hipdnn_ep

extern "C" {

void hip_kquant_mmvq_autotune_resolve(const hipdnn_ep::KquantMmvqRequest *req,
                                      hipdnn_ep::KquantMmvqResult *out) {
  using namespace hipdnn_ep;
  if (forced.lanes >= 0 && validConfig(*req, forced)) {
    out->config = forced;
    out->source = autotune::TuneSource::Exact;
    out->distance = 0.0f;
    return;
  }
  // Per thread, so a resolve takes no lock: the products of a model are few.
  struct Key {
    KquantMmvqRequest r;
    bool operator==(const Key &o) const {
      return std::memcmp(&r, &o.r, sizeof(r)) == 0;
    }
  };
  struct Hash {
    size_t operator()(const Key &key) const {
      size_t h = 0;
      for (const int v : {key.r.kind, key.r.format, key.r.rows, key.r.k,
                          key.r.routes, key.r.wave_size,
                          key.r.default_threads})
        h = h * 1000003u ^ static_cast<size_t>(v);
      return h;
    }
  };
  thread_local std::unordered_map<Key, KquantMmvqResult, Hash> cache;
  const auto hit = cache.find(Key{*req});
  if (hit != cache.end()) {
    *out = hit->second;
    return;
  }
  resolve(*req, *out);
  cache.emplace(Key{*req}, *out);
}

void hip_kquant_mmvq_autotune_heuristic(const hipdnn_ep::KquantMmvqRequest *req,
                                        hipdnn_ep::KquantMmvqConfig *out) {
  *out = hipdnn_ep::heuristicConfig(*req);
}

int hip_kquant_mmvq_autotune_config_valid(
    const hipdnn_ep::KquantMmvqRequest *req,
    const hipdnn_ep::KquantMmvqConfig *config) {
  return hipdnn_ep::validConfig(*req, *config) ? 1 : 0;
}

void hip_kquant_mmvq_autotune_force(const hipdnn_ep::KquantMmvqConfig *config) {
  hipdnn_ep::forced =
      config ? *config : hipdnn_ep::KquantMmvqConfig{-1, 0};
}

int hip_kquant_mmvq_autotune_table_loaded() {
  return hipdnn_ep::table().loaded ? 1 : 0;
}

uint32_t hip_kquant_mmvq_autotune_point_count() {
  return hipdnn_ep::table().points;
}

uint32_t hip_kquant_mmvq_autotune_invalid_points() {
  return hipdnn_ep::table().invalidPoints;
}

} // extern "C"
