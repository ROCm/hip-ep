/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

/* Row-stride invariants of the MatMulNBits LUT lookup, on the real embedded
 * table (lut/gfx1151.fb, embedded by CMake) and the resolver that ships in
 * custom_kernels_<arch>, built GPU-free.
 *
 * Asserts properties of any well-formed table rather than its contents: every
 * prefill point is read back from the .fb, and each (M, N, K, group size,
 * zero points) is queried at the arrival pitch and arrival + 128 B. A query is
 * an Interval hit when an explicit range covers its full key; otherwise it
 * is an Exact hit exactly when the table has a point at that pitch. Both
 * sources return the geometry named by their payload record. A pad with no
 * row-stride category goes to the phase's fallback.
 */
#include "matmul_nbits_autotune.h"
#include "matmul_nbits_autotune_generated.h"
// Keep synthetic-buffer checks on the real private loader without a product
// test API.
#include "../../lib/Runtime/Kernels/hip/autotune/matmul_nbits/matmul_nbits_autotune.cpp"
#include <limits>
#include <memory>
#include <new>

#include <cstdio>
#include <map>
#include <set>
#include <tuple>

extern "C" const unsigned char *const kMatmulNbitsLutBlobs[];
extern "C" const size_t kMatmulNbitsLutBlobSizes[];

namespace mna = hipdnn_ep::matmul_nbits_autotune;
namespace fbs = hipdnn_ep::matmul_nbits_autotune::fbs;

static_assert(sizeof(fbs::MatmulNbitsShape) == 8, "shape storage width");
static_assert(sizeof(fbs::MatmulNbitsChoice) == 4, "choice storage width");

static int failures = 0;

#define CHECK(cond, ...)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL (%s:%d): ", __FILE__, __LINE__);              \
      std::fprintf(stderr, __VA_ARGS__);                                       \
      std::fprintf(stderr, "\n");                                              \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

static bool acceptAll(void *, const mna::WmmaAnswer &) { return true; }

static int groupSize(fbs::MatmulNbitsGroupSize g) {
  return 8 << static_cast<int>(g); // G16 = 1 ... G512 = 6
}

using Key = std::tuple<int, bool, int, int, int>; // gs, zp, m, n, k

static bool acceptOriginal(void *, const mna::WmmaAnswer &a) { return !a.ext; }

static void loadFixture(const fbs::MatmulNbitsAutotuneLutT &doc) {
  flatbuffers::FlatBufferBuilder b;
  fbs::FinishMatmulNbitsAutotuneLutBuffer(
      b, fbs::MatmulNbitsAutotuneLut::Pack(b, &doc));
  auto &t = mna::table();
  t.~Table();
  new (&t) mna::Table();
  mna::loadBuffer(t, b.GetBufferPointer(), b.GetSize());
}

static void intervalChecks() {
  fbs::MatmulNbitsAutotuneLutT doc;
  doc.schema_version = 4;
  doc.gpu_arch = "gfx1151";
  doc.kernel_abi = "matmul_nbits-v1";
  doc.configs.emplace_back(fbs::MatmulNbitsConfigKind::Wmma, 4, 4, 2, 2, 2, 16,
                           1, 0, 0);
  doc.configs.emplace_back(fbs::MatmulNbitsConfigKind::Wmma, 2, 2, 4, 1, 2, 64,
                           1, 0, 0);
  doc.extended_configs.emplace_back(1, 0);
  doc.points.emplace_back(
      fbs::MatmulNbitsPhase::Prefill, fbs::MatmulNbitsBits::B4,
      fbs::MatmulNbitsGroupSize::G32, fbs::MatmulNbitsZeroPoint::Symmetric,
      fbs::MatmulNbitsRowStride::Arrival, 0, 64, 512, 2560);
  doc.fallbacks.emplace_back(fbs::MatmulNbitsPhase::Prefill,
                             fbs::MatmulNbitsBits::B4, 0);
  mna::Request q;
  q.m = 64;
  q.n = 512;
  q.k = 2560;
  q.group_size = 32;
  loadFixture(doc);
  CHECK(mna::resolve(q, acceptAll, nullptr, nullptr).source ==
            mna::Source::Exact,
        "old v4 payload (omitted default) must load");
  doc.schema_version = 5;
  loadFixture(doc);
  CHECK(mna::resolve(q, acceptAll, nullptr, nullptr).source ==
            mna::Source::Exact,
        "v5 with no ranges must retain v4 exact lookup");
  doc.m_intervals.emplace_back(
      fbs::MatmulNbitsPhase::Prefill, fbs::MatmulNbitsBits::B4,
      fbs::MatmulNbitsGroupSize::G32, fbs::MatmulNbitsZeroPoint::Symmetric,
      fbs::MatmulNbitsRowStride::Arrival, 1, 60, 70, 2560, 512);
  loadFixture(doc);
  for (int m : {60, 61, 64, 70, 71}) {
    q.m = m;
    const auto a = mna::resolve(q, acceptAll, nullptr, nullptr);
    const bool in = m > 60 && m <= 70;
    CHECK(
        (a.source == mna::Source::Interval) == in && a.wmma.ext == in,
        "exclusive/inclusive endpoint or explicit exact override failed at M%d",
        m);
    if (in)
      CHECK(a.wmma.bm == 32 && a.wmma.bn == 32 && a.wmma.variant == 0,
            "interval must retain full extended geometry");
  }
  q.m = 64;
  CHECK(mna::resolve(q, acceptOriginal, nullptr, nullptr).source ==
            mna::Source::Exact,
        "illegal interval config must fall through to original exact point");
  for (int axis = 0; axis < 7; ++axis) {
    auto different = q;
    switch (axis) {
    case 0:
      different.n++;
      break;
    case 1:
      different.k += 32;
      break;
    case 2:
      different.bits = 2;
      break;
    case 3:
      different.group_size = 128;
      break;
    case 4:
      different.has_zp = true;
      break;
    case 5:
      different.b_row_bytes = 2560 / 2 + 128;
      break;
    case 6:
      different.phase = mna::Phase::DecodeDp4a;
      break;
    }
    CHECK(mna::resolve(different, acceptAll, nullptr, nullptr).source !=
              mna::Source::Interval,
          "interval crossed full-key axis %d", axis);
  }
  const auto good = doc.m_intervals[0];
  doc.m_intervals.emplace_back(
      fbs::MatmulNbitsPhase::Prefill, fbs::MatmulNbitsBits::B4,
      fbs::MatmulNbitsGroupSize::G32, fbs::MatmulNbitsZeroPoint::Symmetric,
      fbs::MatmulNbitsRowStride::Arrival, 1, 65, 80, 2560, 512);
  loadFixture(doc);
  CHECK(mna::stats().invalid_intervals == 2 && mna::stats().intervals == 0 &&
            mna::resolve(q, acceptAll, nullptr, nullptr).source ==
                mna::Source::Exact,
        "overlapping ranges must be refused without losing old exact lookup");
  doc.m_intervals.clear();
  doc.m_intervals.emplace_back(
      fbs::MatmulNbitsPhase::Prefill, fbs::MatmulNbitsBits::B4,
      fbs::MatmulNbitsGroupSize::G32, fbs::MatmulNbitsZeroPoint::Symmetric,
      fbs::MatmulNbitsRowStride::Arrival, 255, 60, 70, 2560, 512);
  loadFixture(doc);
  CHECK(mna::stats().invalid_intervals == 1 &&
            mna::resolve(q, acceptAll, nullptr, nullptr).source ==
                mna::Source::Exact,
        "dangling interval must fall through");
  doc.m_intervals = {good};
  doc.extended_configs.emplace_back(1, 1);
  loadFixture(doc);
  CHECK(mna::stats().invalid_intervals == 1 &&
            mna::resolve(q, acceptAll, nullptr, nullptr).source ==
                mna::Source::Exact,
        "duplicate extended metadata must not override an old point");
  doc.extended_configs.pop_back();
  doc.schema_version = 4;
  loadFixture(doc);
  CHECK(!mna::stats().table_loaded, "v4 must not carry version-5 ranges");
  doc.schema_version = 5;
  doc.gpu_arch = "gfx1152";
  loadFixture(doc);
  CHECK(!mna::stats().table_loaded, "wrong-arch interval table accepted");
  doc.gpu_arch = "gfx1151";
  doc.kernel_abi = "stale";
  loadFixture(doc);
  CHECK(!mna::stats().table_loaded, "wrong-ABI interval table accepted");
}

static bool acceptGemv(void *, const mna::GemvAnswer &) { return true; }

static void u2Checks() {
  fbs::MatmulNbitsAutotuneLutT doc;
  doc.schema_version = 5;
  doc.gpu_arch = "gfx1151";
  doc.kernel_abi = "matmul_nbits-v1";
  doc.configs.emplace_back(fbs::MatmulNbitsConfigKind::Gemv, 0, 0, 0, 0, 0, 0,
                           0, 64, 1);
  doc.configs.emplace_back(fbs::MatmulNbitsConfigKind::Wmma, 4, 4, 2, 2, 2, 8,
                           1, 0, 0);
  doc.configs.emplace_back(fbs::MatmulNbitsConfigKind::Gemv, 0, 0, 0, 0, 0, 0,
                           0, 128, 4);
  for (auto bits : {fbs::MatmulNbitsBits::B2, fbs::MatmulNbitsBits::B4})
    doc.points.emplace_back(
        fbs::MatmulNbitsPhase::Decode, bits, fbs::MatmulNbitsGroupSize::G32,
        fbs::MatmulNbitsZeroPoint::Asymmetric, fbs::MatmulNbitsRowStride::Any,
        bits == fbs::MatmulNbitsBits::B2 ? 0 : 2, 8, 5120, 17920);
  doc.points.emplace_back(
      fbs::MatmulNbitsPhase::Prefill, fbs::MatmulNbitsBits::B2,
      fbs::MatmulNbitsGroupSize::G32, fbs::MatmulNbitsZeroPoint::Symmetric,
      fbs::MatmulNbitsRowStride::Arrival, 1, 16, 5120, 17920);
  doc.m_intervals.emplace_back(
      fbs::MatmulNbitsPhase::Decode, fbs::MatmulNbitsBits::B2,
      fbs::MatmulNbitsGroupSize::G32, fbs::MatmulNbitsZeroPoint::Asymmetric,
      fbs::MatmulNbitsRowStride::Any, 0, 0, 1, 17920, 5120);
  loadFixture(doc);
  CHECK(mna::stats().points == 3 && mna::stats().invalid_points == 0,
        "B2/B4 fixture points rejected");
  CHECK(mna::stats().intervals == 1 && mna::stats().invalid_intervals == 0,
        "B2 fixture interval rejected");
  mna::Request q;
  q.phase = mna::Phase::Decode;
  q.bits = 2;
  q.m = 8;
  q.n = 5120;
  q.k = 17920;
  q.group_size = 32;
  q.has_zp = true;
  auto answer = mna::resolve(q, acceptAll, acceptGemv, nullptr);
  CHECK(answer.source == mna::Source::Exact && answer.gemv.threads == 64,
        "B2 M8 decode did not select its own exact geometry");
  q.bits = 4;
  answer = mna::resolve(q, acceptAll, acceptGemv, nullptr);
  CHECK(answer.source == mna::Source::Exact && answer.gemv.threads == 128,
        "B2 population changed B4 categorical lookup");
  q.bits = 2;
  q.m = 1;
  CHECK(mna::resolve(q, acceptAll, acceptGemv, nullptr).source ==
            mna::Source::Interval,
        "B2 decode interval was not queried");
  q.phase = mna::Phase::Prefill;
  q.m = 16;
  q.has_zp = false;
  answer = mna::resolve(q, acceptAll, acceptGemv, nullptr);
  CHECK(answer.source == mna::Source::Exact && answer.wmma.bm == 64,
        "B2 arrival prefill did not select WMMA geometry");
  q.has_zp = true;
  CHECK(mna::resolve(q, acceptAll, acceptGemv, nullptr).source ==
            mna::Source::None,
        "B2 zero-point category crossed to a symmetric donor");
}

// Deliberately use insertion-order shapes, independent of the Python canonical
// writer, so the reader must honor IDs rather than rely on sorted coordinates.
static fbs::MatmulNbitsAutotuneLutT
compactFixture(fbs::MatmulNbitsAutotuneLutT doc) {
  doc.schema_version = 6;
  using ShapeKey = std::tuple<int, int, int>;
  using GroupKey = std::tuple<int, int, int, int, int>;
  std::map<ShapeKey, uint16_t> shapes;
  std::map<GroupKey, size_t> groups;
  for (const auto &p : doc.points) {
    const ShapeKey shape{p.m(), p.k(), p.n()};
    auto [si, added] = shapes.emplace(shape, doc.shape_pool.size());
    if (added)
      doc.shape_pool.emplace_back(p.m(), p.k(), p.n());
    const GroupKey key{static_cast<int>(p.phase()), static_cast<int>(p.bits()),
                       static_cast<int>(p.group_size()),
                       static_cast<int>(p.zero_point()),
                       static_cast<int>(p.row_stride())};
    auto [gi, new_group] = groups.emplace(key, doc.point_groups.size());
    if (new_group) {
      auto group = std::make_unique<fbs::MatmulNbitsPointGroupT>();
      group->phase = p.phase();
      group->bits = p.bits();
      group->group_size = p.group_size();
      group->zero_point = p.zero_point();
      group->row_stride = p.row_stride();
      doc.point_groups.push_back(std::move(group));
    }
    doc.point_groups[gi->second]->choices.emplace_back(si->second, p.config());
  }
  doc.points.clear();
  return doc;
}

static bool sameAnswer(const mna::Result &a, const mna::Result &b) {
  return a.source == b.source && a.distance == b.distance &&
         a.wmma.bm == b.wmma.bm && a.wmma.bn == b.wmma.bn &&
         a.wmma.swizzle_n == b.wmma.swizzle_n && a.wmma.wt_m == b.wmma.wt_m &&
         a.wmma.wt_n == b.wmma.wt_n && a.wmma.bk == b.wmma.bk &&
         a.wmma.fused == b.wmma.fused && a.wmma.ext == b.wmma.ext &&
         a.wmma.variant == b.wmma.variant && a.gemv.threads == b.gemv.threads &&
         a.gemv.tile_n == b.gemv.tile_n;
}

static void compactChecks() {
  fbs::MatmulNbitsAutotuneLutT old;
  old.schema_version = 5;
  old.kernel_abi = "matmul_nbits-v1";
  old.configs.resize(
      256, fbs::MatmulNbitsTuneConfig(fbs::MatmulNbitsConfigKind::Gemv, 0, 0, 0,
                                      0, 0, 0, 0, 64, 1));
  old.configs[255] = fbs::MatmulNbitsTuneConfig(
      fbs::MatmulNbitsConfigKind::Gemv, 0, 0, 0, 0, 0, 0, 0, 128, 2);
  for (auto gs :
       {fbs::MatmulNbitsGroupSize::G16, fbs::MatmulNbitsGroupSize::G32,
        fbs::MatmulNbitsGroupSize::G64, fbs::MatmulNbitsGroupSize::G128,
        fbs::MatmulNbitsGroupSize::G256, fbs::MatmulNbitsGroupSize::G512})
    for (auto bits : {fbs::MatmulNbitsBits::B2, fbs::MatmulNbitsBits::B3,
                      fbs::MatmulNbitsBits::B4, fbs::MatmulNbitsBits::B8})
      for (auto zp : {fbs::MatmulNbitsZeroPoint::Symmetric,
                      fbs::MatmulNbitsZeroPoint::Asymmetric}) {
        // Descending M and conflicting answers make M2 an exact log-space tie.
        old.points.emplace_back(fbs::MatmulNbitsPhase::Decode, bits, gs, zp,
                                fbs::MatmulNbitsRowStride::Any, 255, 4, 512,
                                256);
        old.points.emplace_back(fbs::MatmulNbitsPhase::Decode, bits, gs, zp,
                                fbs::MatmulNbitsRowStride::Any, 0, 1, 512, 256);
      }
  old.fallbacks.emplace_back(fbs::MatmulNbitsPhase::DecodeDp4a,
                             fbs::MatmulNbitsBits::B2, 0);
  old.m_intervals.emplace_back(
      fbs::MatmulNbitsPhase::Decode, fbs::MatmulNbitsBits::B2,
      fbs::MatmulNbitsGroupSize::G64, fbs::MatmulNbitsZeroPoint::Symmetric,
      fbs::MatmulNbitsRowStride::Any, 0, 1, 3, 256, 512);
  std::vector<mna::Request> queries;
  for (int gs : {16, 32, 64, 128, 256, 512, 1024})
    for (int bits : {2, 3, 4, 8})
      for (bool zp : {false, true})
        for (auto phase : {mna::Phase::Decode, mna::Phase::DecodeDp4a})
          for (int m : {1, 2, 3, 4, 5}) {
            mna::Request q;
            q.phase = phase;
            q.bits = bits;
            q.group_size = gs;
            q.has_zp = zp;
            q.m = m;
            q.n = 512;
            q.k = 256;
            queries.push_back(q);
          }
  loadFixture(old);
  std::vector<mna::Result> expected;
  for (const auto &q : queries)
    expected.push_back(mna::resolve(q, acceptAll, acceptGemv, nullptr));
  const auto compact = compactFixture(old);
  loadFixture(compact);
  CHECK(mna::stats().points == old.points.size() &&
            mna::stats().invalid_points == 0,
        "v6 logical counts changed");
  for (size_t i = 0; i < queries.size(); ++i)
    CHECK(sameAnswer(expected[i],
                     mna::resolve(queries[i], acceptAll, acceptGemv, nullptr)),
          "v5/v6 answer mismatch at query %zu", i);
  CHECK(expected[1].gemv.threads == 128, "tie must preserve first point");
  auto bad = compact;
  bad.point_groups[0]->choices[0] = fbs::MatmulNbitsChoice(65535, 0);
  loadFixture(bad);
  CHECK(mna::stats().invalid_points == 1, "dangling shape ID not rejected");
  bad = compact;
  bad.configs.resize(1);
  loadFixture(bad);
  CHECK(mna::stats().invalid_points == old.points.size() / 2,
        "dangling config IDs not rejected");
  bad = compact;
  bad.shape_pool[0] = fbs::MatmulNbitsShape(0, 256, 512);
  loadFixture(bad);
  CHECK(mna::stats().invalid_points == old.points.size() / 2,
        "zero dimensions not rejected");
  bad = compact;
  bad.point_groups[0]->bits = static_cast<fbs::MatmulNbitsBits>(255);
  loadFixture(bad);
  CHECK(mna::stats().invalid_points == 2, "invalid enum not rejected");
  bad = compact;
  bad.points = old.points;
  loadFixture(bad);
  CHECK(!mna::stats().table_loaded, "mixed v6/legacy storage accepted");
  bad = compact;
  bad.schema_version = 5;
  loadFixture(bad);
  CHECK(!mna::stats().table_loaded, "compact storage relabeled v5 accepted");
  bad = compact;
  bad.point_groups.clear();
  loadFixture(bad);
  CHECK(!mna::stats().table_loaded, "missing groups accepted");
  bad = compact;
  bad.point_groups[0]->choices.clear();
  loadFixture(bad);
  CHECK(!mna::stats().table_loaded, "missing choices accepted");
  bad = compact;
  bad.point_groups.push_back(
      std::make_unique<fbs::MatmulNbitsPointGroupT>(*bad.point_groups[0]));
  loadFixture(bad);
  CHECK(!mna::stats().table_loaded, "duplicate groups accepted");
  bad = compact;
  bad.shape_pool.resize(65536, fbs::MatmulNbitsShape(1, 256, 512));
  bad.point_groups[0]->choices[0] = fbs::MatmulNbitsChoice(65535, 255);
  loadFixture(bad);
  CHECK(mna::stats().table_loaded && mna::stats().invalid_points == 0,
        "last uint16 shape ID must be valid");
  bad.shape_pool.emplace_back(1, 256, 512);
  loadFixture(bad);
  CHECK(!mna::stats().table_loaded, "shape capacity overflow accepted");
  // Invalid enum values must not alias a valid fallback packed key.
  for (int version : {4, 5, 6}) {
    for (bool bad_phase : {false, true}) {
      bad = version == 6 ? compact : old;
      bad.schema_version = version;
      if (version == 4)
        bad.m_intervals.clear(); // v4 has no interval field
      bad.fallbacks.clear();
      bad.fallbacks.emplace_back(
          static_cast<fbs::MatmulNbitsPhase>(bad_phase ? 7 : 3),
          static_cast<fbs::MatmulNbitsBits>(bad_phase ? 4 : 12), 255);
      loadFixture(bad);
      mna::Request q;
      q.phase = mna::Phase::DecodeDp4a;
      q.bits = 2;
      q.m = 1;
      q.n = 512;
      q.k = 256;
      q.group_size = 32;
      CHECK(mna::stats().table_loaded &&
                mna::resolve(q, acceptAll, acceptGemv, nullptr).source ==
                    mna::Source::None,
            "malformed fallback enum aliased a valid key in v%d", version);
    }
  }
  // Explicit empty vectors are valid storage and may carry a fallback; absent
  // vectors above are malformed. Object-API Pack omits empty vectors, so build
  // this wire fixture with the generated direct API.
  flatbuffers::FlatBufferBuilder builder;
  const auto shapes =
      builder.CreateVectorOfStructs(std::vector<fbs::MatmulNbitsShape>{});
  const auto groups = builder.CreateVector(
      std::vector<flatbuffers::Offset<fbs::MatmulNbitsPointGroup>>{});
  const auto configs = builder.CreateVectorOfStructs(old.configs);
  const auto fallbacks = builder.CreateVectorOfStructs(old.fallbacks);
  const auto abi = builder.CreateString("matmul_nbits-v1");
  fbs::MatmulNbitsAutotuneLutBuilder root(builder);
  root.add_schema_version(6);
  root.add_kernel_abi(abi);
  root.add_configs(configs);
  root.add_fallbacks(fallbacks);
  root.add_shape_pool(shapes);
  root.add_point_groups(groups);
  fbs::FinishMatmulNbitsAutotuneLutBuffer(builder, root.Finish());
  mna::Table empty_points;
  mna::loadBuffer(empty_points, builder.GetBufferPointer(), builder.GetSize());
  CHECK(empty_points.loaded && empty_points.points == 0 &&
            empty_points.fallbacks.size() == 1,
        "explicit empty compact table lost fallback storage");
  bad = compact;
  bad.configs.emplace_back(old.configs[0]);
  loadFixture(bad);
  CHECK(!mna::stats().table_loaded, "config capacity overflow accepted");
  bad = compact;
  bad.schema_version = 7;
  loadFixture(bad);
  CHECK(!mna::stats().table_loaded, "unknown schema version accepted");
  // No table and corrupt wire bytes must never be dereferenced by the visitor.
  mna::Table empty;
  mna::loadBuffer(empty, nullptr, 0);
  CHECK(!empty.loaded, "null storage accepted");
  unsigned char corrupt[8] = {};
  mna::loadBuffer(empty, corrupt, sizeof(corrupt));
  CHECK(!empty.loaded, "invalid wire buffer accepted");
}

static bool acceptB8Gemv(void *, const mna::GemvAnswer &) { return true; }

static void b8ScopeChecks() {
  fbs::MatmulNbitsAutotuneLutT doc;
  doc.schema_version = 5;
  doc.gpu_arch = "gfx1151";
  doc.kernel_abi = "matmul_nbits-v1";
  doc.configs.emplace_back(fbs::MatmulNbitsConfigKind::Wmma, 4, 4, 2, 2, 2, 16,
                           1, 0, 0);
  doc.configs.emplace_back(fbs::MatmulNbitsConfigKind::Gemv, 0, 0, 0, 0, 0, 0,
                           0, 64, 4);
  doc.points.emplace_back(
      fbs::MatmulNbitsPhase::Prefill, fbs::MatmulNbitsBits::B4,
      fbs::MatmulNbitsGroupSize::G32, fbs::MatmulNbitsZeroPoint::Symmetric,
      fbs::MatmulNbitsRowStride::Arrival, 0, 64, 512, 2560);
  doc.m_intervals.emplace_back(
      fbs::MatmulNbitsPhase::Prefill, fbs::MatmulNbitsBits::B8,
      fbs::MatmulNbitsGroupSize::G32, fbs::MatmulNbitsZeroPoint::Symmetric,
      fbs::MatmulNbitsRowStride::Arrival, 0, 16, 17, 8192, 260);
  doc.m_intervals.emplace_back(
      fbs::MatmulNbitsPhase::Decode, fbs::MatmulNbitsBits::B8,
      fbs::MatmulNbitsGroupSize::G32, fbs::MatmulNbitsZeroPoint::Symmetric,
      fbs::MatmulNbitsRowStride::Any, 1, 0, 1, 8192, 260);
  loadFixture(doc);
  mna::Request q;
  q.bits = 8;
  q.m = 17;
  q.n = 260;
  q.k = 8192;
  q.group_size = 32;
  CHECK(mna::resolve(q, acceptAll, acceptB8Gemv, nullptr).source ==
            mna::Source::Interval,
        "B8 prefill must resolve its measured literal shape");
  for (int axis = 0; axis < 7; ++axis) {
    auto other = q;
    switch (axis) {
    case 0:
      ++other.m;
      break;
    case 1:
      ++other.n;
      break;
    case 2:
      other.k += 32;
      break;
    case 3:
      other.group_size = 64;
      break;
    case 4:
      other.has_zp = true;
      break;
    case 5:
      other.b_row_bytes = 8192 + 128;
      break;
    case 6:
      other.phase = mna::Phase::DecodeDp4a;
      break;
    }
    CHECK(mna::resolve(other, acceptAll, acceptB8Gemv, nullptr).source ==
              mna::Source::None,
          "model-scoped B8 entry must not extrapolate along axis %d", axis);
  }
  q.phase = mna::Phase::Decode;
  q.m = 1;
  const auto decode = mna::resolve(q, nullptr, acceptB8Gemv, nullptr);
  CHECK(decode.source == mna::Source::Interval && decode.gemv.threads == 64 &&
            decode.gemv.tile_n == 4,
        "B8 decode must use its own measured GEMV geometry");
  q.bits = 4;
  q.phase = mna::Phase::Prefill;
  q.m = 64;
  q.n = 512;
  q.k = 2560;
  CHECK(mna::resolve(q, acceptAll, nullptr, nullptr).source ==
            mna::Source::Exact,
        "B8 intervals must preserve the existing B4 lookup");
  CHECK(mna::stats().invalid_intervals == 0,
        "B8 prefill and decode keys must remain independent");
}

int main() {
  const auto *lut = fbs::GetMatmulNbitsAutotuneLut(kMatmulNbitsLutBlobs[0]);
  std::map<int, int> ext_variant; // configs index -> variant
  if (lut->extended_configs())
    for (const auto *e : *lut->extended_configs())
      ext_variant[e->config()] = e->variant();

  const auto geometry = [&](int index) {
    const auto *c = lut->configs()->Get(index);
    mna::WmmaAnswer a;
    a.bm = c->bm16() * 16;
    a.bn = c->bn16() * 16;
    a.swizzle_n = c->swizzle();
    a.wt_m = c->wt_m();
    a.wt_n = c->wt_n();
    a.bk = c->bk();
    a.fused = c->fused() != 0;
    const auto ev = ext_variant.find(index);
    a.ext = ev != ext_variant.end();
    a.variant = a.ext ? ev->second : 0;
    return a;
  };

  // Prefill points by stride, with the geometry each one names.
  std::map<std::pair<Key, fbs::MatmulNbitsRowStride>, mna::WmmaAnswer> rows;
  std::set<Key> keys;
  CHECK(mna::detail::validPointStorage(*lut), "invalid point storage");
  mna::detail::forEachPoint(*lut, [&](const fbs::MatmulNbitsTunePoint &value) {
    const auto *p = &value;
    if (p->phase() != fbs::MatmulNbitsPhase::Prefill ||
        p->bits() != fbs::MatmulNbitsBits::B4)
      return;
    const Key key{groupSize(p->group_size()),
                  p->zero_point() == fbs::MatmulNbitsZeroPoint::Asymmetric,
                  p->m(), static_cast<int>(p->n()), p->k()};
    rows[{key, p->row_stride()}] = geometry(p->config());
    keys.insert(key);
  });
  CHECK(!keys.empty(), "no prefill points in the embedded table");

  const std::pair<int, fbs::MatmulNbitsRowStride> pads[] = {
      {0, fbs::MatmulNbitsRowStride::Arrival},
      {128, fbs::MatmulNbitsRowStride::Padded}};
  int exact = 0, interval_hits = 0;
  for (const Key &key : keys) {
    const auto [gs, zp, m, n, k] = key;
    mna::Request req;
    req.phase = mna::Phase::Prefill;
    req.bits = 4;
    req.m = m;
    req.n = n;
    req.k = k;
    req.group_size = gs;
    req.has_zp = zp;
    const int arrival = (k + gs - 1) / gs * (gs / 2);
    for (const auto &[pad, stride] : pads) {
      req.b_row_bytes = pad ? arrival + pad : 0;
      const mna::Result r = mna::resolve(req, acceptAll, nullptr, nullptr);
      const auto row = rows.find({key, stride});
      const fbs::MatmulNbitsMInterval *interval = nullptr;
      if (lut->m_intervals()) {
        for (const auto *candidate : *lut->m_intervals()) {
          if (candidate->phase() != fbs::MatmulNbitsPhase::Prefill ||
              candidate->bits() != fbs::MatmulNbitsBits::B4 ||
              groupSize(candidate->group_size()) != gs ||
              (candidate->zero_point() ==
               fbs::MatmulNbitsZeroPoint::Asymmetric) != zp ||
              candidate->row_stride() != stride ||
              candidate->n() != static_cast<uint32_t>(n) ||
              candidate->k() != k || m <= candidate->m_lo() ||
              m > candidate->m_hi())
            continue;
          CHECK(!interval,
                "overlapping embedded intervals at M=%d N=%d K=%d gs=%d pad=%d",
                m, n, k, gs, pad);
          interval = candidate;
        }
      }
      const bool want_exact = row != rows.end();
      CHECK(interval ? r.source == mna::Source::Interval
                     : (r.source == mna::Source::Exact) == want_exact,
            "M=%d N=%d K=%d gs=%d zp=%d pad=%d: source %d, table %s a point "
            "at this pitch",
            m, n, k, gs, zp, pad, static_cast<int>(r.source),
            want_exact ? "has" : "has no");
      if (interval || (want_exact && r.source == mna::Source::Exact)) {
        const mna::WmmaAnswer w =
            interval ? geometry(interval->config()) : row->second;
        CHECK(r.wmma.bm == w.bm && r.wmma.bn == w.bn &&
                  r.wmma.swizzle_n == w.swizzle_n && r.wmma.wt_m == w.wt_m &&
                  r.wmma.wt_n == w.wt_n && r.wmma.bk == w.bk &&
                  r.wmma.fused == w.fused && r.wmma.ext == w.ext &&
                  r.wmma.variant == w.variant,
              "M=%d N=%d K=%d gs=%d pad=%d: answer differs from the payload "
              "record",
              m, n, k, gs, pad);
        if (interval)
          ++interval_hits;
        else
          ++exact;
      }
    }
    // A pad with no row-stride category may only reach the fallback.
    for (const int pad : {192, 256}) {
      req.b_row_bytes = arrival + pad;
      const mna::Result r = mna::resolve(req, acceptAll, nullptr, nullptr);
      CHECK(r.source == mna::Source::Fallback,
            "M=%d N=%d K=%d gs=%d pad=%d: source %d, expected Fallback", m, n,
            k, gs, pad, static_cast<int>(r.source));
    }
  }

  const mna::Stats s = mna::stats();
  CHECK(s.table_loaded, "table not loaded");
  CHECK(s.invalid_points == 0, "%u invalid points", s.invalid_points);
  CHECK(s.invalid_intervals == 0, "%u invalid intervals", s.invalid_intervals);
  std::printf("%zu prefill shapes x 2 pitches, %d exact hits, %d interval "
              "hits, %d failure(s)\n",
              keys.size(), exact, interval_hits, failures);
#ifdef _WIN32
  SetEnvironmentVariableA("HIPDNN_EP_MATMUL_NBITS_ARCH", "gfx1151");
#else
  setenv("HIPDNN_EP_MATMUL_NBITS_ARCH", "gfx1151", 1);
#endif
  intervalChecks();
  std::printf("interval/compatibility checks: %d failure(s)\n", failures);
  u2Checks();
  std::printf("B2 lookup/isolation checks: %d failure(s)\n", failures);
  b8ScopeChecks();
  std::printf("B8 model-scope checks: %d failure(s)\n", failures);
  compactChecks();
  std::printf("v6 storage/equivalence checks: %d failure(s)\n", failures);
  return failures ? 1 : 0;
}
