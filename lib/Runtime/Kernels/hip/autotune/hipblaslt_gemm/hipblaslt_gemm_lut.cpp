/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Resolver of wrap_gemm's offline hipBLASLt LUT (README.md). Every embedded
// lut/<arch>.fb is verified and kept; a query picks the table that fits the
// caller's GPU and hipBLASLt build. A gfx*-generic DLL embeds every family
// member's table, so unlike the GQA tables more than one may load.

#include "hipblaslt_gemm_lut.h"

#include "hipblaslt_gemm_lut_generated.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

// Emitted by lib/Runtime/Kernels/CMakeLists.txt (_emit_lut_registry): one blob
// per family-member arch whose lut/<arch>.fb exists, none for an unmeasured
// build.
extern "C" const unsigned char *const kHipblasltGemmLutBlobs[];
extern "C" const size_t kHipblasltGemmLutBlobSizes[];
extern "C" const size_t kHipblasltGemmLutBlobCount;

namespace hipdnn_ep {
namespace {

namespace fbs = hipblaslt_gemm_lut::fbs;

constexpr uint32_t kSchemaVersion = 1;

struct Key {
  int64_t m, n, k;
  int32_t trans_a, trans_b, type_code, bias;
  bool operator==(const Key &o) const {
    return m == o.m && n == o.n && k == o.k && trans_a == o.trans_a &&
           trans_b == o.trans_b && type_code == o.type_code && bias == o.bias;
  }
};

struct KeyHash {
  size_t operator()(const Key &key) const {
    uint64_t h = 1469598103934665603ULL;
    for (int64_t v :
         {key.m, key.n, key.k, int64_t(key.trans_a), int64_t(key.trans_b),
          int64_t(key.type_code), int64_t(key.bias)})
      h = (h ^ uint64_t(v)) * 1099511628211ULL;
    return size_t(h);
  }
};

struct Table {
  HipblasltGemmLutInfo info{};
  std::vector<HipblasltGemmLutRow> rows;
  std::unordered_map<Key, size_t, KeyHash> index;
};

void copyString(char *dst, size_t cap, const flatbuffers::String *src) {
  const size_t n = src ? std::min<size_t>(src->size(), cap - 1) : 0;
  if (n)
    std::memcpy(dst, src->c_str(), n);
  dst[n] = '\0';
}

// A verified table with a known schema, an arch and a stamp, and rows that
// are well-formed and unique per key; anything else is dropped whole, so a
// bad table never answers.
bool load(Table &t, const unsigned char *data, size_t size) {
  if (!data || !size)
    return false;
  flatbuffers::Verifier verifier(data, size);
  if (!fbs::VerifyGemmLutBuffer(verifier))
    return false;
  const fbs::GemmLut *lut = fbs::GetGemmLut(data);
  if (lut->schema_version() != kSchemaVersion || !lut->gpu_arch() ||
      !lut->gpu_arch()->size() || !lut->hipblaslt_revision() ||
      !lut->hipblaslt_revision()->size() || lut->hipblaslt_version() <= 0 ||
      lut->cu_count() < 0 || !lut->rows())
    return false;
  copyString(t.info.gpu_arch, sizeof(t.info.gpu_arch), lut->gpu_arch());
  copyString(t.info.hipblaslt_revision, sizeof(t.info.hipblaslt_revision),
             lut->hipblaslt_revision());
  t.info.cu_count = lut->cu_count();
  t.info.hipblaslt_version = lut->hipblaslt_version();
  for (const fbs::GemmRow *r : *lut->rows()) {
    HipblasltGemmLutRow row{r->m(),
                            r->n(),
                            r->k(),
                            r->trans_a() ? 1 : 0,
                            r->trans_b() ? 1 : 0,
                            int32_t(r->type()),
                            r->bias() ? 1 : 0,
                            r->solution(),
                            r->kernel_hash()};
    const Key key{row.m,       row.n,         row.k,   row.trans_a,
                  row.trans_b, row.type_code, row.bias};
    if (row.m <= 0 || row.n <= 0 || row.k <= 0 || row.solution < 0 ||
        row.type_code < 0 || row.type_code > 3 ||
        !t.index.emplace(key, t.rows.size()).second)
      return false;
    t.rows.push_back(row);
  }
  t.info.rows = uint32_t(t.rows.size());
  return true;
}

const std::vector<Table> &tables() {
  static const std::unique_ptr<std::vector<Table>> all = [] {
    auto loaded = std::make_unique<std::vector<Table>>();
    for (size_t i = 0; i < kHipblasltGemmLutBlobCount; ++i) {
      Table t;
      if (load(t, kHipblasltGemmLutBlobs[i], kHipblasltGemmLutBlobSizes[i]))
        loaded->push_back(std::move(t));
      else
        fprintf(stderr,
                "[GEMM_LUT] embedded table %zu (%zu bytes) is malformed; "
                "ignored\n",
                i, kHipblasltGemmLutBlobSizes[i]);
    }
    return loaded;
  }();
  return *all;
}

bool fitsGpu(const HipblasltGemmLutInfo &info, const char *arch, int cu) {
  return std::strcmp(info.gpu_arch, arch) == 0 &&
         (info.cu_count == 0 || info.cu_count == cu);
}

bool valid(int table) { return table >= 0 && size_t(table) < tables().size(); }

} // namespace
} // namespace hipdnn_ep

using hipdnn_ep::tables;

extern "C" {

int hip_hipblaslt_gemm_lut_select(const char *gpu_arch, int cu_count,
                                  int hipblaslt_version,
                                  const char *hipblaslt_revision,
                                  HipblasltGemmLutInfo *info) {
  if (!info)
    return -1;
  *info = HipblasltGemmLutInfo{};
  if (!gpu_arch || !hipblaslt_revision)
    return -1;
  const auto &all = tables();
  for (size_t i = 0; i < all.size(); ++i) {
    const auto &t = all[i].info;
    if (hipdnn_ep::fitsGpu(t, gpu_arch, cu_count) &&
        t.hipblaslt_version == hipblaslt_version &&
        std::strcmp(t.hipblaslt_revision, hipblaslt_revision) == 0) {
      *info = t;
      return int(i);
    }
  }
  for (const auto &t : all)
    if (hipdnn_ep::fitsGpu(t.info, gpu_arch, cu_count)) {
      *info = t.info;
      break;
    }
  return -1;
}

int hip_hipblaslt_gemm_lut_find(int table, int64_t m, int64_t n, int64_t k,
                                int trans_a, int trans_b, int type_code,
                                int bias, int32_t *solution,
                                uint64_t *kernel_hash) {
  if (!hipdnn_ep::valid(table) || !solution || !kernel_hash)
    return 0;
  const auto &t = tables()[size_t(table)];
  const auto it = t.index.find(hipdnn_ep::Key{
      m, n, k, trans_a ? 1 : 0, trans_b ? 1 : 0, type_code, bias ? 1 : 0});
  if (it == t.index.end())
    return 0;
  *solution = t.rows[it->second].solution;
  *kernel_hash = t.rows[it->second].kernel_hash;
  return 1;
}

int hip_hipblaslt_gemm_lut_table_count() { return int(tables().size()); }

int hip_hipblaslt_gemm_lut_table_info(int table, HipblasltGemmLutInfo *info) {
  if (!hipdnn_ep::valid(table) || !info)
    return 0;
  *info = tables()[size_t(table)].info;
  return 1;
}

int hip_hipblaslt_gemm_lut_row(int table, uint32_t index,
                               HipblasltGemmLutRow *row) {
  if (!hipdnn_ep::valid(table) || !row ||
      index >= tables()[size_t(table)].rows.size())
    return 0;
  *row = tables()[size_t(table)].rows[index];
  return 1;
}

uint64_t hip_hipblaslt_gemm_lut_kernel_hash(const char *name, size_t len) {
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < len; ++i) {
    h ^= static_cast<unsigned char>(name[i]);
    h *= 0x100000001b3ULL;
  }
  return h;
}

} // extern "C"
