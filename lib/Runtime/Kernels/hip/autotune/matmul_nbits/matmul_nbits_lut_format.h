/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPDNN_EP_MATMUL_NBITS_LUT_FORMAT_H
#define HIPDNN_EP_MATMUL_NBITS_LUT_FORMAT_H

#include "matmul_nbits_autotune_generated.h"
#include <set>
#include <tuple>

namespace hipdnn_ep {
namespace matmul_nbits_autotune {
namespace detail {

// Call only after FlatBuffers verification. Storage versions are exclusive;
// malformed structure cannot masquerade as an empty table or legacy payload.
inline bool validPointStorage(const fbs::MatmulNbitsAutotuneLut& lut) {
  if (lut.schema_version() == 4 || lut.schema_version() == 5)
    return lut.points() && !lut.shape_pool() && !lut.point_groups();
  if (lut.schema_version() != 6 || lut.points() || !lut.shape_pool() ||
      !lut.point_groups() || lut.shape_pool()->size() > 65536) return false;
  using Key = std::tuple<int, int, int, int, int>;
  std::set<Key> seen;
  for (const auto* g : *lut.point_groups()) {
    if (!g || !g->choices() ||
        !seen.emplace(static_cast<int>(g->phase()), static_cast<int>(g->bits()),
                      static_cast<int>(g->group_size()), static_cast<int>(g->zero_point()),
                      static_cast<int>(g->row_stride())).second) return false;
  }
  return true;
}

// Visit values directly into the existing runtime cache; never retain a
// second expanded array. Bad shape IDs become zero-dimensional points and
// are counted by the loader's ordinary point rejection path.
template <class Visitor>
inline void forEachPoint(const fbs::MatmulNbitsAutotuneLut& lut, Visitor visit) {
  if (lut.schema_version() != 6) {
    for (const auto* p : *lut.points()) visit(*p);
    return;
  }
  for (const auto* g : *lut.point_groups()) {
    for (const auto* c : *g->choices()) {
      const auto* s = c->shape() < lut.shape_pool()->size()
                          ? lut.shape_pool()->Get(c->shape()) : nullptr;
      visit(fbs::MatmulNbitsTunePoint(
          g->phase(), g->bits(), g->group_size(), g->zero_point(),
          g->row_stride(), c->config(), s ? s->m() : 0,
          s ? s->n() : 0, s ? s->k() : 0));
    }
  }
}

}  // namespace detail
}  // namespace matmul_nbits_autotune
}  // namespace hipdnn_ep
#endif
