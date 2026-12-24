/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIPDNN_EP_MHA_BSND_DISPATCH_H
#define HIPDNN_EP_MHA_BSND_DISPATCH_H

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hipdnn_ep::mha {

inline bool isStrixHaloArch(const char *name) {
  return std::strncmp(name, "gfx1151", 7) == 0 &&
         (name[7] == '\0' || name[7] == ':');
}

// The runtime decides the layout before calling either launcher. Count K
// for one batch item, not the whole input or K and V together.
inline bool usePerHeadKv(std::size_t skv, std::size_t heads, std::size_t d) {
  return skv * heads * d * 2 >= (std::size_t{8} << 20);
}

// The launcher deduces its template arguments from this tag. Host tests can
// observe the very same choice without launching or allocating a score tensor.
template <int D, int NW, int BKV, int Stream = 0> struct Tile {};

// The caller has checked the BSND contract. Probe the device only for shapes
// that can benefit from a specialization.
template <class Probe, class Launch>
inline auto dispatchBsnd(int batch, int heads, int sq, int skv, int d,
                         bool perHeadKv, Probe isStrixHalo, Launch launch) {
  // Share five live chunks per key across 128 queries. A query tail is fine;
  // a key tail still needs the masked 48-wide tile.
  if (d == 40 && sq >= 4096 && skv >= 4096 && skv % 64 == 0 && isStrixHalo())
    return launch(Tile<40, 8, 64>{});
  // Keep the 32-key softmax steps. Do not widen short cross-attention,
  // ragged query blocks or a head merely padded to 128.
  if (d == 128 && sq >= 512 && sq % 128 == 0 && skv >= 512 &&
      skv % 32 == 0 && isStrixHalo())
    return launch(Tile<128, 8, 32>{});

  // The first width that fits includes the padding. A 64-key tile amortizes
  // barriers but wastes work on short keys and costs too many VGPRs past d64.
  const bool shortKeys = skv <= 128;
  // A d64 head in place has a 1 KiB-multiple stride every eight heads.
  // On long launches the cache conflicts rule out read-ahead and, from
  // 16 heads on, streaming itself. Use the actual layout of the launcher.
  const bool fewSets = d == 64 && heads % 8 == 0 && !perHeadKv &&
                       static_cast<int64_t>(batch) * sq * skv * heads > 100000000;
  if ((d == 64 || d == 72 || d == 80 || d == 96) &&
      !(fewSets && heads >= 16) && isStrixHalo()) {
    if (d == 64) {
      if (shortKeys) return launch(Tile<64, 4, 32, 1>{});
      // About 140 blocks run at once. The last, partly filled round is a
      // large fraction of a short launch and benefits from read-ahead.
      const int64_t blocks = static_cast<int64_t>(batch) * heads *
                             ((static_cast<int64_t>(sq) + 63) / 64);
      if (blocks < 256 && !fewSets) return launch(Tile<64, 4, 64, 2>{});
      return launch(Tile<64, 4, 64, 1>{});
    }
    if (d == 72) return launch(Tile<72, 4, 32, 1>{});
    if (d == 80) return launch(Tile<80, 4, 32, 1>{});
    return launch(Tile<96, 4, 32, 1>{});
  }

  if (d <= 16)
    return shortKeys ? launch(Tile<16, 4, 32>{}) : launch(Tile<16, 4, 64>{});
  if (d <= 32)
    return shortKeys ? launch(Tile<32, 4, 32>{}) : launch(Tile<32, 4, 64>{});
  if (d <= 48)
    return shortKeys ? launch(Tile<48, 4, 32>{}) : launch(Tile<48, 4, 64>{});
  if (d <= 64)
    return shortKeys ? launch(Tile<64, 4, 32>{}) : launch(Tile<64, 4, 64>{});
  if (d <= 80) return launch(Tile<80, 4, 32>{});
  if (d <= 96) return launch(Tile<96, 4, 32>{});
  if (d <= 128) return launch(Tile<128, 4, 32>{});
  return launch(Tile<160, 8, 32>{});
}

} // namespace hipdnn_ep::mha

#endif // HIPDNN_EP_MHA_BSND_DISPATCH_H
