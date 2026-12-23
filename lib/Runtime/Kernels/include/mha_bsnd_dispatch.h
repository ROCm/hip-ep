/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIPDNN_EP_MHA_BSND_DISPATCH_H
#define HIPDNN_EP_MHA_BSND_DISPATCH_H

#include <cstring>

namespace hipdnn_ep::mha {

inline bool isStrixHaloArch(const char *name) {
  return std::strncmp(name, "gfx1151", 7) == 0 &&
         (name[7] == '\0' || name[7] == ':');
}

// The launcher deduces its template arguments from this tag. Host tests can
// observe the very same choice without launching or allocating a score tensor.
template <int D, int NW, int BKV> struct Tile {};

// The caller has checked the BSND contract. Probe the device only for shapes
// that can benefit from a specialization.
template <class Probe, class Launch>
inline auto dispatchBsnd(int sq, int skv, int d, Probe isStrixHalo,
                         Launch launch) {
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
