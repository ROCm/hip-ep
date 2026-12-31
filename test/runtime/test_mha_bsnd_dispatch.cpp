/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "mha_bsnd_dispatch.h"

#include <array>
#include <cstdio>

namespace {

using Choice = std::array<int, 4>;

struct Capture {
  template <int D, int NW, int BKV, int Stream>
  Choice operator()(hipdnn_ep::mha::Tile<D, NW, BKV, Stream>) const {
    return {D, NW, BKV, Stream};
  }
};

struct Case {
  int sq, skv, d;
  Choice expected;
  int heads = 1, batch = 1;
  const char *arch = "gfx1151";
};

} // namespace

int main() {
  const Case cases[] = {
      // Fail one gate at a time, including *aligned* lengths below the cutoff.
      {4096, 4096, 40, {40, 8, 64}},
      {4097, 4160, 40, {40, 8, 64}, 3, 2, "gfx1151:xnack-"},
      {4095, 4096, 40, {48, 4, 64}},
      {4096, 4032, 40, {48, 4, 64}},
      {4096, 4097, 40, {48, 4, 64}},
      {4096, 4096, 48, {48, 4, 64}},
      {4096, 4096, 40, {48, 4, 64}, 1, 1, "gfx1150"},
      {512, 512, 128, {128, 8, 32}},
      {512, 544, 128, {128, 8, 32}},
      {384, 512, 128, {128, 4, 32}},
      {512, 480, 128, {128, 4, 32}},
      {513, 512, 128, {128, 4, 32}},
      {512, 513, 128, {128, 4, 32}},
      {512, 512, 120, {128, 4, 32}},
      {512, 512, 128, {128, 4, 32}, 1, 1, "gfx11510"},

      // Exactly 128 keys, then 255 and 256 blocks. The last query counts
      // even when it is alone in a block.
      {16320, 128, 64, {64, 4, 32, 1}},
      {16320, 129, 64, {64, 4, 64, 2}},
      {16321, 129, 64, {64, 4, 64, 1}},
      {2752, 200, 64, {64, 4, 64, 1}, 3, 2},
      // At eight heads a conflicting stride disables only read-ahead.
      {1600, 7812, 64, {64, 4, 64, 2}, 8},
      {1600, 7813, 64, {64, 4, 64, 1}, 8},
      // At 16 heads: 100M scores, just over 100M, then either side of
      // the 8 MiB transpose. Only the score threshold includes batch.
      {2500, 2500, 64, {64, 4, 64, 1}, 16},
      {2500, 2501, 64, {64, 4, 64, 0}, 16},
      {1250, 2501, 64, {64, 4, 64, 0}, 16, 2},
      {2500, 4095, 64, {64, 4, 64, 0}, 16},
      {2500, 4096, 64, {64, 4, 64, 1}, 16},
      {2500, 2501, 64, {64, 4, 64, 1}, 20},
      // Stream only exact widths on the selected architecture.
      {17, 65, 72, {72, 4, 32, 1}},
      {17, 65, 80, {80, 4, 32, 1}},
      {17, 65, 96, {96, 4, 32, 1}},
      {17, 65, 56, {64, 4, 32, 0}},
      {17, 65, 88, {96, 4, 32, 0}},
      {17, 65, 72, {80, 4, 32, 0}, 1, 1, "gfx1152"},
      {64, 129, 64, {64, 4, 64, 0}, 1, 1, "gfx1100"},
  };
  for (const Case &c : cases) {
    const auto probe = [&] { return hipdnn_ep::mha::isStrixHaloArch(c.arch); };
    const bool perHead = hipdnn_ep::mha::usePerHeadKv(c.skv, c.heads, c.d);
    const auto got = hipdnn_ep::mha::dispatchBsnd(
        c.batch, c.heads, c.sq, c.skv, c.d, perHead, probe, Capture{});
    if (got != c.expected) {
      std::fprintf(stderr,
                   "%s B=%d N=%d Q=%d K=%d d=%d: got <%d,%d,%d,%d>, "
                   "want <%d,%d,%d,%d>\n",
                   c.arch, c.batch, c.heads, c.sq, c.skv, c.d, got[0], got[1],
                   got[2], got[3], c.expected[0], c.expected[1], c.expected[2],
                   c.expected[3]);
      return 1;
    }
  }
  return 0;
}
