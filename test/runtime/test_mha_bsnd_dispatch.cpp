/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "mha_bsnd_dispatch.h"

#include <array>
#include <cstdio>

namespace {

using Choice = std::array<int, 3>;

struct Capture {
  template <int D, int NW, int BKV>
  Choice operator()(hipdnn_ep::mha::Tile<D, NW, BKV>) const {
    return {D, NW, BKV};
  }
};

struct Case {
  int sq, skv, d;
  Choice expected;
  const char *arch = "gfx1151";
};

} // namespace

int main() {
  const Case cases[] = {
      // Fail one gate at a time, including *aligned* lengths below the cutoff.
      {4096, 4096, 40, {40, 8, 64}},
      {4097, 4160, 40, {40, 8, 64}, "gfx1151:xnack-"},
      {4095, 4096, 40, {48, 4, 64}},
      {4096, 4032, 40, {48, 4, 64}},
      {4096, 4097, 40, {48, 4, 64}},
      {4096, 4096, 48, {48, 4, 64}},
      {4096, 4096, 40, {48, 4, 64}, "gfx1150"},
      {512, 512, 128, {128, 8, 32}},
      {512, 544, 128, {128, 8, 32}},
      {384, 512, 128, {128, 4, 32}},
      {512, 480, 128, {128, 4, 32}},
      {513, 512, 128, {128, 4, 32}},
      {512, 513, 128, {128, 4, 32}},
      {512, 512, 120, {128, 4, 32}},
      {512, 512, 128, {128, 4, 32}, "gfx11510"},
  };
  for (const Case &c : cases) {
    const auto probe = [&] { return hipdnn_ep::mha::isStrixHaloArch(c.arch); };
    const auto got = hipdnn_ep::mha::dispatchBsnd(c.sq, c.skv, c.d, probe,
                                                  Capture{});
    if (got != c.expected) {
      std::fprintf(stderr, "%s Q=%d K=%d d=%d: got <%d,%d,%d>, want <%d,%d,%d>\n",
                   c.arch, c.sq, c.skv, c.d, got[0], got[1], got[2],
                   c.expected[0], c.expected[1], c.expected[2]);
      return 1;
    }
  }
  return 0;
}
