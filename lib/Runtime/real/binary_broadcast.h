/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once

#include "../hipdnn_ep_runtime.h"

#include <cstdint>
#include <cstdio>

namespace hipdnn_ep {

inline bool isEmpty4D(const int64_t (&shape)[4]) {
  return shape[0] == 0 || shape[1] == 0 || shape[2] == 0 || shape[3] == 0;
}

// An empty input must produce an empty result, even when an intermediate
// has a non-null address in the memory pool. Copying the other input or
// zero-filling a nonempty result would hide an invalid broadcast.
//
// An empty result needs no buffers, but its shape still has to be the
// broadcast of the operands. Dynamic extents can disagree at run time even
// if another axis is zero. In particular, broadcasting 0 with 1 gives 0.
inline int checkEmptyBinaryBroadcast(RuntimeState *state,
                                     const int64_t (&lhs)[4],
                                     const int64_t (&rhs)[4],
                                     const int64_t (&out)[4]) {
  for (int i = 0; i < 4; ++i) {
    const int64_t a = lhs[i], b = rhs[i];
    if (a < 0 || b < 0 || (a != b && a != 1 && b != 1) ||
        out[i] != (a == 1 ? b : a)) {
      fprintf(stderr,
              "error: invalid empty binary broadcast at axis %d: "
              "%lld and %lld -> %lld\n",
              i, (long long)a, (long long)b, (long long)out[i]);
      // Older LLVM IR graphs ignore wrap_* return values and read the
      // runtime error flag after the graph instead.
      hipdnn_ep_state_set_error_flag(state, HIPDNN_EP_ERR_INVALID_DIMENSION);
      return HIPDNN_EP_ERR_INVALID_DIMENSION;
    }
  }
  return 0;
}

} // namespace hipdnn_ep
