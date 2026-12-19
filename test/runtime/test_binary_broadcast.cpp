/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "real/binary_broadcast.h"
#include "runtime_state_internal.h"

#include <cstdio>

static int errorCode = 0;
extern "C" int hipdnn_ep_state_set_error_flag(RuntimeState *, int code) {
  errorCode = code;
  return 0;
}

int main() {
  RuntimeState state{};
  using hipdnn_ep::checkEmptyBinaryBroadcast;
  const int64_t empty[] = {1, 1, 0, 4};
  const int64_t scalar[] = {1, 1, 1, 1};
  const int64_t rows[] = {1, 1, 2, 4};
  if (!hipdnn_ep::isEmpty4D(empty) || hipdnn_ep::isEmpty4D(scalar) ||
      checkEmptyBinaryBroadcast(&state, empty, empty, empty) ||
      checkEmptyBinaryBroadcast(&state, scalar, empty, empty) ||
      checkEmptyBinaryBroadcast(&state, empty, scalar, empty) ||
      checkEmptyBinaryBroadcast(&state, {1, 1, 0, 1}, {1, 1, 1, 4}, empty) ||
      errorCode != 0) {
    fprintf(stderr, "Valid empty broadcast rejected\n");
    return 1;
  }

  // Only a unit dimension can expand to zero. Other axes must agree too.
  if (!checkEmptyBinaryBroadcast(&state, empty, rows, empty) ||
      !checkEmptyBinaryBroadcast(&state, rows, empty, rows) ||
      !checkEmptyBinaryBroadcast(&state, empty, scalar, scalar) ||
      !checkEmptyBinaryBroadcast(&state, {1, 1, 0, 2}, empty, empty) ||
      !checkEmptyBinaryBroadcast(&state, scalar, scalar, empty) ||
      !checkEmptyBinaryBroadcast(&state, empty, empty, {1, 1, 0, 5}) ||
      !checkEmptyBinaryBroadcast(&state, {1, -1, 0, 4}, scalar,
                                 {1, -1, 0, 4}) ||
      errorCode != HIPDNN_EP_ERR_INVALID_DIMENSION) {
    fprintf(stderr, "Invalid empty broadcast accepted\n");
    return 1;
  }
  return 0;
}
