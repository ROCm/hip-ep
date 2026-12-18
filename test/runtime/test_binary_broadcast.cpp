/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "binary_broadcast.h"

#include <cstdio>

int main() {
  using hipdnn_ep::checkEmptyBinaryBroadcast;
  const int64_t empty[] = {1, 1, 0, 4};
  const int64_t scalar[] = {1, 1, 1, 1};
  const int64_t rows[] = {1, 1, 2, 4};
  if (!hipdnn_ep::isEmpty4D(empty) || hipdnn_ep::isEmpty4D(scalar) ||
      checkEmptyBinaryBroadcast(empty, empty, empty) ||
      checkEmptyBinaryBroadcast(scalar, empty, empty) ||
      checkEmptyBinaryBroadcast(empty, scalar, empty) ||
      checkEmptyBinaryBroadcast({1, 1, 0, 1}, {1, 1, 1, 4}, empty)) {
    fprintf(stderr, "Valid empty broadcast rejected\n");
    return 1;
  }

  // Only a unit dimension can expand to zero. Other axes must agree too.
  if (!checkEmptyBinaryBroadcast(empty, rows, empty) ||
      !checkEmptyBinaryBroadcast(rows, empty, rows) ||
      !checkEmptyBinaryBroadcast(empty, scalar, scalar) ||
      !checkEmptyBinaryBroadcast({1, 1, 0, 2}, empty, empty) ||
      !checkEmptyBinaryBroadcast(scalar, scalar, empty) ||
      !checkEmptyBinaryBroadcast(empty, empty, {1, 1, 0, 5}) ||
      !checkEmptyBinaryBroadcast({1, -1, 0, 4}, scalar, {1, -1, 0, 4})) {
    fprintf(stderr, "Invalid empty broadcast accepted\n");
    return 1;
  }
  return 0;
}
