/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include <hipep_backend.h>
#include <stdio.h>

int main(void) {
  int actual = hipep_backend_abi_version();
  printf("hipep_backend ABI: header %d, library %d\n",
         HIPEP_BACKEND_ABI_VERSION, actual);
  return actual == HIPEP_BACKEND_ABI_VERSION ? 0 : 1;
}
