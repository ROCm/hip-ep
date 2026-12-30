/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_ROW_PROGRAM_ABI_H
#define HIP_ROW_PROGRAM_ABI_H

// What the compiler, the runtime wrapper and the row-program kernel agree on
// (hip.row_program, wrap_row_program, hip_row_program), usable from C and
// C++: the limits of a program and its opcodes (hip_custom_kernels.h,
// hip_row_program, describes each).

#define HIP_ROW_PROGRAM_MAX_ROWS 4
#define HIP_ROW_PROGRAM_MAX_VECTORS 8
#define HIP_ROW_PROGRAM_MAX_OUTPUTS 8
#define HIP_ROW_PROGRAM_MAX_INSTRUCTIONS 64
#define HIP_ROW_PROGRAM_MAX_SCALARS 4
#define HIP_ROW_PROGRAM_MAX_REGISTERS 8
enum {
  HIP_ROW_LOAD = 0,
  HIP_ROW_RMS = 1,
  HIP_ROW_SCALE = 2,
  HIP_ROW_MUL_VECTOR = 3,
  HIP_ROW_MUL_SCALAR = 4,
  HIP_ROW_ADD = 5,
  HIP_ROW_MUL = 6,
  HIP_ROW_STORE = 7,
  HIP_ROW_STORE_Q8 = 8,
  HIP_ROW_ADD_VECTOR = 9,
  HIP_ROW_CENTER = 10,
  HIP_ROW_GELU = 11,
  HIP_ROW_STORE_F16 = 12,
  HIP_ROW_MIN_SCALAR = 13,
  HIP_ROW_MAX_SCALAR = 14,
};

#endif // HIP_ROW_PROGRAM_ABI_H
