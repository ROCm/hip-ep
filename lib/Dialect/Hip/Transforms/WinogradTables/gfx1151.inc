// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// gfx1151 Winograd table. One row per conv shape:
//   WINOGRAD_ROW(N, C, K, H, W, USE, CFG, SPEC)
// USE: the best runtime-shape instance beats the direct conv by more than 3%.
// CFG: that instance as "nw kw sk fe ft" digits (0: the shape rule's choice).
// SPEC: the configuration of an instance compiled for exactly this shape
// (0: none); lib/Runtime/Kernels/cmake/winograd_spec.cmake generates one
// kernel per SPEC row. Bump the version whenever a row changes: it is part of
// the artifact target.
// clang-format off
WINOGRAD_TABLE_VERSION(gfx1151_placeholder_1)
// Placeholder rows from the sweep pilot, until the full sweep lands.
WINOGRAD_ROW(1, 80, 320, 576, 672, 0, 81101, 81101)
WINOGRAD_ROW(16, 320, 320, 90, 160, 0, 81110, 41110)
WINOGRAD_ROW(1, 216, 5, 48, 84, 1, 41110, 41201)
WINOGRAD_ROW(1, 64, 64, 288, 336, 0, 41110, 0)
WINOGRAD_ROW(1, 128, 128, 72, 84, 1, 41110, 0)
// clang-format on
