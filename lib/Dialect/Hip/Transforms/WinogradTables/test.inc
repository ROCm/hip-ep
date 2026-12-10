// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// A fixed table for the LIT tests of the lookup
// (test/lit/Transforms/test_winograd_table.mlir); no kernel library builds
// its SPEC rows. Format as in gfx1151.inc.
// clang-format off
WINOGRAD_TABLE_VERSION(test_1)
WINOGRAD_ROW(1, 128, 128, 72, 84, 1, 81101, 0)
WINOGRAD_ROW(1, 64, 64, 288, 336, 0, 41110, 0)
WINOGRAD_ROW(1, 64, 96, 40, 44, 1, 41110, 41201)
WINOGRAD_ROW(1, 256, 256, 64, 64, 1, 0, 0)
WINOGRAD_ROW(1, 32, 32, 100, 100, 1, 21110, 0)
WINOGRAD_ROW(1, 32, 32, 100, 400, 0, 41110, 0)
// clang-format on
