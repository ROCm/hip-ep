// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=ON
// RUN: env HIPEP_FUSE_GATHER_CAST=0 hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=OFF

// F16 rows of a column view of a cache (the upper four of each row's eight
// columns), which GGML hands back as F32. By default: one hip.gather of the
// window into F32 rows, tagged hip.row_window. With HIPEP_FUSE_GATHER_CAST=0:
// the whole rows gathered, the window sliced, then cast.

#cache = #ggml.layout<ne = [8, 6, 1, 1], nb = [2, 16, 96, 96], offset = 0>
#upper = #ggml.layout<ne = [4, 6, 1, 1], nb = [2, 16, 96, 96], offset = 8>
#ids = #ggml.layout<ne = [2, 1, 1, 1], nb = [4, 8, 8, 8], offset = 0>
#rows = #ggml.layout<ne = [4, 2, 1, 1], nb = [4, 16, 32, 32], offset = 0>

// OFF-LABEL: func.func @upper_columns(
// OFF-NOT: hip.row_window
// OFF: hip.gather
// OFF-SAME: tensor<1x1x6x8xf16>
// OFF-NOT: hip.row_window
// OFF: tensor.extract_slice
// OFF: hip.cast
// OFF-NOT: hip.row_window
// OFF: return
// ON-LABEL: func.func @upper_columns(
// ON: hip.gather(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x1x6x8xf16>, tensor<2xi32>)
// ON-SAME: outs(%{{.*}} : tensor<1x1x2x4xf32>)
// ON-SAME: hip.row_window = array<i64: 4, 4>
// ON-NOT: tensor.extract_slice
// ON-NOT: hip.cast
// ON-NOT: ggml.
// ON: return
func.func @upper_columns(%cache: tensor<1x1x6x8xf16, #cache>,
                         %ids: tensor<1x1x1x2xi32, #ids>) -> tensor<1x1x2x4xf32, #rows> {
  %v = ggml.view %cache : (tensor<1x1x6x8xf16, #cache>) -> tensor<1x1x6x4xf16, #upper>
  %r = ggml.get_rows %v, %ids : (tensor<1x1x6x4xf16, #upper>, tensor<1x1x1x2xi32, #ids>) -> tensor<1x1x2x4xf32, #rows>
  return %r : tensor<1x1x2x4xf32, #rows>
}

// -----

// A window that starts at column 1 (byte offset 2), not a multiple of four
// columns, keeps the three ops by default too.

#cache = #ggml.layout<ne = [8, 6, 1, 1], nb = [2, 16, 96, 96], offset = 0>
#odd = #ggml.layout<ne = [4, 6, 1, 1], nb = [2, 16, 96, 96], offset = 2>
#ids = #ggml.layout<ne = [2, 1, 1, 1], nb = [4, 8, 8, 8], offset = 0>
#rows = #ggml.layout<ne = [4, 2, 1, 1], nb = [4, 16, 32, 32], offset = 0>

// ON-LABEL: func.func @odd_window(
// ON-NOT: hip.row_window
// ON: hip.gather
// ON-NOT: hip.row_window
// ON: tensor.extract_slice
// ON: hip.cast
// ON-NOT: hip.row_window
// ON: return
func.func @odd_window(%cache: tensor<1x1x6x8xf16, #cache>,
                      %ids: tensor<1x1x1x2xi32, #ids>) -> tensor<1x1x2x4xf32, #rows> {
  %v = ggml.view %cache : (tensor<1x1x6x8xf16, #cache>) -> tensor<1x1x6x4xf16, #odd>
  %r = ggml.get_rows %v, %ids : (tensor<1x1x6x4xf16, #odd>, tensor<1x1x1x2xi32, #ids>) -> tensor<1x1x2x4xf32, #rows>
  return %r : tensor<1x1x2x4xf32, #rows>
}

// -----

// A window of six columns (not a multiple of four) from column 0 keeps the
// three ops by default too.

#cache = #ggml.layout<ne = [8, 6, 1, 1], nb = [2, 16, 96, 96], offset = 0>
#six = #ggml.layout<ne = [6, 6, 1, 1], nb = [2, 16, 96, 96], offset = 0>
#ids = #ggml.layout<ne = [2, 1, 1, 1], nb = [4, 8, 8, 8], offset = 0>
#rows = #ggml.layout<ne = [6, 2, 1, 1], nb = [4, 24, 48, 48], offset = 0>

// ON-LABEL: func.func @six_columns(
// ON-NOT: hip.row_window
// ON: hip.gather
// ON-NOT: hip.row_window
// ON: tensor.extract_slice
// ON: hip.cast
// ON-NOT: hip.row_window
// ON: return
func.func @six_columns(%cache: tensor<1x1x6x8xf16, #cache>,
                       %ids: tensor<1x1x1x2xi32, #ids>) -> tensor<1x1x2x6xf32, #rows> {
  %v = ggml.view %cache : (tensor<1x1x6x8xf16, #cache>) -> tensor<1x1x6x6xf16, #six>
  %r = ggml.get_rows %v, %ids : (tensor<1x1x6x6xf16, #six>, tensor<1x1x1x2xi32, #ids>) -> tensor<1x1x2x6xf32, #rows>
  return %r : tensor<1x1x2x6xf32, #rows>
}
