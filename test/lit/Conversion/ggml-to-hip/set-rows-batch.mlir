// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// SET_ROWS into a batch of tables (a draft model's logits over its own
// vocabulary placed in the target's, one table a token, rows of one column):
// the tables one of 3 * 10 rows, the shared indices offset by each table's
// first row, then hip.set_rows of the 3 * 4 rows.

#updates = #ggml.layout<ne = [1, 4, 3, 1], nb = [4, 4, 16, 48], offset = 0>
#indices = #ggml.layout<ne = [4, 1, 1, 1], nb = [8, 32, 32, 32], offset = 0>
#tables = #ggml.layout<ne = [1, 10, 3, 1], nb = [4, 4, 40, 120], offset = 0>

// CHECK-LABEL: func.func @shared_indices(
// CHECK: hip.range({{.*}} : tensor<3xi64>
// CHECK-COUNT-2: hip.less
// CHECK-COUNT-2: hip.where
// CHECK: hip.add({{.*}} : tensor<3x1xi64>, tensor<1x4xi64>) {{.*}} -> tensor<3x4xi64>
// CHECK: hip.set_rows({{.*}} : tensor<12x1xf32>, tensor<12xi64>, tensor<30x1xf32>)
// CHECK-NOT: ggml.
func.func @shared_indices(%rows: tensor<1x3x4x1xf32, #updates>,
                          %ids: tensor<1x1x1x4xi64, #indices>,
                          %tables: tensor<1x3x10x1xf32, #tables>)
    -> tensor<1x3x10x1xf32, #tables> {
  %r = ggml.set_rows %rows, %ids, %tables
      : (tensor<1x3x4x1xf32, #updates>, tensor<1x1x1x4xi64, #indices>,
         tensor<1x3x10x1xf32, #tables>) -> tensor<1x3x10x1xf32, #tables>
  return %r : tensor<1x3x10x1xf32, #tables>
}

// -----

// One vector of indices a table: each offset by its own table's first row.

#updates = #ggml.layout<ne = [2, 4, 3, 1], nb = [4, 8, 32, 96], offset = 0>
#indices = #ggml.layout<ne = [4, 3, 1, 1], nb = [4, 16, 48, 48], offset = 0>
#tables = #ggml.layout<ne = [2, 10, 3, 1], nb = [2, 4, 40, 120], offset = 0>

// CHECK-LABEL: func.func @own_indices(
// CHECK: hip.cast({{.*}} : tensor<1x1x3x4xi64>
// CHECK: hip.add({{.*}} : tensor<3x1xi64>, tensor<3x4xi64>) {{.*}} -> tensor<3x4xi64>
// CHECK: hip.set_rows({{.*}} : tensor<12x2xf32>, tensor<12xi64>, tensor<30x2xf16>)
// CHECK-NOT: ggml.
func.func @own_indices(%rows: tensor<1x3x4x2xf32, #updates>,
                       %ids: tensor<1x1x3x4xi32, #indices>,
                       %tables: tensor<1x3x10x2xf16, #tables>)
    -> tensor<1x3x10x2xf16, #tables> {
  %r = ggml.set_rows %rows, %ids, %tables
      : (tensor<1x3x4x2xf32, #updates>, tensor<1x1x3x4xi32, #indices>,
         tensor<1x3x10x2xf16, #tables>) -> tensor<1x3x10x2xf16, #tables>
  return %r : tensor<1x3x10x2xf16, #tables>
}
