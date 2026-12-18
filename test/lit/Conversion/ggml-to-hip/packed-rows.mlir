// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt %t/rows.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=ROWS
// RUN: hip-mlir-opt %t/batched.mlir --hip-add-context-arg --convert-ggml-to-hip --verify-diagnostics

// Rows of a packed table the caller hands over (a draft's selector
// embeddings): its bytes, decoded by hip.kquant_get_rows.
// ROWS-LABEL: func.func @main_graph(
// ROWS-SAME: %[[TABLE:[^:]*]]: tensor<1x1x10x272xui8>
// ROWS: %[[BYTES:.*]] = tensor.collapse_shape %[[TABLE]]
// ROWS-SAME: into tensor<2720xui8>
// ROWS: hip.kquant_get_rows(%{{.*}}) ins(%[[BYTES]], %{{.*}} : tensor<2720xui8>, tensor<1x1x1x3xi32>)
// ROWS-SAME: outs(%{{.*}} : tensor<1x1x3x256xf32>)
// ROWS-SAME: K = 256 : i64, N = 10 : i64, format = "q8_0"
// ROWS-NOT: ggml.

//--- rows.mlir
#table = #ggml.layout<ne = [256, 10, 1, 1], nb = [34, 272, 2720, 2720], offset = 0, storage = "q8_0">
#ids = #ggml.layout<ne = [3, 1, 1, 1], nb = [4, 12, 12, 12], offset = 0>
#rows = #ggml.layout<ne = [256, 3, 1, 1], nb = [4, 1024, 3072, 3072], offset = 0>

func.func @main_graph(
    %table: tensor<1x1x10x256xf32, #table> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %ids: tensor<1x1x1x3xi32, #ids>) -> tensor<1x1x3x256xf32, #rows> {
  %r = ggml.get_rows %table, %ids : (tensor<1x1x10x256xf32, #table>, tensor<1x1x1x3xi32, #ids>) -> tensor<1x1x3x256xf32, #rows>
  return %r : tensor<1x1x3x256xf32, #rows>
}

//--- batched.mlir
// A table per batch row is not one table.
#table = #ggml.layout<ne = [256, 10, 2, 1], nb = [34, 272, 2720, 5440], offset = 0, storage = "q8_0">
#ids = #ggml.layout<ne = [3, 2, 1, 1], nb = [4, 12, 24, 24], offset = 0>
#rows = #ggml.layout<ne = [256, 3, 2, 1], nb = [4, 1024, 3072, 6144], offset = 0>

func.func @main_graph(
    %table: tensor<1x2x10x256xf32, #table> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %ids: tensor<1x1x2x3xi32, #ids>) -> tensor<1x2x3x256xf32, #rows> {
  // expected-error@+2 {{HIP lowering takes the rows of one packed table of whole blocks, one per index of a vector}}
  // expected-error@+1 {{failed to legalize operation 'ggml.get_rows'}}
  %r = ggml.get_rows %table, %ids : (tensor<1x2x10x256xf32, #table>, tensor<1x1x2x3xi32, #ids>) -> tensor<1x2x3x256xf32, #rows>
  return %r : tensor<1x2x3x256xf32, #rows>
}
