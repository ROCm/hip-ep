// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt %t/chained.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=CHAINED
// RUN: hip-mlir-opt %t/chained.mlir --convert-ggml-to-hip --one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" | FileCheck %s --check-prefix=CHAINED-BUF
// RUN: hip-mlir-opt %t/gather.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=GATHER
// RUN: hip-mlir-opt %t/gather-axis.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=GATHER-AXIS
// RUN: hip-mlir-opt %t/gather-static.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=GATHER-STATIC

// A second row write into a state the first wrote: in place, so that the
// state is not copied whole into a fresh one. The first write keeps its own
// output (the output allocator hands it the donated state's buffer).
// CHAINED-LABEL: func.func @chained
// CHAINED: %[[FIRST:.*]] = hip.set_rows
// CHAINED-SAME: outs(%{{.*}} : tensor<64x16xf16>)
// CHAINED: hip.set_rows(%{{.*}}) ins(%{{.*}}, %{{.*}}, %[[FIRST]] : {{.*}}) outs(%[[FIRST]] : tensor<64x16xf16>)
// Bufferized: the second write's state is the first's buffer, no copy.
// CHAINED-BUF-LABEL: func.func @chained
// CHAINED-BUF: hip.set_rows
// CHAINED-BUF-SAME: outs(%[[STATE:.*]] : memref<64x16xf16>)
// CHAINED-BUF-NOT: memref.copy
// CHAINED-BUF: hip.set_rows(%{{.*}}) ins(%{{.*}}, %{{.*}}, %[[STATE]] : {{.*}}) outs(%[[STATE]] : memref<64x16xf16>)

//--- chained.mlir
func.func @chained(%ctx: !hip.context, %state: tensor<64x16xf16>,
                   %a: tensor<2x16xf32>, %b: tensor<2x16xf32>,
                   %ia: tensor<2xi64>, %ib: tensor<2xi64>)
    -> tensor<64x16xf16> {
  %e0 = bufferization.alloc_tensor() : tensor<64x16xf16>
  %w0 = hip.set_rows(%ctx) ins(%a, %ia, %state : tensor<2x16xf32>, tensor<2xi64>, tensor<64x16xf16>)
      outs(%e0 : tensor<64x16xf16>) : tensor<64x16xf16>
  %e1 = bufferization.alloc_tensor() : tensor<64x16xf16>
  %w1 = hip.set_rows(%ctx) ins(%b, %ib, %w0 : tensor<2x16xf32>, tensor<2xi64>, tensor<64x16xf16>)
      outs(%e1 : tensor<64x16xf16>) : tensor<64x16xf16>
  return %w1 : tensor<64x16xf16>
}

// Rows gathered from a range of a state's columns: the rows gathered whole,
// then the range taken of them, so the state's columns are not copied out.
// GATHER-LABEL: func.func @gather_columns
// GATHER-SAME: (%{{.*}}: !hip.context, %[[STATE:[^:]*]]: tensor<1x1x64x32xf16>
// GATHER: %[[ROWS:.*]] = hip.gather(%{{.*}}) ins(%[[STATE]], %{{.*}} : tensor<1x1x64x32xf16>, tensor<?xi32>)
// GATHER-SAME: {axis = 2 : i64} : tensor<1x1x?x32xf16>
// GATHER: tensor.extract_slice %[[ROWS]][0, 0, 0, 16] [1, 1, %{{.*}}, 16] [1, 1, 1, 1] : tensor<1x1x?x32xf16> to tensor<1x1x?x16xf16>
// GATHER-NOT: hip.gather

//--- gather.mlir
func.func @gather_columns(%ctx: !hip.context, %state: tensor<1x1x64x32xf16>,
                          %ids: tensor<?xi32>) -> tensor<1x1x?x16xf16> {
  %c0 = arith.constant 0 : index
  %n = tensor.dim %ids, %c0 : tensor<?xi32>
  %slice = tensor.extract_slice %state[0, 0, 0, 16] [1, 1, 64, 16] [1, 1, 1, 1]
      : tensor<1x1x64x32xf16> to tensor<64x16xf16>
  %columns = tensor.expand_shape %slice [[0, 1, 2], [3]] output_shape [1, 1, 64, 16]
      : tensor<64x16xf16> into tensor<1x1x64x16xf16>
  %init = tensor.empty(%n) : tensor<1x1x?x16xf16>
  %rows = hip.gather(%ctx) ins(%columns, %ids : tensor<1x1x64x16xf16>, tensor<?xi32>)
      outs(%init : tensor<1x1x?x16xf16>) {axis = 2 : i64} : tensor<1x1x?x16xf16>
  return %rows : tensor<1x1x?x16xf16>
}

// A slice of the gathered dimension itself stays: its rows are not the
// state's rows.
// GATHER-AXIS-LABEL: func.func @gather_row_range
// GATHER-AXIS: tensor.extract_slice
// GATHER-AXIS: hip.gather(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x1x32x32xf16>, tensor<?xi32>)

//--- gather-axis.mlir
func.func @gather_row_range(%ctx: !hip.context, %state: tensor<1x1x64x32xf16>,
                            %ids: tensor<?xi32>) -> tensor<1x1x?x32xf16> {
  %c0 = arith.constant 0 : index
  %n = tensor.dim %ids, %c0 : tensor<?xi32>
  %slice = tensor.extract_slice %state[0, 0, 0, 0] [1, 1, 32, 32] [1, 1, 1, 1]
      : tensor<1x1x64x32xf16> to tensor<1x1x32x32xf16>
  %init = tensor.empty(%n) : tensor<1x1x?x32xf16>
  %rows = hip.gather(%ctx) ins(%slice, %ids : tensor<1x1x32x32xf16>, tensor<?xi32>)
      outs(%init : tensor<1x1x?x32xf16>) {axis = 2 : i64} : tensor<1x1x?x32xf16>
  return %rows : tensor<1x1x?x32xf16>
}

// A static count of indices keeps the gathered rows static: the slice's
// sizes match its type.
// GATHER-STATIC-LABEL: func.func @gather_static_columns
// GATHER-STATIC: %[[ROWS:.*]] = hip.gather(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x1x64x32xf16>, tensor<4xi32>)
// GATHER-STATIC-SAME: {axis = 2 : i64} : tensor<1x1x4x32xf16>
// GATHER-STATIC: tensor.extract_slice %[[ROWS]][0, 0, 0, 0] [1, 1, 4, 16] [1, 1, 1, 1] : tensor<1x1x4x32xf16> to tensor<1x1x4x16xf16>

//--- gather-static.mlir
func.func @gather_static_columns(%ctx: !hip.context, %state: tensor<1x1x64x32xf16>,
                                 %ids: tensor<4xi32>) -> tensor<1x1x4x16xf16> {
  %slice = tensor.extract_slice %state[0, 0, 0, 0] [1, 1, 64, 16] [1, 1, 1, 1]
      : tensor<1x1x64x32xf16> to tensor<64x16xf16>
  %columns = tensor.expand_shape %slice [[0, 1, 2], [3]] output_shape [1, 1, 64, 16]
      : tensor<64x16xf16> into tensor<1x1x64x16xf16>
  %init = tensor.empty() : tensor<1x1x4x16xf16>
  %rows = hip.gather(%ctx) ins(%columns, %ids : tensor<1x1x64x16xf16>, tensor<4xi32>)
      outs(%init : tensor<1x1x4x16xf16>) {axis = 2 : i64} : tensor<1x1x4x16xf16>
  return %rows : tensor<1x1x4x16xf16>
}
