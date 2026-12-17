// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt %t/chained.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=CHAINED
// RUN: hip-mlir-opt %t/chained.mlir --convert-ggml-to-hip --one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" | FileCheck %s --check-prefix=CHAINED-BUF
// RUN: hip-mlir-opt %t/gather.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=GATHER
// RUN: hip-mlir-opt %t/gather-axis.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=GATHER-AXIS
// RUN: hip-mlir-opt %t/gather-static.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=GATHER-STATIC
// RUN: hip-mlir-opt %t/gather-static-indices.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=GATHER-STATIC-INDICES
// RUN: hip-mlir-opt %t/gather-dynamic-indices.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=GATHER-DYNAMIC-INDICES
// RUN: env HIPEP_FUSE_GATHER_CAST=0 hip-mlir-opt %t/get-rows-columns.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=GET-ROWS-COLUMNS
// RUN: hip-mlir-opt %t/get-rows-columns.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=GET-ROWS-COLUMNS-FUSED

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

// As many indices as the graph fixes (a step of one token, or a split
// compiled with static shapes): the rows gathered whole and the slice keep
// that count static, as the gather's result does.
// GATHER-STATIC-LABEL: func.func @gather_columns_static
// GATHER-STATIC-SAME: (%{{.*}}: !hip.context, %[[STATE:[^:]*]]: tensor<1x1x64x32xf16>
// GATHER-STATIC: %[[ROWS:.*]] = hip.gather(%{{.*}}) ins(%[[STATE]], %{{.*}} : tensor<1x1x64x32xf16>, tensor<2xi32>)
// GATHER-STATIC-SAME: {axis = 2 : i64} : tensor<1x1x2x32xf16>
// GATHER-STATIC: tensor.extract_slice %[[ROWS]][0, 0, 0, 16] [1, 1, 2, 16] [1, 1, 1, 1] : tensor<1x1x2x32xf16> to tensor<1x1x2x16xf16>
// GATHER-STATIC-NOT: hip.gather

//--- gather-static.mlir
func.func @gather_columns_static(%ctx: !hip.context, %state: tensor<1x1x64x32xf16>,
                                 %ids: tensor<2xi32>) -> tensor<1x1x2x16xf16> {
  %slice = tensor.extract_slice %state[0, 0, 0, 16] [1, 1, 64, 16] [1, 1, 1, 1]
      : tensor<1x1x64x32xf16> to tensor<64x16xf16>
  %columns = tensor.expand_shape %slice [[0, 1, 2], [3]] output_shape [1, 1, 64, 16]
      : tensor<64x16xf16> into tensor<1x1x64x16xf16>
  %init = tensor.empty() : tensor<1x1x2x16xf16>
  %rows = hip.gather(%ctx) ins(%columns, %ids : tensor<1x1x64x16xf16>, tensor<2xi32>)
      outs(%init : tensor<1x1x2x16xf16>) {axis = 2 : i64} : tensor<1x1x2x16xf16>
  return %rows : tensor<1x1x2x16xf16>
}

// A count of indices the graph fixes, gathered into a result whose rows are
// dynamic: the rows gathered whole and the slice keep the result's dynamic
// row count, so the slice has the gather's type.
// GATHER-STATIC-INDICES-LABEL: func.func @gather_columns_static_indices
// GATHER-STATIC-INDICES: %[[N:.*]] = arith.constant 2 : index
// GATHER-STATIC-INDICES: %[[WHOLE:.*]] = tensor.empty(%[[N]]) : tensor<1x1x?x32xf16>
// GATHER-STATIC-INDICES: %[[ROWS:.*]] = hip.gather(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x1x64x32xf16>, tensor<2xi32>) outs(%[[WHOLE]] : tensor<1x1x?x32xf16>)
// GATHER-STATIC-INDICES-SAME: {axis = 2 : i64} : tensor<1x1x?x32xf16>
// GATHER-STATIC-INDICES: tensor.extract_slice %[[ROWS]][0, 0, 0, 16] [1, 1, %[[N]], 16] [1, 1, 1, 1] : tensor<1x1x?x32xf16> to tensor<1x1x?x16xf16>
// GATHER-STATIC-INDICES-NOT: hip.gather

//--- gather-static-indices.mlir
func.func @gather_columns_static_indices(%ctx: !hip.context, %state: tensor<1x1x64x32xf16>,
                                         %ids: tensor<2xi32>) -> tensor<1x1x?x16xf16> {
  %c0 = arith.constant 0 : index
  %n = tensor.dim %ids, %c0 : tensor<2xi32>
  %slice = tensor.extract_slice %state[0, 0, 0, 16] [1, 1, 64, 16] [1, 1, 1, 1]
      : tensor<1x1x64x32xf16> to tensor<64x16xf16>
  %columns = tensor.expand_shape %slice [[0, 1, 2], [3]] output_shape [1, 1, 64, 16]
      : tensor<64x16xf16> into tensor<1x1x64x16xf16>
  %init = tensor.empty(%n) : tensor<1x1x?x16xf16>
  %rows = hip.gather(%ctx) ins(%columns, %ids : tensor<1x1x64x16xf16>, tensor<2xi32>)
      outs(%init : tensor<1x1x?x16xf16>) {axis = 2 : i64} : tensor<1x1x?x16xf16>
  return %rows : tensor<1x1x?x16xf16>
}

// Indices of a dynamic count gathered into a result of static rows: the
// rows gathered whole and the slice take the result's static row count.
// GATHER-DYNAMIC-INDICES-LABEL: func.func @gather_columns_dynamic_indices
// GATHER-DYNAMIC-INDICES: %[[ROWS:.*]] = hip.gather(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x1x64x32xf16>, tensor<?xi32>)
// GATHER-DYNAMIC-INDICES-SAME: {axis = 2 : i64} : tensor<1x1x2x32xf16>
// GATHER-DYNAMIC-INDICES: tensor.extract_slice %[[ROWS]][0, 0, 0, 16] [1, 1, 2, 16] [1, 1, 1, 1] : tensor<1x1x2x32xf16> to tensor<1x1x2x16xf16>
// GATHER-DYNAMIC-INDICES-NOT: hip.gather

//--- gather-dynamic-indices.mlir
func.func @gather_columns_dynamic_indices(%ctx: !hip.context, %state: tensor<1x1x64x32xf16>,
                                          %ids: tensor<?xi32>) -> tensor<1x1x2x16xf16> {
  %slice = tensor.extract_slice %state[0, 0, 0, 16] [1, 1, 64, 16] [1, 1, 1, 1]
      : tensor<1x1x64x32xf16> to tensor<64x16xf16>
  %columns = tensor.expand_shape %slice [[0, 1, 2], [3]] output_shape [1, 1, 64, 16]
      : tensor<64x16xf16> into tensor<1x1x64x16xf16>
  %init = tensor.empty() : tensor<1x1x2x16xf16>
  %rows = hip.gather(%ctx) ins(%columns, %ids : tensor<1x1x64x16xf16>, tensor<?xi32>)
      outs(%init : tensor<1x1x2x16xf16>) {axis = 2 : i64} : tensor<1x1x2x16xf16>
  return %rows : tensor<1x1x2x16xf16>
}

// The frontend's write of a range of a cache's columns (a sparse-attention
// indexer's keys beside its other columns, one token): GET_ROWS of the
// columns it keeps, through a view of them, for one row index. With
// HIPEP_FUSE_GATHER_CAST=0, the rows gathered whole, the columns sliced and
// widened; by default, one gather of the window into F32 rows
// (gather-slice-cast.mlir).
// GET-ROWS-COLUMNS-LABEL: func.func @main_graph
// GET-ROWS-COLUMNS: %[[ROWS:.*]] = hip.gather(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x1x64x32xf16>, tensor<1xi32>)
// GET-ROWS-COLUMNS-SAME: {axis = 2 : i64} : tensor<1x1x1x32xf16>
// GET-ROWS-COLUMNS: %[[KEPT:.*]] = tensor.extract_slice %[[ROWS]][0, 0, 0, 0] [1, 1, 1, 16] [1, 1, 1, 1] : tensor<1x1x1x32xf16> to tensor<1x1x1x16xf16>
// GET-ROWS-COLUMNS: %[[F32:.*]] = hip.cast(%{{.*}}) ins(%[[KEPT]] : tensor<1x1x1x16xf16>) outs(%{{.*}} : tensor<1x1x1x16xf32>)
// GET-ROWS-COLUMNS: return %[[F32]] : tensor<1x1x1x16xf32>
// GET-ROWS-COLUMNS-FUSED-LABEL: func.func @main_graph
// GET-ROWS-COLUMNS-FUSED: %[[ROWS:.*]] = hip.gather(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x1x64x32xf16>, tensor<1xi32>) outs(%{{.*}} : tensor<1x1x1x16xf32>)
// GET-ROWS-COLUMNS-FUSED-SAME: {axis = 2 : i64, hip.row_window = array<i64: 0, 16>} : tensor<1x1x1x16xf32>
// GET-ROWS-COLUMNS-FUSED-NOT: hip.cast
// GET-ROWS-COLUMNS-FUSED: return %[[ROWS]] : tensor<1x1x1x16xf32>

//--- get-rows-columns.mlir
#state = #ggml.layout<ne = [32, 64, 1, 1], nb = [2, 64, 4096, 4096], offset = 0>
#kept = #ggml.layout<ne = [16, 64, 1, 1], nb = [2, 64, 4096, 4096], offset = 0>
#index = #ggml.layout<ne = [1, 1, 1, 1], nb = [4, 4, 4, 4], offset = 0>
#row = #ggml.layout<ne = [16, 1, 1, 1], nb = [4, 64, 64, 64], offset = 0>
func.func @main_graph(%state: tensor<1x1x64x32xf16, #state>,
                      %index: tensor<1x1x1x1xi32, #index>)
    -> tensor<1x1x1x16xf32, #row> {
  %kept = ggml.view %state : (tensor<1x1x64x32xf16, #state>) -> tensor<1x1x64x16xf16, #kept>
  %rows = ggml.get_rows %kept, %index : (tensor<1x1x64x16xf16, #kept>, tensor<1x1x1x1xi32, #index>) -> tensor<1x1x1x16xf32, #row>
  return %rows : tensor<1x1x1x16xf32, #row>
}
