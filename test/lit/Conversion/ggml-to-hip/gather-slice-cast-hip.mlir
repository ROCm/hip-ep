// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --convert-ggml-to-hip | FileCheck %s --check-prefix=ON
// RUN: env HIPEP_FUSE_GATHER_CAST=0 hip-mlir-opt %s --split-input-file --convert-ggml-to-hip | FileCheck %s --check-prefix=OFF
// RUN: hip-mlir-opt %s --split-input-file --convert-ggml-to-hip --one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" | FileCheck %s --check-prefix=BUF
// RUN: hip-mlir-opt %s --split-input-file --convert-ggml-to-hip --one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" --convert-hip-to-llvm | FileCheck %s --check-prefix=LLVM

// The same at the hip level, as GatherRowsBeforeSlice's input (after
// state-row-copies.mlir's GATHER case): rows of the upper 16 of 32 columns of
// a state by a dynamic index vector, widened to F32.

// OFF-LABEL: func.func @gather_columns_cast
// OFF: hip.gather(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x1x64x32xf16>, tensor<?xi32>)
// OFF-NOT: hip.row_window
// OFF: tensor.extract_slice
// OFF: hip.cast
// ON-LABEL: func.func @gather_columns_cast
// ON: hip.gather(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x1x64x32xf16>, tensor<?xi32>)
// ON-SAME: outs(%{{.*}} : tensor<1x1x?x16xf32>)
// ON-SAME: hip.row_window = array<i64: 16, 16>
// ON-NOT: tensor.extract_slice
// ON-NOT: hip.cast
// ON: return
// Bufferized: the tag stays, on a gather into a window-wide F32 buffer; lowered:
// one wrap_gather_rows_window call.
// BUF-LABEL: func.func @gather_columns_cast
// BUF: %[[OUT:.*]] = memref.alloc(%{{.*}}) {{.*}}: memref<1x1x?x16xf32>
// BUF: hip.gather(%{{.*}}) ins(%{{.*}}, %{{.*}} : memref<1x1x64x32xf16>, memref<?xi32>) outs(%[[OUT]] : memref<1x1x?x16xf32>) {axis = 2 : i64, hip.row_window = array<i64: 16, 16>}
// LLVM-LABEL: llvm.func @gather_columns_cast
// LLVM: llvm.call @wrap_gather_rows_window(
// LLVM-NOT: llvm.call @wrap_gather(
// LLVM: llvm.return
func.func @gather_columns_cast(%ctx: !hip.context, %state: tensor<1x1x64x32xf16>,
                               %ids: tensor<?xi32>) -> tensor<1x1x?x16xf32> {
  %c0 = arith.constant 0 : index
  %n = tensor.dim %ids, %c0 : tensor<?xi32>
  %slice = tensor.extract_slice %state[0, 0, 0, 16] [1, 1, 64, 16] [1, 1, 1, 1]
      : tensor<1x1x64x32xf16> to tensor<64x16xf16>
  %columns = tensor.expand_shape %slice [[0, 1, 2], [3]] output_shape [1, 1, 64, 16]
      : tensor<64x16xf16> into tensor<1x1x64x16xf16>
  %init = tensor.empty(%n) : tensor<1x1x?x16xf16>
  %rows = hip.gather(%ctx) ins(%columns, %ids : tensor<1x1x64x16xf16>, tensor<?xi32>)
      outs(%init : tensor<1x1x?x16xf16>) {axis = 2 : i64} : tensor<1x1x?x16xf16>
  %wide = tensor.empty(%n) : tensor<1x1x?x16xf32>
  %out = hip.cast(%ctx) ins(%rows : tensor<1x1x?x16xf16>) outs(%wide : tensor<1x1x?x16xf32>) {to = 1 : i64}
      : tensor<1x1x?x16xf32>
  return %out : tensor<1x1x?x16xf32>
}

// -----

// The F16 rows of the window are read by something else too: the three ops
// stay (nothing is saved, and the F16 rows are still needed).

// ON-LABEL: func.func @rows_read_twice
// ON-NOT: hip.row_window
// ON: hip.gather
// ON-NOT: hip.row_window
// ON: hip.cast
// ON-NOT: hip.row_window
// ON: return
func.func @rows_read_twice(%ctx: !hip.context, %state: tensor<1x1x64x32xf16>,
                           %ids: tensor<?xi32>) -> (tensor<1x1x?x16xf32>, tensor<1x1x?x16xf16>) {
  %c0 = arith.constant 0 : index
  %n = tensor.dim %ids, %c0 : tensor<?xi32>
  %slice = tensor.extract_slice %state[0, 0, 0, 16] [1, 1, 64, 16] [1, 1, 1, 1]
      : tensor<1x1x64x32xf16> to tensor<64x16xf16>
  %columns = tensor.expand_shape %slice [[0, 1, 2], [3]] output_shape [1, 1, 64, 16]
      : tensor<64x16xf16> into tensor<1x1x64x16xf16>
  %init = tensor.empty(%n) : tensor<1x1x?x16xf16>
  %rows = hip.gather(%ctx) ins(%columns, %ids : tensor<1x1x64x16xf16>, tensor<?xi32>)
      outs(%init : tensor<1x1x?x16xf16>) {axis = 2 : i64} : tensor<1x1x?x16xf16>
  %wide = tensor.empty(%n) : tensor<1x1x?x16xf32>
  %out = hip.cast(%ctx) ins(%rows : tensor<1x1x?x16xf16>) outs(%wide : tensor<1x1x?x16xf32>) {to = 1 : i64}
      : tensor<1x1x?x16xf32>
  return %out, %rows : tensor<1x1x?x16xf32>, tensor<1x1x?x16xf16>
}

// -----

// F32 rows (no widening): not this pattern's.

// ON-LABEL: func.func @f32_rows
// ON-NOT: hip.row_window
// ON: return
func.func @f32_rows(%ctx: !hip.context, %state: tensor<1x1x64x32xf32>,
                    %ids: tensor<?xi32>) -> tensor<1x1x?x16xf32> {
  %c0 = arith.constant 0 : index
  %n = tensor.dim %ids, %c0 : tensor<?xi32>
  %slice = tensor.extract_slice %state[0, 0, 0, 16] [1, 1, 64, 16] [1, 1, 1, 1]
      : tensor<1x1x64x32xf32> to tensor<64x16xf32>
  %columns = tensor.expand_shape %slice [[0, 1, 2], [3]] output_shape [1, 1, 64, 16]
      : tensor<64x16xf32> into tensor<1x1x64x16xf32>
  %init = tensor.empty(%n) : tensor<1x1x?x16xf32>
  %rows = hip.gather(%ctx) ins(%columns, %ids : tensor<1x1x64x16xf32>, tensor<?xi32>)
      outs(%init : tensor<1x1x?x16xf32>) {axis = 2 : i64} : tensor<1x1x?x16xf32>
  return %rows : tensor<1x1x?x16xf32>
}
