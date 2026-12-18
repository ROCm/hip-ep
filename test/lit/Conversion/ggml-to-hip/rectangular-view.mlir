// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt %t/byte-strides.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=BYTE-STRIDES
// RUN: hip-mlir-opt %t/reshaped-view.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=RESHAPED-VIEW
// RUN: not hip-mlir-opt %t/unaligned-view.mlir --hip-add-context-arg --convert-ggml-to-hip 2>&1 | FileCheck %s --check-prefix=UNALIGNED-VIEW

// A view of a rectangle of its input, columns 2 and 3 of each row, whose
// strides only its own `byte_strides` state.

// BYTE-STRIDES-LABEL: func.func @byte_strides(
// BYTE-STRIDES: tensor.extract_slice %{{.*}}[0, 0, 0, 2] [1, 1, 4, 2] [1, 1, 1, 1]
// BYTE-STRIDES-NOT: ggml.

//--- byte-strides.mlir
func.func @byte_strides(%logits: tensor<1x1x4x8xf32>) -> tensor<1x1x4x2xf32> {
  %probs = "ggml.soft_max"(%logits) <{
    operandSegmentSizes = array<i32: 1, 0, 0>,
    scale = 1.0 : f32, max_bias = 0.0 : f32
  }> {
    ggml.contiguous = true, ggml.nb = [4, 32, 128, 128], ggml.ne = [8, 4, 1, 1]
  } : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x8xf32>
  %columns = "ggml.view"(%probs) <{
    byte_offset = 8 : i64, byte_strides = [4, 32, 128, 128]
  }> {
    ggml.ne = [2, 4, 1, 1]
  } : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x2xf32>
  return %columns : tensor<1x1x4x2xf32>
}

// A view of a reshaped view: rows 1 to 3 start 32 bytes into the root, and
// the pair 40 bytes in, 8 into the reshape. The reshape does not state where
// it starts, so the pair is read from the rows, which do: their columns 2 and
// 3, rather than 40 bytes into the reshape.

// RESHAPED-VIEW-LABEL: func.func @reshaped_view(
// RESHAPED-VIEW: tensor.extract_slice %{{.*}}[8] [24] [1] : tensor<32xf32> to tensor<24xf32>
// RESHAPED-VIEW: %[[ROWS:.*]] = tensor.expand_shape {{.*}} into tensor<1x1x3x8xf32>
// RESHAPED-VIEW: tensor.extract_slice %[[ROWS]][0, 0, 0, 2] [1, 1, 1, 2] [1, 1, 1, 1] : tensor<1x1x3x8xf32> to tensor<2xf32>
// RESHAPED-VIEW-NOT: ggml.

//--- reshaped-view.mlir
func.func @reshaped_view(%logits: tensor<1x1x4x8xf32>) -> tensor<1x1x1x2xf32> {
  %probs = "ggml.soft_max"(%logits) <{
    operandSegmentSizes = array<i32: 1, 0, 0>,
    scale = 1.0 : f32, max_bias = 0.0 : f32
  }> {
    ggml.contiguous = true, ggml.nb = [4, 32, 128, 128], ggml.ne = [8, 4, 1, 1]
  } : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x8xf32>
  %rows = "ggml.view"(%probs) <{
    byte_offset = 32 : i64, byte_strides = [4, 32, 96, 96]
  }> {
    ggml.ne = [8, 3, 1, 1], ggml.nb = [4, 32, 96, 96],
    ggml.storage_offset = 32 : i64
  } : (tensor<1x1x4x8xf32>) -> tensor<1x1x3x8xf32>
  %flat = "ggml.reshape"(%rows) {
    ggml.contiguous = true, ggml.nb = [4, 96, 96, 96], ggml.ne = [24, 1, 1, 1]
  } : (tensor<1x1x3x8xf32>) -> tensor<1x1x1x24xf32>
  %pair = "ggml.view"(%flat) <{
    byte_offset = 40 : i64, byte_strides = [4, 8, 8, 8]
  }> {
    ggml.ne = [2, 1, 1, 1], ggml.nb = [4, 8, 8, 8]
  } : (tensor<1x1x1x24xf32>) -> tensor<1x1x1x2xf32>
  return %pair : tensor<1x1x1x2xf32>
}

// The same chain with the pair 42 bytes in: no dense value of the chain starts
// a whole number of elements before it, so the view is refused.

// UNALIGNED-VIEW: HIP lowering requires a view of a dense value whose extents, strides and offset are affine

//--- unaligned-view.mlir
func.func @unaligned_view(%logits: tensor<1x1x4x8xf32>) -> tensor<1x1x1x2xf32> {
  %probs = "ggml.soft_max"(%logits) <{
    operandSegmentSizes = array<i32: 1, 0, 0>,
    scale = 1.0 : f32, max_bias = 0.0 : f32
  }> {
    ggml.contiguous = true, ggml.nb = [4, 32, 128, 128], ggml.ne = [8, 4, 1, 1]
  } : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x8xf32>
  %rows = "ggml.view"(%probs) <{
    byte_offset = 32 : i64, byte_strides = [4, 32, 96, 96]
  }> {
    ggml.ne = [8, 3, 1, 1], ggml.nb = [4, 32, 96, 96],
    ggml.storage_offset = 32 : i64
  } : (tensor<1x1x4x8xf32>) -> tensor<1x1x3x8xf32>
  %flat = "ggml.reshape"(%rows) {
    ggml.contiguous = true, ggml.nb = [4, 96, 96, 96], ggml.ne = [24, 1, 1, 1]
  } : (tensor<1x1x3x8xf32>) -> tensor<1x1x1x24xf32>
  %pair = "ggml.view"(%flat) <{
    byte_offset = 42 : i64, byte_strides = [4, 8, 8, 8]
  }> {
    ggml.ne = [2, 1, 1, 1], ggml.nb = [4, 8, 8, 8]
  } : (tensor<1x1x1x24xf32>) -> tensor<1x1x1x2xf32>
  return %pair : tensor<1x1x1x2xf32>
}
