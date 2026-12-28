// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The views llama.cpp takes of a fused QKV projection's rows [20, T]: the
// query heads (three of four values each, from column 0), the key head (from
// column 12) and the value head (from column 16), and the value head's two
// dimensions read as one (a view of a view, its offset measured from the
// projection as GGML records it).
//
// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// Heads that step by a whole head's span read one dimension of the rows
// together: a slice of 12 columns, then the heads.
// CHECK-LABEL: func.func @qkv(
// CHECK-SAME: %[[ROWS:[a-z0-9]+]]: tensor<1x1x4x20xf32>
// CHECK: %[[Q:.*]] = tensor.extract_slice %[[ROWS]][0, 0, 0, 0] [1, 1, 4, 12] [1, 1, 1, 1]
// CHECK: tensor.expand_shape %[[Q]] {{\[}}[0, 1], [2, 3]] {{.*}} into tensor<1x4x3x4xf32>
// CHECK: tensor.extract_slice %[[ROWS]][0, 0, 0, 12] [1, 1, 4, 4] [1, 1, 1, 1]
// The value head's view reads the rows from column 16, not from 32.
// CHECK: tensor.extract_slice %[[ROWS]][0, 0, 0, 16] [1, 1, 4, 4] [1, 1, 1, 1]
// CHECK-NOT: ggml.
func.func @qkv(%rows: tensor<1x1x4x20xf32> {
                  ggml.contiguous = true, ggml.nb = [4, 80, 320, 320],
                  ggml.ne = [20, 4, 1, 1]})
    -> (tensor<1x4x3x4xf32>, tensor<1x4x1x4xf32>, tensor<1x1x4x4xf32>) {
  %q = "ggml.view"(%rows) <{
    byte_offset = 0 : i64, byte_strides = [4, 16, 80, 320]
  }> {
    ggml.contiguous = false, ggml.nb = [4, 16, 80, 320], ggml.ne = [4, 3, 4, 1]
  } : (tensor<1x1x4x20xf32>) -> tensor<1x4x3x4xf32>
  %k = "ggml.view"(%rows) <{
    byte_offset = 48 : i64, byte_strides = [4, 16, 80, 320]
  }> {
    ggml.contiguous = false, ggml.nb = [4, 16, 80, 320], ggml.ne = [4, 1, 4, 1],
    ggml.storage_offset = 48 : i64
  } : (tensor<1x1x4x20xf32>) -> tensor<1x4x1x4xf32>
  %v = "ggml.view"(%rows) <{
    byte_offset = 64 : i64, byte_strides = [4, 16, 80, 320]
  }> {
    ggml.contiguous = false, ggml.nb = [4, 16, 80, 320], ggml.ne = [4, 1, 4, 1],
    ggml.storage_offset = 64 : i64
  } : (tensor<1x1x4x20xf32>) -> tensor<1x4x1x4xf32>
  %v2 = "ggml.view"(%v) <{
    byte_offset = 64 : i64, byte_strides = [4, 80, 320, 320]
  }> {
    ggml.contiguous = false, ggml.nb = [4, 80, 320, 320], ggml.ne = [4, 4, 1, 1],
    ggml.storage_offset = 64 : i64
  } : (tensor<1x4x1x4xf32>) -> tensor<1x1x4x4xf32>
  return %q, %k, %v2 : tensor<1x4x3x4xf32>, tensor<1x4x1x4xf32>, tensor<1x1x4x4xf32>
}
