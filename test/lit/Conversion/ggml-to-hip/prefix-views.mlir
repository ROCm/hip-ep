// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt %t/row-prefix.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=ROW-PREFIX
// RUN: hip-mlir-opt %t/leading-rows.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=LEADING-ROWS
// RUN: not hip-mlir-opt %t/regrouped.mlir --hip-add-context-arg --convert-ggml-to-hip 2>&1 | FileCheck %s --check-prefix=REGROUPED
// RUN: not hip-mlir-opt %t/every-plane.mlir --hip-add-context-arg --convert-ggml-to-hip 2>&1 | FileCheck %s --check-prefix=EVERY-PLANE

// Views of fewer elements than their input, from its first element. One
// that walks the input's own strides (a sort's first k indices of each row)
// is a slice of the input from zero.

// ROW-PREFIX-LABEL: func.func @row_prefix(
// ROW-PREFIX: tensor.extract_slice %{{.*}}[0, 0, 0, 0] [1, 1, 4, 2] [1, 1, 1, 1]
// ROW-PREFIX-NOT: ggml.

//--- row-prefix.mlir
func.func @row_prefix(%input: tensor<1x1x4x8xf32>) -> tensor<1x1x4x2xf32> {
  %prefix = "ggml.view"(%input) <{
    byte_offset = 0 : i64, byte_strides = [4, 32, 128, 128]
  }> {
    ggml.contiguous = false, ggml.nb = [4, 32, 128, 128], ggml.ne = [2, 4, 1, 1]
  } : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x2xf32>
  return %prefix : tensor<1x1x4x2xf32>
}

// One that reads the input's leading elements one after another is a slice
// where those are whole rows of the input's first plane: here its first two.

// LEADING-ROWS-LABEL: func.func @leading_rows(
// LEADING-ROWS: tensor.extract_slice %{{.*}}[0, 0, 0, 0] [1, 1, 2, 8] [1, 1, 1, 1]
// LEADING-ROWS-NOT: ggml.

//--- leading-rows.mlir
func.func @leading_rows(%input: tensor<1x1x4x8xf32>) -> tensor<1x1x2x8xf32> {
  %rows = "ggml.view"(%input) <{
    byte_offset = 0 : i64, byte_strides = [4, 32, 64, 64]
  }> {
    ggml.contiguous = true, ggml.nb = [4, 32, 64, 64], ggml.ne = [8, 2, 1, 1]
  } : (tensor<1x1x4x8xf32>) -> tensor<1x1x2x8xf32>
  return %rows : tensor<1x1x2x8xf32>
}

// The input's first eight elements read as four rows of two are its first row
// regrouped, not the first two elements of each of its rows: no slice of it.
// Such a split is left to ggml-hip.

// REGROUPED: failed to legalize operation 'ggml.view'

//--- regrouped.mlir
func.func @regrouped(%input: tensor<1x1x4x8xf32>) -> tensor<1x1x4x2xf32> {
  %regrouped = "ggml.view"(%input) <{
    byte_offset = 0 : i64, byte_strides = [4, 8, 32, 32]
  }> {
    ggml.contiguous = true, ggml.nb = [4, 8, 32, 32], ggml.ne = [2, 4, 1, 1]
  } : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x2xf32>
  return %regrouped : tensor<1x1x4x2xf32>
}

// Nor are the first two rows of each of two planes the input's leading rows.

// EVERY-PLANE: failed to legalize operation 'ggml.view'

//--- every-plane.mlir
func.func @every_plane(%input: tensor<1x2x4x8xf32>) -> tensor<1x2x2x8xf32> {
  %rows = "ggml.view"(%input) <{
    byte_offset = 0 : i64, byte_strides = [4, 32, 64, 128]
  }> {
    ggml.contiguous = true, ggml.nb = [4, 32, 64, 128], ggml.ne = [8, 2, 2, 1]
  } : (tensor<1x2x4x8xf32>) -> tensor<1x2x2x8xf32>
  return %rows : tensor<1x2x2x8xf32>
}
