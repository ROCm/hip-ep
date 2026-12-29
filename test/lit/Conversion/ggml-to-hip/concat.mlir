// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// Rows joined along GGML's innermost dimension: the builtin tensor's last.

#a = #ggml.layout<ne = [3, 2, 1, 1], nb = [4, 12, 24, 24], offset = 0>
#b = #ggml.layout<ne = [5, 2, 1, 1], nb = [4, 20, 40, 40], offset = 0>
#ab = #ggml.layout<ne = [8, 2, 1, 1], nb = [4, 32, 64, 64], offset = 0>

// CHECK-LABEL: func.func @concat_rows(
// CHECK: tensor.concat dim(3)
// CHECK-SAME: (tensor<1x1x2x3xf32>, tensor<1x1x2x5xf32>) -> tensor<1x1x2x8xf32>
// CHECK-NOT: ggml.
func.func @concat_rows(%lhs: tensor<1x1x2x3xf32, #a>,
                       %rhs: tensor<1x1x2x5xf32, #b>)
    -> tensor<1x1x2x8xf32, #ab> {
  %joined = ggml.concat %lhs, %rhs {dimension = 0 : i64}
    : (tensor<1x1x2x3xf32, #a>, tensor<1x1x2x5xf32, #b>)
      -> tensor<1x1x2x8xf32, #ab>
  return %joined : tensor<1x1x2x8xf32, #ab>
}

// -----

// As many rows as the step has: the joined extent is still the parts' sum,
// whatever the count of rows.

#row = #ggml.layout<ne = [4, 1*s0, 1, 1], nb = [4, 16, 16*s0, 16*s0], offset = 0>
#rows = #ggml.layout<ne = [8, 1*s0, 1, 1], nb = [4, 32, 32*s0, 32*s0], offset = 0>

module attributes {ggml.symbols = [{inputs = [{dimension = 1 : i64, input = "lhs", scale = 1 : i64}], maximum = 64 : i64, minimum = 1 : i64, name = "s0", type = "index"}]} {
// CHECK-LABEL: func.func @concat_symbolic_rows(
// CHECK: tensor.concat dim(3)
// CHECK-SAME: (tensor<1x1x?x4xf32>, tensor<1x1x?x4xf32>) -> tensor<1x1x?x8xf32>
// CHECK-NOT: ggml.
func.func @concat_symbolic_rows(%lhs: tensor<1x1x?x4xf32, #row> {ggml.source_name = "lhs"},
                                %rhs: tensor<1x1x?x4xf32, #row>)
    -> tensor<1x1x?x8xf32, #rows> {
  %joined = ggml.concat %lhs, %rhs {dimension = 0 : i64}
    : (tensor<1x1x?x4xf32, #row>, tensor<1x1x?x4xf32, #row>)
      -> tensor<1x1x?x8xf32, #rows>
  return %joined : tensor<1x1x?x8xf32, #rows>
}
}

// -----

// Planes joined along GGML's outermost dimension: the builtin tensor's first.

#plane = #ggml.layout<ne = [2, 2, 1, 1], nb = [4, 8, 16, 16], offset = 0>
#planes = #ggml.layout<ne = [2, 2, 1, 2], nb = [4, 8, 16, 16], offset = 0>

// CHECK-LABEL: func.func @concat_planes(
// CHECK: tensor.concat dim(0)
// CHECK-SAME: -> tensor<2x1x2x2xf32>
func.func @concat_planes(%lhs: tensor<1x1x2x2xf32, #plane>,
                         %rhs: tensor<1x1x2x2xf32, #plane>)
    -> tensor<2x1x2x2xf32, #planes> {
  %joined = ggml.concat %lhs, %rhs {dimension = 3 : i64}
    : (tensor<1x1x2x2xf32, #plane>, tensor<1x1x2x2xf32, #plane>)
      -> tensor<2x1x2x2xf32, #planes>
  return %joined : tensor<2x1x2x2xf32, #planes>
}

// -----

// A window's past rows and the step's new ones, both varying, joined: the
// joined extent is the two counts' sum, an offset included.

#past = #ggml.layout<ne = [4, 1*s0, 1, 1], nb = [4, 16, 16*s0, 16*s0], offset = 0>
#new = #ggml.layout<ne = [4, 2*s1 + -1, 1, 1], nb = [4, 16, 32*s1 + -16, 32*s1 + -16], offset = 0>
#window = #ggml.layout<ne = [4, 1*s0 + 2*s1 + -1, 1, 1], nb = [4, 16, 16*s0 + 32*s1 + -16, 16*s0 + 32*s1 + -16], offset = 0>

module attributes {ggml.symbols = [{inputs = [{dimension = 1 : i64, input = "past", scale = 1 : i64}], maximum = 64 : i64, minimum = 1 : i64, name = "s0", type = "index"}, {maximum = 64 : i64, minimum = 1 : i64, name = "s1", type = "index"}]} {
// CHECK-LABEL: func.func @concat_varying_rows(
// CHECK: tensor.concat dim(2)
// CHECK-SAME: (tensor<1x1x?x4xf32>, tensor<1x1x?x4xf32>) -> tensor<1x1x?x4xf32>
// CHECK-NOT: ggml.
func.func @concat_varying_rows(%past: tensor<1x1x?x4xf32, #past> {ggml.source_name = "past"},
                               %new: tensor<1x1x?x4xf32, #new>)
    -> tensor<1x1x?x4xf32, #window> {
  %joined = ggml.concat %past, %new {dimension = 1 : i64}
    : (tensor<1x1x?x4xf32, #past>, tensor<1x1x?x4xf32, #new>)
      -> tensor<1x1x?x4xf32, #window>
  return %joined : tensor<1x1x?x4xf32, #window>
}
}
