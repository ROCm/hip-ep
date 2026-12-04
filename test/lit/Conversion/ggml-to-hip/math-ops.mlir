// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// GGML's other elementwise functions: SQR as x * x, SQRT, LOG, and the UNARY
// kinds sign, ReLU, GELU (tanh and exact), floor and ceil.

#x = #ggml.layout<ne = [8, 2, 1, 1], nb = [4, 32, 64, 64], offset = 0>

// CHECK-LABEL: func.func @functions(
// CHECK: hip.mul
// CHECK: hip.sqrt
// CHECK: hip.log
// CHECK: hip.sign
// CHECK: hip.leaky_relu
// CHECK-SAME: alpha = 0.000000e+00
// CHECK: hip.gelu
// CHECK-SAME: approximate = "tanh"
// The exact GELU is hip.gelu's default, approximate = "none".
// CHECK: hip.gelu(%arg0) ins(%{{[0-9]+}} : tensor<1x1x2x8xf32>) outs(%{{[0-9]+}} : tensor<1x1x2x8xf32>) : tensor<1x1x2x8xf32>
// CHECK: hip.floor
// CHECK: hip.ceil
// CHECK-NOT: ggml.
func.func @functions(%x: tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x> {
  %0 = ggml.sqr %x : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  %1 = ggml.sqrt %0 : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  %2 = ggml.log %1 : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  %3 = ggml.unary %2 {unary_kind = #ggml.unary_kind<sign>}
    : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  %4 = ggml.unary %3 {unary_kind = #ggml.unary_kind<relu>}
    : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  %5 = ggml.unary %4 {unary_kind = #ggml.unary_kind<gelu>}
    : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  %6 = ggml.unary %5 {unary_kind = #ggml.unary_kind<gelu_erf>}
    : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  %7 = ggml.unary %6 {unary_kind = #ggml.unary_kind<floor>}
    : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  %8 = ggml.unary %7 {unary_kind = #ggml.unary_kind<ceil>}
    : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  return %8 : tensor<1x1x2x8xf32, #x>
}

// -----

// Whole rows pooled (llama.cpp's windows the width of the row): the windows a
// trailing axis, reduced to their maximum or their mean.

#rows = #ggml.layout<ne = [8, 2, 1, 1], nb = [4, 32, 64, 64], offset = 0>
#pooled = #ggml.layout<ne = [2, 2, 1, 1], nb = [4, 8, 16, 16], offset = 0>

// CHECK-LABEL: func.func @pool(
// CHECK: tensor.expand_shape
// CHECK-SAME: tensor<1x1x2x8xf32> into tensor<1x1x2x2x4xf32>
// CHECK: hip.reduce_max
// CHECK: hip.reduce_mean
func.func @pool(%x: tensor<1x1x2x8xf32, #rows>)
    -> (tensor<1x1x2x2xf32, #pooled>, tensor<1x1x2x2xf32, #pooled>) {
  %max = ggml.pool_1d %x {pool_kind = #ggml.pool_kind<maximum>, kernel = 4 : i64,
                          stride = 4 : i64, padding = 0 : i64}
    : (tensor<1x1x2x8xf32, #rows>) -> tensor<1x1x2x2xf32, #pooled>
  %avg = ggml.pool_1d %x {pool_kind = #ggml.pool_kind<average>, kernel = 4 : i64,
                          stride = 4 : i64, padding = 0 : i64}
    : (tensor<1x1x2x8xf32, #rows>) -> tensor<1x1x2x2xf32, #pooled>
  return %max, %avg : tensor<1x1x2x2xf32, #pooled>, tensor<1x1x2x2xf32, #pooled>
}
