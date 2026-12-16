// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-decompose-pow --split-input-file %s | FileCheck %s

// A hip.pow with a constant exponent that the shared rule computes exactly
// becomes hip.mul, hip.sqrt and hip.reciprocal; every other pow stays.

// -----

// CHECK-LABEL: func.func @pow_2
// CHECK-NOT: hip.pow
// CHECK: hip.mul({{.*}}) ins(%[[X:.*]], %[[X]] : tensor<4x8xf32>, tensor<4x8xf32>) outs(%[[E:.*]] : tensor<4x8xf32>)
func.func @pow_2(%ctx: !hip.context, %X: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %E = tensor.empty() : tensor<4x8xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf32>) outs(%E : tensor<4x8xf32>) {exponent = 2.0 : f64} : tensor<4x8xf32>
  return %Y : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @pow_3
// CHECK-NOT: hip.pow
// CHECK: %[[M:.*]] = hip.mul
// CHECK: hip.mul({{.*}}) ins(%[[M]], %{{.*}} :
// CHECK-NOT: hip.mul
func.func @pow_3(%ctx: !hip.context, %X: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %E = tensor.empty() : tensor<4x8xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf32>) outs(%E : tensor<4x8xf32>) {exponent = 3.0 : f64} : tensor<4x8xf32>
  return %Y : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @pow_16
// CHECK-NOT: hip.pow
// CHECK-COUNT-15: hip.mul
// CHECK-NOT: hip.mul
func.func @pow_16(%ctx: !hip.context, %X: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %E = tensor.empty() : tensor<4x8xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf32>) outs(%E : tensor<4x8xf32>) {exponent = 16.0 : f64} : tensor<4x8xf32>
  return %Y : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @pow_neg_1
// CHECK-NOT: hip.pow
// CHECK-NOT: hip.mul
// CHECK: hip.reciprocal({{.*}}) ins(%{{.*}} : tensor<4x8xf32>)
func.func @pow_neg_1(%ctx: !hip.context, %X: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %E = tensor.empty() : tensor<4x8xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf32>) outs(%E : tensor<4x8xf32>) {exponent = -1.0 : f64} : tensor<4x8xf32>
  return %Y : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @pow_neg_2
// CHECK-NOT: hip.pow
// CHECK: %[[M:.*]] = hip.mul
// CHECK: hip.reciprocal({{.*}}) ins(%[[M]] :
func.func @pow_neg_2(%ctx: !hip.context, %X: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %E = tensor.empty() : tensor<4x8xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf32>) outs(%E : tensor<4x8xf32>) {exponent = -2.0 : f64} : tensor<4x8xf32>
  return %Y : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @pow_neg_3
// CHECK-NOT: hip.pow
// CHECK: hip.mul
// CHECK: %[[M:.*]] = hip.mul
// CHECK: hip.reciprocal({{.*}}) ins(%[[M]] :
func.func @pow_neg_3(%ctx: !hip.context, %X: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %E = tensor.empty() : tensor<4x8xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf32>) outs(%E : tensor<4x8xf32>) {exponent = -3.0 : f64} : tensor<4x8xf32>
  return %Y : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @pow_neg_16
// CHECK-NOT: hip.pow
// CHECK-COUNT-15: hip.mul
// CHECK: hip.reciprocal
func.func @pow_neg_16(%ctx: !hip.context, %X: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %E = tensor.empty() : tensor<4x8xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf32>) outs(%E : tensor<4x8xf32>) {exponent = -16.0 : f64} : tensor<4x8xf32>
  return %Y : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @pow_half
// CHECK-NOT: hip.pow
// CHECK: hip.sqrt({{.*}}) ins(%{{.*}} : tensor<4x8xf32>)
func.func @pow_half(%ctx: !hip.context, %X: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %E = tensor.empty() : tensor<4x8xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf32>) outs(%E : tensor<4x8xf32>) {exponent = 0.5 : f64} : tensor<4x8xf32>
  return %Y : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @pow_neg_half
// CHECK-NOT: hip.pow
// CHECK: %[[S:.*]] = hip.sqrt
// CHECK: hip.reciprocal({{.*}}) ins(%[[S]] :
func.func @pow_neg_half(%ctx: !hip.context, %X: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %E = tensor.empty() : tensor<4x8xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf32>) outs(%E : tensor<4x8xf32>) {exponent = -0.5 : f64} : tensor<4x8xf32>
  return %Y : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @pow_1
// CHECK-NOT: hip.{{[a-z_]+}}(
// CHECK: return %arg1
func.func @pow_1(%ctx: !hip.context, %arg1: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %E = tensor.empty() : tensor<4x8xf32>
  %Y = hip.pow(%ctx) ins(%arg1 : tensor<4x8xf32>) outs(%E : tensor<4x8xf32>) {exponent = 1.0 : f64} : tensor<4x8xf32>
  return %Y : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @pow_neg_2_dynamic
// CHECK-SAME: %[[X:[a-zA-Z0-9_]+]]: tensor<?x8xf32>
// CHECK: %[[O:.*]] = tensor.empty(%{{.*}}) : tensor<?x8xf32>
// CHECK: %[[D:.*]] = tensor.dim %[[X]]
// CHECK: %[[E:.*]] = tensor.empty(%[[D]]) : tensor<?x8xf32>
// CHECK: %[[M:.*]] = hip.mul({{.*}}) ins(%[[X]], %[[X]] : tensor<?x8xf32>, tensor<?x8xf32>) outs(%[[E]] :
// CHECK: hip.reciprocal({{.*}}) ins(%[[M]] : tensor<?x8xf32>) outs(%[[O]] :
func.func @pow_neg_2_dynamic(%ctx: !hip.context, %X: tensor<?x8xf32>) -> tensor<?x8xf32> {
  %c0 = arith.constant 0 : index
  %D = tensor.dim %X, %c0 : tensor<?x8xf32>
  %E = tensor.empty(%D) : tensor<?x8xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<?x8xf32>) outs(%E : tensor<?x8xf32>) {exponent = -2.0 : f64} : tensor<?x8xf32>
  return %Y : tensor<?x8xf32>
}

// -----

// CHECK-LABEL: func.func @pow_3_i32
// CHECK-NOT: hip.pow
// CHECK: hip.mul
// CHECK: hip.mul
// CHECK-NOT: hip.mul
func.func @pow_3_i32(%ctx: !hip.context, %X: tensor<4xi32>) -> tensor<4xi32> {
  %E = tensor.empty() : tensor<4xi32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4xi32>) outs(%E : tensor<4xi32>) {exponent = 3.0 : f64} : tensor<4xi32>
  return %Y : tensor<4xi32>
}

// -----

// CHECK-LABEL: func.func @pow_half_rank5
// CHECK-NOT: hip.pow
// CHECK: hip.sqrt({{.*}}) ins(%{{.*}} : tensor<1x2x3x4x5xf32>)
func.func @pow_half_rank5(%ctx: !hip.context, %X: tensor<1x2x3x4x5xf32>) -> tensor<1x2x3x4x5xf32> {
  %E = tensor.empty() : tensor<1x2x3x4x5xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<1x2x3x4x5xf32>) outs(%E : tensor<1x2x3x4x5xf32>) {exponent = 0.5 : f64} : tensor<1x2x3x4x5xf32>
  return %Y : tensor<1x2x3x4x5xf32>
}

// -----

// CHECK-LABEL: func.func @pow_neg_1_rank5
// CHECK-NOT: hip.pow
// CHECK: hip.reciprocal({{.*}}) ins(%{{.*}} : tensor<1x2x3x4x5xf32>)
func.func @pow_neg_1_rank5(%ctx: !hip.context, %X: tensor<1x2x3x4x5xf32>) -> tensor<1x2x3x4x5xf32> {
  %E = tensor.empty() : tensor<1x2x3x4x5xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<1x2x3x4x5xf32>) outs(%E : tensor<1x2x3x4x5xf32>) {exponent = -1.0 : f64} : tensor<1x2x3x4x5xf32>
  return %Y : tensor<1x2x3x4x5xf32>
}

// -----

// CHECK-LABEL: func.func @pow_0
// CHECK: hip.pow
// CHECK-SAME: {exponent = 0.000000e+00 : f64}
// CHECK-NOT: hip.mul
// CHECK-NOT: hip.reciprocal
func.func @pow_0(%ctx: !hip.context, %X: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %E = tensor.empty() : tensor<4x8xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf32>) outs(%E : tensor<4x8xf32>) {exponent = 0.0 : f64} : tensor<4x8xf32>
  return %Y : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @pow_17
// CHECK: hip.pow
// CHECK-SAME: {exponent = 1.700000e+01 : f64}
// CHECK-NOT: hip.mul
// CHECK-NOT: hip.reciprocal
func.func @pow_17(%ctx: !hip.context, %X: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %E = tensor.empty() : tensor<4x8xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf32>) outs(%E : tensor<4x8xf32>) {exponent = 17.0 : f64} : tensor<4x8xf32>
  return %Y : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @pow_neg_17
// CHECK: hip.pow
// CHECK-SAME: {exponent = -1.700000e+01 : f64}
// CHECK-NOT: hip.mul
// CHECK-NOT: hip.reciprocal
func.func @pow_neg_17(%ctx: !hip.context, %X: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %E = tensor.empty() : tensor<4x8xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf32>) outs(%E : tensor<4x8xf32>) {exponent = -17.0 : f64} : tensor<4x8xf32>
  return %Y : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @pow_2_5
// CHECK: hip.pow
// CHECK-SAME: {exponent = 2.500000e+00 : f64}
// CHECK-NOT: hip.mul
// CHECK-NOT: hip.reciprocal
func.func @pow_2_5(%ctx: !hip.context, %X: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %E = tensor.empty() : tensor<4x8xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf32>) outs(%E : tensor<4x8xf32>) {exponent = 2.5 : f64} : tensor<4x8xf32>
  return %Y : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @pow_neg_2_5
// CHECK: hip.pow
// CHECK-SAME: {exponent = -2.500000e+00 : f64}
// CHECK-NOT: hip.mul
// CHECK-NOT: hip.reciprocal
func.func @pow_neg_2_5(%ctx: !hip.context, %X: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %E = tensor.empty() : tensor<4x8xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf32>) outs(%E : tensor<4x8xf32>) {exponent = -2.5 : f64} : tensor<4x8xf32>
  return %Y : tensor<4x8xf32>
}

// -----

// An integer element type cannot take hip.reciprocal.

// CHECK-LABEL: func.func @pow_neg_2_i32
// CHECK: hip.pow
// CHECK-SAME: {exponent = -2.000000e+00 : f64}
// CHECK-NOT: hip.mul
// CHECK-NOT: hip.reciprocal
func.func @pow_neg_2_i32(%ctx: !hip.context, %X: tensor<4xi32>) -> tensor<4xi32> {
  %E = tensor.empty() : tensor<4xi32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4xi32>) outs(%E : tensor<4xi32>) {exponent = -2.0 : f64} : tensor<4xi32>
  return %Y : tensor<4xi32>
}

// -----

// Input and result types differ.

// CHECK-LABEL: func.func @pow_type_change
// CHECK: hip.pow
// CHECK-SAME: {exponent = 2.000000e+00 : f64}
// CHECK-NOT: hip.mul
func.func @pow_type_change(%ctx: !hip.context, %X: tensor<?x8xf32>) -> tensor<4x8xf32> {
  %E = tensor.empty() : tensor<4x8xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<?x8xf32>) outs(%E : tensor<4x8xf32>) {exponent = 2.0 : f64} : tensor<4x8xf32>
  return %Y : tensor<4x8xf32>
}

// -----

// The memref form is left alone.

// CHECK-LABEL: func.func @pow_memref
// CHECK: hip.pow
// CHECK-SAME: {exponent = 2.000000e+00 : f64}
// CHECK-NOT: hip.mul
func.func @pow_memref(%ctx: !hip.context, %X: memref<4x8xf32>, %Y: memref<4x8xf32>) {
  hip.pow(%ctx) ins(%X : memref<4x8xf32>) outs(%Y : memref<4x8xf32>) {exponent = 2.0 : f64}
  return
}

// -----

// hip.mul takes rank <= 4, so a multiply at rank 5 keeps hip.pow.

// CHECK-LABEL: func.func @pow_2_rank5
// CHECK: hip.pow
// CHECK-SAME: {exponent = 2.000000e+00 : f64}
// CHECK-NOT: hip.mul
// CHECK-NOT: hip.reciprocal
func.func @pow_2_rank5(%ctx: !hip.context, %X: tensor<1x2x3x4x5xf32>) -> tensor<1x2x3x4x5xf32> {
  %E = tensor.empty() : tensor<1x2x3x4x5xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<1x2x3x4x5xf32>) outs(%E : tensor<1x2x3x4x5xf32>) {exponent = 2.0 : f64} : tensor<1x2x3x4x5xf32>
  return %Y : tensor<1x2x3x4x5xf32>
}

// -----

// CHECK-LABEL: func.func @pow_neg_2_rank5
// CHECK: hip.pow
// CHECK-SAME: {exponent = -2.000000e+00 : f64}
// CHECK-NOT: hip.mul
// CHECK-NOT: hip.reciprocal
func.func @pow_neg_2_rank5(%ctx: !hip.context, %X: tensor<1x2x3x4x5xf32>) -> tensor<1x2x3x4x5xf32> {
  %E = tensor.empty() : tensor<1x2x3x4x5xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<1x2x3x4x5xf32>) outs(%E : tensor<1x2x3x4x5xf32>) {exponent = -2.0 : f64} : tensor<1x2x3x4x5xf32>
  return %Y : tensor<1x2x3x4x5xf32>
}

// -----

// f64 has no hip.mul, hip.sqrt or hip.reciprocal kernel, so hip.pow stays.

// CHECK-LABEL: func.func @pow_2_f64
// CHECK: hip.pow
// CHECK-SAME: {exponent = 2.000000e+00 : f64}
// CHECK-NOT: hip.mul
// CHECK-NOT: hip.sqrt
// CHECK-NOT: hip.reciprocal
func.func @pow_2_f64(%ctx: !hip.context, %X: tensor<4x8xf64>) -> tensor<4x8xf64> {
  %E = tensor.empty() : tensor<4x8xf64>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf64>) outs(%E : tensor<4x8xf64>) {exponent = 2.0 : f64} : tensor<4x8xf64>
  return %Y : tensor<4x8xf64>
}

// -----

// f64 has no hip.mul, hip.sqrt or hip.reciprocal kernel, so hip.pow stays.

// CHECK-LABEL: func.func @pow_neg_1_f64
// CHECK: hip.pow
// CHECK-SAME: {exponent = -1.000000e+00 : f64}
// CHECK-NOT: hip.mul
// CHECK-NOT: hip.sqrt
// CHECK-NOT: hip.reciprocal
func.func @pow_neg_1_f64(%ctx: !hip.context, %X: tensor<4x8xf64>) -> tensor<4x8xf64> {
  %E = tensor.empty() : tensor<4x8xf64>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf64>) outs(%E : tensor<4x8xf64>) {exponent = -1.0 : f64} : tensor<4x8xf64>
  return %Y : tensor<4x8xf64>
}

// -----

// f64 has no hip.mul, hip.sqrt or hip.reciprocal kernel, so hip.pow stays.

// CHECK-LABEL: func.func @pow_half_f64
// CHECK: hip.pow
// CHECK-SAME: {exponent = 5.000000e-01 : f64}
// CHECK-NOT: hip.mul
// CHECK-NOT: hip.sqrt
// CHECK-NOT: hip.reciprocal
func.func @pow_half_f64(%ctx: !hip.context, %X: tensor<4x8xf64>) -> tensor<4x8xf64> {
  %E = tensor.empty() : tensor<4x8xf64>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf64>) outs(%E : tensor<4x8xf64>) {exponent = 0.5 : f64} : tensor<4x8xf64>
  return %Y : tensor<4x8xf64>
}
