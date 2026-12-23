// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-normalize --split-input-file %s | FileCheck %s

// A hip.pow with a constant exponent that the pass computes exactly becomes
// multiplies by squaring, hip.sqrt, hip.reciprocal or a fill of ones; every
// other pow stays. The last op writes into the pow's destination.

// -----

// CHECK-LABEL: func.func @pow_2
// CHECK-SAME: %[[X:[a-zA-Z0-9_]+]]: tensor<4x8xf32>
// CHECK-NOT: hip.pow
// CHECK: %[[E:.*]] = tensor.empty() : tensor<4x8xf32>
// CHECK: hip.mul({{.*}}) ins(%[[X]], %[[X]] : tensor<4x8xf32>, tensor<4x8xf32>) outs(%[[E]] : tensor<4x8xf32>)
// CHECK-NOT: hip.mul
func.func @pow_2(%ctx: !hip.context, %X: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %E = tensor.empty() : tensor<4x8xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf32>) outs(%E : tensor<4x8xf32>) {exponent = 2.0 : f64} : tensor<4x8xf32>
  return %Y : tensor<4x8xf32>
}

// -----

// x^3 = (x*x)*x.

// CHECK-LABEL: func.func @pow_3
// CHECK-SAME: %[[X:[a-zA-Z0-9_]+]]: tensor<4x8xf32>
// CHECK-NOT: hip.pow
// CHECK: %[[E:.*]] = tensor.empty() : tensor<4x8xf32>
// CHECK: %[[S:.*]] = hip.mul({{.*}}) ins(%[[X]], %[[X]] :
// CHECK: %[[R:.*]] = hip.mul({{.*}}) ins(%[[S]], %[[X]] : {{.*}}) outs(%[[E]] :
// CHECK-NOT: hip.mul
// CHECK: return %[[R]]
func.func @pow_3(%ctx: !hip.context, %X: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %E = tensor.empty() : tensor<4x8xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf32>) outs(%E : tensor<4x8xf32>) {exponent = 3.0 : f64} : tensor<4x8xf32>
  return %Y : tensor<4x8xf32>
}

// -----

// x^5 = ((x*x)^2)*x: two squarings and one multiply.

// CHECK-LABEL: func.func @pow_5
// CHECK-SAME: %[[X:[a-zA-Z0-9_]+]]: tensor<4x8xf32>
// CHECK-NOT: hip.pow
// CHECK: %[[S:.*]] = hip.mul({{.*}}) ins(%[[X]], %[[X]] :
// CHECK: %[[Q:.*]] = hip.mul({{.*}}) ins(%[[S]], %[[S]] :
// CHECK: %[[R:.*]] = hip.mul({{.*}}) ins(%[[Q]], %[[X]] :
// CHECK-NOT: hip.mul
// CHECK: return %[[R]]
func.func @pow_5(%ctx: !hip.context, %X: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %E = tensor.empty() : tensor<4x8xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf32>) outs(%E : tensor<4x8xf32>) {exponent = 5.0 : f64} : tensor<4x8xf32>
  return %Y : tensor<4x8xf32>
}

// -----

// x^6 = ((x*x)*x)^2.

// CHECK-LABEL: func.func @pow_6
// CHECK-SAME: %[[X:[a-zA-Z0-9_]+]]: tensor<4x8xf32>
// CHECK-NOT: hip.pow
// CHECK: %[[S:.*]] = hip.mul({{.*}}) ins(%[[X]], %[[X]] :
// CHECK: %[[C:.*]] = hip.mul({{.*}}) ins(%[[S]], %[[X]] :
// CHECK: %[[R:.*]] = hip.mul({{.*}}) ins(%[[C]], %[[C]] :
// CHECK-NOT: hip.mul
// CHECK: return %[[R]]
func.func @pow_6(%ctx: !hip.context, %X: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %E = tensor.empty() : tensor<4x8xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf32>) outs(%E : tensor<4x8xf32>) {exponent = 6.0 : f64} : tensor<4x8xf32>
  return %Y : tensor<4x8xf32>
}

// -----

// x^16 is four squarings.

// CHECK-LABEL: func.func @pow_16
// CHECK-SAME: %[[X:[a-zA-Z0-9_]+]]: tensor<4x8xf32>
// CHECK-NOT: hip.pow
// CHECK: %[[E:.*]] = tensor.empty() : tensor<4x8xf32>
// CHECK: %[[S1:.*]] = hip.mul({{.*}}) ins(%[[X]], %[[X]] :
// CHECK: %[[S2:.*]] = hip.mul({{.*}}) ins(%[[S1]], %[[S1]] :
// CHECK: %[[S3:.*]] = hip.mul({{.*}}) ins(%[[S2]], %[[S2]] :
// CHECK: %[[S4:.*]] = hip.mul({{.*}}) ins(%[[S3]], %[[S3]] : {{.*}}) outs(%[[E]] :
// CHECK-NOT: hip.mul
// CHECK: return %[[S4]]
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

// x^-3 = 1 / ((x*x)*x).

// CHECK-LABEL: func.func @pow_neg_3
// CHECK-SAME: %[[X:[a-zA-Z0-9_]+]]: tensor<4x8xf32>
// CHECK-NOT: hip.pow
// CHECK: %[[E:.*]] = tensor.empty() : tensor<4x8xf32>
// CHECK: %[[S:.*]] = hip.mul({{.*}}) ins(%[[X]], %[[X]] :
// CHECK: %[[C:.*]] = hip.mul({{.*}}) ins(%[[S]], %[[X]] :
// CHECK-NOT: hip.mul
// CHECK: %[[R:.*]] = hip.reciprocal({{.*}}) ins(%[[C]] : tensor<4x8xf32>) outs(%[[E]] :
// CHECK: return %[[R]]
func.func @pow_neg_3(%ctx: !hip.context, %X: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %E = tensor.empty() : tensor<4x8xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf32>) outs(%E : tensor<4x8xf32>) {exponent = -3.0 : f64} : tensor<4x8xf32>
  return %Y : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @pow_neg_16
// CHECK-NOT: hip.pow
// CHECK-COUNT-4: hip.mul
// CHECK-NOT: hip.mul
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

// x^0 is a fill of ones: a rank-0 one expanded into the pow's destination.
// A rank of 2 or more packs to rank 1 around the hip.expand, which takes any
// rank this way.

// CHECK-LABEL: func.func @pow_0
// CHECK-SAME: %[[CTX:[a-zA-Z0-9_]+]]: !hip.context
// CHECK-NOT: hip.pow
// CHECK-DAG: %[[E:.*]] = tensor.empty() : tensor<4x8xf32>
// CHECK-DAG: %[[ONE:.*]] = hip.constant {value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK-DAG: %[[SHAPE:.*]] = arith.constant dense<32> : tensor<1xi64>
// CHECK: %[[FLAT:.*]] = tensor.collapse_shape %[[E]] {{\[\[}}0, 1{{\]\]}} : tensor<4x8xf32> into tensor<32xf32>
// CHECK: %[[F:.*]] = hip.expand(%[[CTX]]) ins(%[[ONE]], %[[SHAPE]] : tensor<f32>, tensor<1xi64>) outs(%[[FLAT]] : tensor<32xf32>)
// CHECK: %[[R:.*]] = tensor.expand_shape %[[F]] {{\[\[}}0, 1{{\]\]}} output_shape [4, 8] : tensor<32xf32> into tensor<4x8xf32>
// CHECK: return %[[R]]
func.func @pow_0(%ctx: !hip.context, %X: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %E = tensor.empty() : tensor<4x8xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4x8xf32>) outs(%E : tensor<4x8xf32>) {exponent = 0.0 : f64} : tensor<4x8xf32>
  return %Y : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @pow_0_i32
// CHECK-NOT: hip.pow
// CHECK-DAG: %[[ONE:.*]] = hip.constant {value = dense<1> : tensor<i32>} : tensor<i32>
// CHECK: hip.expand({{.*}}) ins(%[[ONE]], %{{.*}} : tensor<i32>, tensor<1xi64>) outs(%{{.*}} : tensor<4xi32>)
func.func @pow_0_i32(%ctx: !hip.context, %X: tensor<4xi32>) -> tensor<4xi32> {
  %E = tensor.empty() : tensor<4xi32>
  %Y = hip.pow(%ctx) ins(%X : tensor<4xi32>) outs(%E : tensor<4xi32>) {exponent = 0.0 : f64} : tensor<4xi32>
  return %Y : tensor<4xi32>
}

// -----

// The element count of a dynamic fill is the product of the destination dims.

// CHECK-LABEL: func.func @pow_0_dynamic
// CHECK-SAME: %[[X:[a-zA-Z0-9_]+]]: tensor<?x8xf16>
// CHECK-NOT: hip.pow
// CHECK-DAG: %[[ONE:.*]] = hip.constant {value = dense<1.000000e+00> : tensor<f16>} : tensor<f16>
// CHECK-DAG: %[[E:.*]] = tensor.empty(%{{.*}}) : tensor<?x8xf16>
// CHECK-DAG: %[[C8:.*]] = arith.constant 8 : index
// CHECK: %[[D:.*]] = tensor.dim %[[E]], %{{.*}} : tensor<?x8xf16>
// CHECK: %[[FLAT:.*]] = tensor.collapse_shape %[[E]] {{\[\[}}0, 1{{\]\]}} : tensor<?x8xf16> into tensor<?xf16>
// CHECK: %[[N:.*]] = arith.muli %[[D]], %[[C8]] : index
// CHECK: %[[N64:.*]] = arith.index_cast %[[N]] : index to i64
// CHECK: %[[SHAPE:.*]] = tensor.from_elements %[[N64]] : tensor<1xi64>
// CHECK: %[[F:.*]] = hip.expand({{.*}}) ins(%[[ONE]], %[[SHAPE]] : tensor<f16>, tensor<1xi64>) outs(%[[FLAT]] : tensor<?xf16>)
// CHECK: tensor.expand_shape %[[F]] {{\[\[}}0, 1{{\]\]}} output_shape [%[[D]], 8] : tensor<?xf16> into tensor<?x8xf16>
func.func @pow_0_dynamic(%ctx: !hip.context, %X: tensor<?x8xf16>) -> tensor<?x8xf16> {
  %c0 = arith.constant 0 : index
  %D = tensor.dim %X, %c0 : tensor<?x8xf16>
  %E = tensor.empty(%D) : tensor<?x8xf16>
  %Y = hip.pow(%ctx) ins(%X : tensor<?x8xf16>) outs(%E : tensor<?x8xf16>) {exponent = 0.0 : f64} : tensor<?x8xf16>
  return %Y : tensor<?x8xf16>
}

// -----

// f64 and rank 5: the fill copies any element type.

// CHECK-LABEL: func.func @pow_0_f64_rank5
// CHECK-NOT: hip.pow
// CHECK: tensor.collapse_shape %{{.*}} {{\[\[}}0, 1, 2, 3, 4{{\]\]}} : tensor<1x2x3x4x5xf64> into tensor<120xf64>
// CHECK: hip.expand({{.*}}) ins(%{{.*}}, %{{.*}} : tensor<f64>, tensor<1xi64>) outs(%{{.*}} : tensor<120xf64>)
// CHECK: tensor.expand_shape %{{.*}} {{\[\[}}0, 1, 2, 3, 4{{\]\]}} output_shape [1, 2, 3, 4, 5] : tensor<120xf64> into tensor<1x2x3x4x5xf64>
func.func @pow_0_f64_rank5(%ctx: !hip.context, %X: tensor<1x2x3x4x5xf64>) -> tensor<1x2x3x4x5xf64> {
  %E = tensor.empty() : tensor<1x2x3x4x5xf64>
  %Y = hip.pow(%ctx) ins(%X : tensor<1x2x3x4x5xf64>) outs(%E : tensor<1x2x3x4x5xf64>) {exponent = 0.0 : f64} : tensor<1x2x3x4x5xf64>
  return %Y : tensor<1x2x3x4x5xf64>
}

// -----

// Rank 9, above the rank limit of the hip.expand kernel: the fill still runs
// at rank 1.

// CHECK-LABEL: func.func @pow_0_rank9
// CHECK-NOT: hip.pow
// CHECK: tensor.collapse_shape %{{.*}} {{\[\[}}0, 1, 2, 3, 4, 5, 6, 7, 8{{\]\]}} : tensor<1x1x1x1x1x1x1x2x3xf32> into tensor<6xf32>
// CHECK: hip.expand({{.*}}) ins(%{{.*}}, %{{.*}} : tensor<f32>, tensor<1xi64>) outs(%{{.*}} : tensor<6xf32>)
// CHECK: tensor.expand_shape %{{.*}} {{\[\[}}0, 1, 2, 3, 4, 5, 6, 7, 8{{\]\]}} output_shape [1, 1, 1, 1, 1, 1, 1, 2, 3] : tensor<6xf32> into tensor<1x1x1x1x1x1x1x2x3xf32>
func.func @pow_0_rank9(%ctx: !hip.context, %X: tensor<1x1x1x1x1x1x1x2x3xf32>) -> tensor<1x1x1x1x1x1x1x2x3xf32> {
  %E = tensor.empty() : tensor<1x1x1x1x1x1x1x2x3xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<1x1x1x1x1x1x1x2x3xf32>) outs(%E : tensor<1x1x1x1x1x1x1x2x3xf32>) {exponent = 0.0 : f64} : tensor<1x1x1x1x1x1x1x2x3xf32>
  return %Y : tensor<1x1x1x1x1x1x1x2x3xf32>
}

// -----

// A rank-0 result is the constant itself.

// CHECK-LABEL: func.func @pow_0_rank0
// CHECK-NOT: hip.pow
// CHECK-NOT: hip.expand
// CHECK: %[[ONE:.*]] = hip.constant {value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: return %[[ONE]]
func.func @pow_0_rank0(%ctx: !hip.context, %X: tensor<f32>) -> tensor<f32> {
  %E = tensor.empty() : tensor<f32>
  %Y = hip.pow(%ctx) ins(%X : tensor<f32>) outs(%E : tensor<f32>) {exponent = 0.0 : f64} : tensor<f32>
  return %Y : tensor<f32>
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

// An integer element type has no hip.reciprocal kernel.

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

// hip.mul takes rank <= 4, so a multiply at rank 5 packs to rank 1.

// CHECK-LABEL: func.func @pow_2_rank5
// CHECK-NOT: hip.pow
// CHECK: %[[XF:.*]] = tensor.collapse_shape %{{.*}} {{\[\[}}0, 1, 2, 3, 4{{\]\]}} : tensor<1x2x3x4x5xf32> into tensor<120xf32>
// CHECK: %[[DF:.*]] = tensor.collapse_shape %{{.*}} {{\[\[}}0, 1, 2, 3, 4{{\]\]}} : tensor<1x2x3x4x5xf32> into tensor<120xf32>
// CHECK: %[[M:.*]] = hip.mul({{.*}}) ins(%[[XF]], %[[XF]] : tensor<120xf32>, tensor<120xf32>) outs(%[[DF]] : tensor<120xf32>)
// CHECK: tensor.expand_shape %[[M]] {{\[\[}}0, 1, 2, 3, 4{{\]\]}} output_shape [1, 2, 3, 4, 5] : tensor<120xf32> into tensor<1x2x3x4x5xf32>
func.func @pow_2_rank5(%ctx: !hip.context, %X: tensor<1x2x3x4x5xf32>) -> tensor<1x2x3x4x5xf32> {
  %E = tensor.empty() : tensor<1x2x3x4x5xf32>
  %Y = hip.pow(%ctx) ins(%X : tensor<1x2x3x4x5xf32>) outs(%E : tensor<1x2x3x4x5xf32>) {exponent = 2.0 : f64} : tensor<1x2x3x4x5xf32>
  return %Y : tensor<1x2x3x4x5xf32>
}

// -----

// An integer power at rank 5 keeps working, as the ONNX-level decomposition
// did, since hip.pow has no integer kernel.

// CHECK-LABEL: func.func @pow_7_i32_rank5
// CHECK-NOT: hip.pow
// CHECK: hip.mul
// CHECK-SAME: tensor<120xi32>
// CHECK: tensor.expand_shape {{.*}} into tensor<1x2x3x4x5xi32>
func.func @pow_7_i32_rank5(%ctx: !hip.context, %X: tensor<1x2x3x4x5xi32>) -> tensor<1x2x3x4x5xi32> {
  %E = tensor.empty() : tensor<1x2x3x4x5xi32>
  %Y = hip.pow(%ctx) ins(%X : tensor<1x2x3x4x5xi32>) outs(%E : tensor<1x2x3x4x5xi32>) {exponent = 7.0 : f64} : tensor<1x2x3x4x5xi32>
  return %Y : tensor<1x2x3x4x5xi32>
}

// -----

// CHECK-LABEL: func.func @pow_neg_2_rank5
// CHECK-NOT: hip.pow
// CHECK: hip.mul
// CHECK: hip.reciprocal
// CHECK-SAME: tensor<120xf32>
// CHECK: tensor.expand_shape {{.*}} into tensor<1x2x3x4x5xf32>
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
