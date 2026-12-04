// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-rocmlir-prepare-elementwise rewrites a constant-parameter batch norm
// into a per-channel mul and add, and a reduce over one short axis whose
// result reaches a gemm or convolution through pointwise ops into adds of
// slices. With the rocMLIR fusion after it, the whole chain becomes the
// convolution's prologue.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-elementwise %s \
// RUN:   | FileCheck %s
// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-elementwise \
// RUN:   --hip-rocmlir-prepare-quant --hip-fuse-rocmlir-elementwise \
// RUN:   --hip-rocmlir-pre-fusion --hip-fuse-rocmlir-anchor="arch=gfx1151" %s \
// RUN:   | FileCheck %s --check-prefix=FUSE

// Sum of two halves -> batch norm -> relu -> 1x1 conv. With scale 4, var 3,
// eps 1, mean 0.5, B 2: s = 4 / sqrt(4) = 2, t = 2 - 0.5 * 2 = 1.

// CHECK-LABEL: func.func @main_graph
// CHECK-DAG: %[[A:.*]] = tensor.extract_slice %{{.*}}[0, 0, 0, 0, 0] [1, 1, 8, 4, 4] [1, 1, 1, 1, 1]
// CHECK-DAG: %[[B:.*]] = tensor.extract_slice %{{.*}}[0, 1, 0, 0, 0] [1, 1, 8, 4, 4] [1, 1, 1, 1, 1]
// CHECK-DAG: %[[A2:.*]] = tensor.collapse_shape %[[A]] {{\[}}[0], [1, 2], [3], [4]]
// CHECK-DAG: %[[B2:.*]] = tensor.collapse_shape %[[B]] {{\[}}[0], [1, 2], [3], [4]]
// CHECK: %[[SUM:.*]] = hip.add({{.*}}) ins(%[[A2]], %[[B2]]
// CHECK-DAG: %[[S:.*]] = hip.constant {value = dense<2.000000e+00> : tensor<1x8x1x1xf32>}
// CHECK-DAG: %[[T:.*]] = hip.constant {value = dense<1.000000e+00> : tensor<1x8x1x1xf32>}
// CHECK: %[[M:.*]] = hip.mul({{.*}}) ins(%[[SUM]], %[[S]]
// CHECK: %[[N:.*]] = hip.add({{.*}}) ins(%[[M]], %[[T]]
// CHECK: hip.max({{.*}}) ins(%[[N]],
// CHECK-NOT: hip.reduce_sum
// CHECK-NOT: hip.batch_norm

// FUSE-LABEL: func.func @main_graph
// FUSE-NOT: hip.reduce_sum
// FUSE-NOT: hip.batch_norm
// FUSE: %[[K:.*]] = hip.rocmlir({{.*}}) @mlir_extract_slice_extract_slice_add_mul_add_max_conv_{{[0-9]+}} ins(%arg1,
// FUSE-NEXT: return %[[K]]
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x8x4x4xf32>)
    -> tensor<1x16x4x4xf32> {
  %axes = arith.constant dense<1> : tensor<1xi64>
  %re = tensor.empty() : tensor<1x8x4x4xf32>
  %r = hip.reduce_sum(%ctx) ins(%x, %axes : tensor<1x2x8x4x4xf32>, tensor<1xi64>)
      outs(%re : tensor<1x8x4x4xf32>)
      {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<1x8x4x4xf32>
  %scale = hip.constant {value = dense<4.0> : tensor<8xf32>} : tensor<8xf32>
  %b = hip.constant {value = dense<2.0> : tensor<8xf32>} : tensor<8xf32>
  %mean = hip.constant {value = dense<0.5> : tensor<8xf32>} : tensor<8xf32>
  %var = hip.constant {value = dense<3.0> : tensor<8xf32>} : tensor<8xf32>
  %ne = tensor.empty() : tensor<1x8x4x4xf32>
  %n = hip.batch_norm(%ctx) ins(%r, %scale, %b, %mean, %var :
      tensor<1x8x4x4xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>,
      tensor<8xf32>) outs(%ne : tensor<1x8x4x4xf32>)
      {epsilon = 1.0 : f32} : tensor<1x8x4x4xf32>
  %zero = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %me = tensor.empty() : tensor<1x8x4x4xf32>
  %m = hip.max(%ctx) ins(%n, %zero : tensor<1x8x4x4xf32>, tensor<f32>)
      outs(%me : tensor<1x8x4x4xf32>) : tensor<1x8x4x4xf32>
  %w = hip.constant {value = dense<0.25> : tensor<16x8x1x1xf32>} : tensor<16x8x1x1xf32>
  %ce = tensor.empty() : tensor<1x16x4x4xf32>
  %c = hip.conv(%ctx) ins(%m, %w : tensor<1x8x4x4xf32>, tensor<16x8x1x1xf32>)
      outs(%ce : tensor<1x16x4x4xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
       pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf32>
  return %c : tensor<1x16x4x4xf32>
}

// -----

// A mean over three channels, keepdims: three slices, two adds and a multiply
// by 1/3, feeding a convolution.

// CHECK-LABEL: func.func @main_graph
// CHECK: tensor.extract_slice %{{.*}}[0, 0, 0, 0] [1, 1, 4, 4]
// CHECK: tensor.extract_slice %{{.*}}[0, 1, 0, 0] [1, 1, 4, 4]
// CHECK: hip.add
// CHECK: tensor.extract_slice %{{.*}}[0, 2, 0, 0] [1, 1, 4, 4]
// CHECK: hip.add
// CHECK: %[[INV:.*]] = hip.constant {value = dense<0.333333343> : tensor<f32>}
// CHECK: hip.mul({{.*}}) ins(%{{.*}}, %[[INV]]
// CHECK-NOT: hip.reduce_mean
// CHECK: hip.conv
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x3x4x4xf32>)
    -> tensor<1x4x4x4xf32> {
  %axes = arith.constant dense<1> : tensor<1xi64>
  %re = tensor.empty() : tensor<1x1x4x4xf32>
  %r = hip.reduce_mean(%ctx) ins(%x, %axes : tensor<1x3x4x4xf32>, tensor<1xi64>)
      outs(%re : tensor<1x1x4x4xf32>)
      {keepdims = 1 : i64, reduced_axes = array<i64: 1>} : tensor<1x1x4x4xf32>
  %w = hip.constant {value = dense<0.5> : tensor<4x1x1x1xf32>} : tensor<4x1x1x1xf32>
  %ce = tensor.empty() : tensor<1x4x4x4xf32>
  %c = hip.conv(%ctx) ins(%r, %w : tensor<1x1x4x4xf32>, tensor<4x1x1x1xf32>)
      outs(%ce : tensor<1x4x4x4xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
       pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x4x4x4xf32>
  return %c : tensor<1x4x4x4xf32>
}

// -----

// No gemm or convolution reads the sum, so it stays a reduce: as adds it would
// read strided slices in HIP kernels of their own.

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.reduce_sum
// CHECK-NOT: tensor.extract_slice
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x8x4x4xf32>)
    -> tensor<1x8x4x4xf32> {
  %axes = arith.constant dense<1> : tensor<1xi64>
  %re = tensor.empty() : tensor<1x8x4x4xf32>
  %r = hip.reduce_sum(%ctx) ins(%x, %axes : tensor<1x2x8x4x4xf32>, tensor<1xi64>)
      outs(%re : tensor<1x8x4x4xf32>)
      {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<1x8x4x4xf32>
  return %r : tensor<1x8x4x4xf32>
}

// -----

// A reduced axis of 5 is not unrolled.

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.reduce_sum
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x5x4x4xf32>)
    -> tensor<1x4x4x4xf32> {
  %axes = arith.constant dense<1> : tensor<1xi64>
  %re = tensor.empty() : tensor<1x1x4x4xf32>
  %r = hip.reduce_sum(%ctx) ins(%x, %axes : tensor<1x5x4x4xf32>, tensor<1xi64>)
      outs(%re : tensor<1x1x4x4xf32>)
      {keepdims = 1 : i64, reduced_axes = array<i64: 1>} : tensor<1x1x4x4xf32>
  %w = hip.constant {value = dense<0.5> : tensor<4x1x1x1xf32>} : tensor<4x1x1x1xf32>
  %ce = tensor.empty() : tensor<1x4x4x4xf32>
  %c = hip.conv(%ctx) ins(%r, %w : tensor<1x1x4x4xf32>, tensor<4x1x1x1xf32>)
      outs(%ce : tensor<1x4x4x4xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
       pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x4x4x4xf32>
  return %c : tensor<1x4x4x4xf32>
}

// -----

// A batch norm whose mean is not a constant keeps its kernel.

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.batch_norm
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x4x4xf32>,
                      %mean: tensor<2xf32>) -> tensor<1x2x4x4xf32> {
  %scale = hip.constant {value = dense<1.0> : tensor<2xf32>} : tensor<2xf32>
  %b = hip.constant {value = dense<0.0> : tensor<2xf32>} : tensor<2xf32>
  %var = hip.constant {value = dense<1.0> : tensor<2xf32>} : tensor<2xf32>
  %ne = tensor.empty() : tensor<1x2x4x4xf32>
  %n = hip.batch_norm(%ctx) ins(%x, %scale, %b, %mean, %var :
      tensor<1x2x4x4xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>,
      tensor<2xf32>) outs(%ne : tensor<1x2x4x4xf32>)
      {epsilon = 1.0e-5 : f32} : tensor<1x2x4x4xf32>
  return %n : tensor<1x2x4x4xf32>
}
