// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A rank-2 matmul or gemm of a per-tensor dequantized input and dequantized i8
// weights becomes hip.quant_matmul on the integer operands. The kernel adds the
// zero-point correction in i32, scales by a_scale * b_scale and adds the bias
// in f32, so the ops that read it run in the same kernel. The qdq-conv test
// covers the same plan for convolutions.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise --hip-fuse-rocmlir-anchor %s \
// RUN:   | FileCheck %s

// A linear layer: gemm with transB and a dequantized i8 bias, then quantize.
// The weights are transposed at compile time, since hip.quant_matmul has no
// transB. The scale is 0.5 * 0.25, and the bias dequantizes to 2 * 0.125.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: %[[X:[^:]*]]: tensor<4x8xi8>, %[[W:[^:]*]]: tensor<8x6xi8>, %[[B:[^:]*]]: tensor<1x6xf32>)
// CHECK-SAME: -> tensor<4x6xi8>
// CHECK: %[[ACC:.*]] = hip.quant_matmul(%{{.*}}) ins(%[[X]], %[[W]] :
// CHECK-NOT: hip.add
// CHECK: %[[F:.*]] = hip.cast(%{{.*}}) ins(%[[ACC]] :
// CHECK: %[[M:.*]] = hip.constant {value = dense<1.250000e-01> : tensor<f32>}
// CHECK: %[[S:.*]] = hip.mul(%{{.*}}) ins(%[[F]], %[[M]] :
// CHECK: %[[C:.*]] = hip.add(%{{.*}}) ins(%[[S]], %[[B]] :
// CHECK: %[[OUT:.*]] = hip.quantize_linear(%{{.*}}) ins(%[[C]],
// CHECK: return %[[OUT]] : tensor<4x6xi8>

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.gemm
// CHECK-NOT: hip.dequantize_linear
// CHECK: hip.constant {value = dense<2.500000e-01> : tensor<1x6xf32>}
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x8xi8>)
    -> tensor<4x6xi8> {
  %xs = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %xz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %xe = tensor.empty() : tensor<4x8xf32>
  %dx = hip.dequantize_linear(%ctx) ins(%x, %xs : tensor<4x8xi8>, tensor<f32>)
          zero_point(%xz : tensor<i8>) outs(%xe : tensor<4x8xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<4x8xf32>
  %w = hip.constant {value = dense<1> : tensor<6x8xi8>} : tensor<6x8xi8>
  %ws = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %wz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %we = tensor.empty() : tensor<6x8xf32>
  %dw = hip.dequantize_linear(%ctx) ins(%w, %ws : tensor<6x8xi8>, tensor<f32>)
          zero_point(%wz : tensor<i8>) outs(%we : tensor<6x8xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<6x8xf32>
  %b = hip.constant {value = dense<2> : tensor<6xi8>} : tensor<6xi8>
  %bs = hip.constant {value = dense<0.125> : tensor<f32>} : tensor<f32>
  %bz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %be = tensor.empty() : tensor<6xf32>
  %db = hip.dequantize_linear(%ctx) ins(%b, %bs : tensor<6xi8>, tensor<f32>)
          zero_point(%bz : tensor<i8>) outs(%be : tensor<6xf32>)
          {axis = 0 : i64, block_size = 0 : i64} : tensor<6xf32>
  %ge = tensor.empty() : tensor<4x6xf32>
  %g = hip.gemm(%ctx) ins(%dx, %dw, %db : tensor<4x8xf32>, tensor<6x8xf32>,
                                          tensor<6xf32>)
         outs(%ge : tensor<4x6xf32>)
         {alpha = 1.0 : f32, beta = 1.0 : f32, transA = 0 : i64,
          transB = 1 : i64} : tensor<4x6xf32>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ye = tensor.empty() : tensor<4x6xi8>
  %y = hip.quantize_linear(%ctx) ins(%g, %ys : tensor<4x6xf32>, tensor<f32>)
         zero_point(%yz : tensor<i8>) outs(%ye : tensor<4x6xi8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<4x6xi8>
  return %y : tensor<4x6xi8>
}

// -----

// A matmul of a u8 input with zero point 128 (a rebias of 0, so no correction)
// and weights with one scale per column. The multiplier is 0.5 * [0.25, 0.5, 1],
// the bias is absent, and the quantize stays in the kernel.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: %[[X:[^:]*]]: tensor<4x8xui8>, %[[W:[^:]*]]: tensor<8x3xi8>, %[[M:[^:]*]]: tensor<1x3xf32>)
// CHECK: %[[ACC:.*]] = hip.quant_matmul(%{{.*}}) ins(%[[X]], %[[W]] :
// CHECK-NOT: hip.add
// CHECK: %[[F:.*]] = hip.cast(%{{.*}}) ins(%[[ACC]] :
// CHECK: %[[S:.*]] = hip.mul(%{{.*}}) ins(%[[F]], %[[M]] :
// CHECK: hip.quantize_linear(%{{.*}}) ins(%[[S]],

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK-NOT: hip.dequantize_linear
// CHECK: hip.constant {value = dense<{{\[\[}}1.250000e-01, 2.500000e-01, 5.000000e-01]]> : tensor<1x3xf32>}
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x8xui8>)
    -> tensor<4x3xui8> {
  %w = hip.constant {value = dense<1> : tensor<8x3xi8>} : tensor<8x3xi8>
  %as = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %az = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %ae = tensor.empty() : tensor<4x8xf32>
  %ad = hip.dequantize_linear(%ctx) ins(%x, %as : tensor<4x8xui8>, tensor<f32>)
          zero_point(%az : tensor<ui8>) outs(%ae : tensor<4x8xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<4x8xf32>
  %bs = hip.constant {value = dense<[0.25, 0.5, 1.0]> : tensor<3xf32>} : tensor<3xf32>
  %bz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %be = tensor.empty() : tensor<8x3xf32>
  %bd = hip.dequantize_linear(%ctx) ins(%w, %bs : tensor<8x3xi8>, tensor<3xf32>)
          zero_point(%bz : tensor<i8>) outs(%be : tensor<8x3xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<8x3xf32>
  %ge = tensor.empty() : tensor<4x3xf32>
  %g = hip.matmul(%ctx) ins(%ad, %bd : tensor<4x8xf32>, tensor<8x3xf32>)
         outs(%ge : tensor<4x3xf32>) : tensor<4x3xf32>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %ye = tensor.empty() : tensor<4x3xui8>
  %y = hip.quantize_linear(%ctx) ins(%g, %ys : tensor<4x3xf32>, tensor<f32>)
         zero_point(%yz : tensor<ui8>) outs(%ye : tensor<4x3xui8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<4x3xui8>
  return %y : tensor<4x3xui8>
}

// -----

// An i8 input with zero point 3: each column of the unit weights sums to 8, so
// the correction is -3 * 8 per column, added to the accumulator in i32.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: %[[Z:[^:]*]]: tensor<1x6xi32>
// CHECK: %[[ACC:.*]] = hip.quant_matmul
// CHECK: %[[A:.*]] = hip.add(%{{.*}}) ins(%[[ACC]], %[[Z]] :
// CHECK: hip.cast(%{{.*}}) ins(%[[A]] :

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.constant {value = dense<-24> : tensor<1x6xi32>}
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x8xi8>)
    -> tensor<4x6xi8> {
  %w = hip.constant {value = dense<1> : tensor<8x6xi8>} : tensor<8x6xi8>
  %as = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %az = hip.constant {value = dense<3> : tensor<i8>} : tensor<i8>
  %ae = tensor.empty() : tensor<4x8xf32>
  %ad = hip.dequantize_linear(%ctx) ins(%x, %as : tensor<4x8xi8>, tensor<f32>)
          zero_point(%az : tensor<i8>) outs(%ae : tensor<4x8xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<4x8xf32>
  %bs = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %bz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %be = tensor.empty() : tensor<8x6xf32>
  %bd = hip.dequantize_linear(%ctx) ins(%w, %bs : tensor<8x6xi8>, tensor<f32>)
          zero_point(%bz : tensor<i8>) outs(%be : tensor<8x6xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<8x6xf32>
  %ge = tensor.empty() : tensor<4x6xf32>
  %g = hip.matmul(%ctx) ins(%ad, %bd : tensor<4x8xf32>, tensor<8x6xf32>)
         outs(%ge : tensor<4x6xf32>) : tensor<4x6xf32>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ye = tensor.empty() : tensor<4x6xi8>
  %y = hip.quantize_linear(%ctx) ins(%g, %ys : tensor<4x6xf32>, tensor<f32>)
         zero_point(%yz : tensor<i8>) outs(%ye : tensor<4x6xi8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<4x6xi8>
  return %y : tensor<4x6xi8>
}

// -----

// Weights with a non-zero zero point keep the float matmul.

// CHECK: hip.{{matmul|gemm}}(
// CHECK-NOT: hip.quant_matmul
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x8xi8>)
    -> tensor<4x6xi8> {
  %w = hip.constant {value = dense<1> : tensor<8x6xi8>} : tensor<8x6xi8>
  %as = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %az = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ae = tensor.empty() : tensor<4x8xf32>
  %ad = hip.dequantize_linear(%ctx) ins(%x, %as : tensor<4x8xi8>, tensor<f32>)
          zero_point(%az : tensor<i8>) outs(%ae : tensor<4x8xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<4x8xf32>
  %bs = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %bz = hip.constant {value = dense<1> : tensor<i8>} : tensor<i8>
  %be = tensor.empty() : tensor<8x6xf32>
  %bd = hip.dequantize_linear(%ctx) ins(%w, %bs : tensor<8x6xi8>, tensor<f32>)
          zero_point(%bz : tensor<i8>) outs(%be : tensor<8x6xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<8x6xf32>
  %ge = tensor.empty() : tensor<4x6xf32>
  %g = hip.matmul(%ctx) ins(%ad, %bd : tensor<4x8xf32>, tensor<8x6xf32>)
         outs(%ge : tensor<4x6xf32>) : tensor<4x6xf32>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ye = tensor.empty() : tensor<4x6xi8>
  %y = hip.quantize_linear(%ctx) ins(%g, %ys : tensor<4x6xf32>, tensor<f32>)
         zero_point(%yz : tensor<i8>) outs(%ye : tensor<4x6xi8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<4x6xi8>
  return %y : tensor<4x6xi8>
}

// -----

// A per-row input scale is not per-tensor, so the matmul stays float.

// CHECK: hip.{{matmul|gemm}}(
// CHECK-NOT: hip.quant_matmul
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x8xi8>)
    -> tensor<4x6xi8> {
  %w = hip.constant {value = dense<1> : tensor<8x6xi8>} : tensor<8x6xi8>
  %as = hip.constant {value = dense<[0.5, 0.5, 1.0, 1.0]> : tensor<4xf32>} : tensor<4xf32>
  %az = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ae = tensor.empty() : tensor<4x8xf32>
  %ad = hip.dequantize_linear(%ctx) ins(%x, %as : tensor<4x8xi8>, tensor<4xf32>)
          zero_point(%az : tensor<i8>) outs(%ae : tensor<4x8xf32>)
          {axis = 0 : i64, block_size = 0 : i64} : tensor<4x8xf32>
  %bs = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %bz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %be = tensor.empty() : tensor<8x6xf32>
  %bd = hip.dequantize_linear(%ctx) ins(%w, %bs : tensor<8x6xi8>, tensor<f32>)
          zero_point(%bz : tensor<i8>) outs(%be : tensor<8x6xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<8x6xf32>
  %ge = tensor.empty() : tensor<4x6xf32>
  %g = hip.matmul(%ctx) ins(%ad, %bd : tensor<4x8xf32>, tensor<8x6xf32>)
         outs(%ge : tensor<4x6xf32>) : tensor<4x6xf32>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ye = tensor.empty() : tensor<4x6xi8>
  %y = hip.quantize_linear(%ctx) ins(%g, %ys : tensor<4x6xf32>, tensor<f32>)
         zero_point(%yz : tensor<i8>) outs(%ye : tensor<4x6xi8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<4x6xi8>
  return %y : tensor<4x6xi8>
}

// -----

// A gemm with alpha other than 1 stays float.

// CHECK: hip.{{matmul|gemm}}(
// CHECK-NOT: hip.quant_matmul
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x8xi8>)
    -> tensor<4x6xi8> {
  %w = hip.constant {value = dense<1> : tensor<8x6xi8>} : tensor<8x6xi8>
  %as = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %az = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ae = tensor.empty() : tensor<4x8xf32>
  %ad = hip.dequantize_linear(%ctx) ins(%x, %as : tensor<4x8xi8>, tensor<f32>)
          zero_point(%az : tensor<i8>) outs(%ae : tensor<4x8xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<4x8xf32>
  %bs = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %bz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %be = tensor.empty() : tensor<8x6xf32>
  %bd = hip.dequantize_linear(%ctx) ins(%w, %bs : tensor<8x6xi8>, tensor<f32>)
          zero_point(%bz : tensor<i8>) outs(%be : tensor<8x6xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<8x6xf32>
  %ge = tensor.empty() : tensor<4x6xf32>
  %g = hip.gemm(%ctx) ins(%ad, %bd : tensor<4x8xf32>, tensor<8x6xf32>)
         outs(%ge : tensor<4x6xf32>)
         {alpha = 2.0 : f32, beta = 1.0 : f32, transA = 0 : i64,
          transB = 0 : i64} : tensor<4x6xf32>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ye = tensor.empty() : tensor<4x6xi8>
  %y = hip.quantize_linear(%ctx) ins(%g, %ys : tensor<4x6xf32>, tensor<f32>)
         zero_point(%yz : tensor<i8>) outs(%ye : tensor<4x6xi8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<4x6xi8>
  return %y : tensor<4x6xi8>
}

// -----

// With transB and weights that are not an inline constant (a function
// argument stands for a constant held outside the IR), the kernel transposes
// the i8 weights itself, as an input view of hip.quant_matmul.

// CHECK-LABEL: func.func @mlir_transpose_quant_matmul_{{[a-z0-9_]+}}
// CHECK-SAME: %[[X:[^:]*]]: tensor<4x8xi8>, %[[W:[^:]*]]: tensor<6x8xi8>)
// CHECK: %[[T:.*]] = hip.transpose(%{{.*}}) ins(%[[W]] : tensor<6x8xi8>)
// CHECK: hip.quant_matmul(%{{.*}}) ins(%[[X]], %[[T]] :
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.gemm
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x8xi8>, %w: tensor<6x8xi8>)
    -> tensor<4x6xi8> {
  %as = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %az = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ae = tensor.empty() : tensor<4x8xf32>
  %ad = hip.dequantize_linear(%ctx) ins(%x, %as : tensor<4x8xi8>, tensor<f32>)
          zero_point(%az : tensor<i8>) outs(%ae : tensor<4x8xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<4x8xf32>
  %bs = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %bz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %be = tensor.empty() : tensor<6x8xf32>
  %bd = hip.dequantize_linear(%ctx) ins(%w, %bs : tensor<6x8xi8>, tensor<f32>)
          zero_point(%bz : tensor<i8>) outs(%be : tensor<6x8xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<6x8xf32>
  %ge = tensor.empty() : tensor<4x6xf32>
  %g = hip.gemm(%ctx) ins(%ad, %bd : tensor<4x8xf32>, tensor<6x8xf32>)
         outs(%ge : tensor<4x6xf32>)
         {alpha = 1.0 : f32, beta = 1.0 : f32, transA = 0 : i64,
          transB = 1 : i64} : tensor<4x6xf32>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ye = tensor.empty() : tensor<4x6xi8>
  %y = hip.quantize_linear(%ctx) ins(%g, %ys : tensor<4x6xf32>, tensor<f32>)
         zero_point(%yz : tensor<i8>) outs(%ye : tensor<4x6xi8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<4x6xi8>
  return %y : tensor<4x6xi8>
}

// -----

// Attention matmuls of two activations, with batch dimensions: the integer
// matmul keeps the batches, and both operands are kernel inputs.

// CHECK-LABEL: func.func @mlir_quant_matmul_{{[a-z0-9_]+}}
// CHECK-SAME: %[[X:[^:]*]]: tensor<2x3x4x8xi8>, %[[W:[^:]*]]: tensor<2x3x8x5xi8>)
// CHECK: hip.quant_matmul(%{{.*}}) ins(%[[X]], %[[W]] : tensor<2x3x4x8xi8>, tensor<2x3x8x5xi8>) outs(%{{.*}} : tensor<2x3x4x5xi32>)
// CHECK: hip.quantize_linear
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
func.func @main_graph(%ctx: !hip.context, %x: tensor<2x3x4x8xi8>, %w: tensor<2x3x8x5xi8>)
    -> tensor<2x3x4x5xi8> {
  %as = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %az = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ae = tensor.empty() : tensor<2x3x4x8xf32>
  %ad = hip.dequantize_linear(%ctx) ins(%x, %as : tensor<2x3x4x8xi8>, tensor<f32>)
          zero_point(%az : tensor<i8>) outs(%ae : tensor<2x3x4x8xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3x4x8xf32>
  %bs = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %bz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %be = tensor.empty() : tensor<2x3x8x5xf32>
  %bd = hip.dequantize_linear(%ctx) ins(%w, %bs : tensor<2x3x8x5xi8>, tensor<f32>)
          zero_point(%bz : tensor<i8>) outs(%be : tensor<2x3x8x5xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3x8x5xf32>
  %ge = tensor.empty() : tensor<2x3x4x5xf32>
  %g = hip.matmul(%ctx) ins(%ad, %bd : tensor<2x3x4x8xf32>, tensor<2x3x8x5xf32>)
         outs(%ge : tensor<2x3x4x5xf32>) : tensor<2x3x4x5xf32>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ye = tensor.empty() : tensor<2x3x4x5xi8>
  %y = hip.quantize_linear(%ctx) ins(%g, %ys : tensor<2x3x4x5xf32>, tensor<f32>)
         zero_point(%yz : tensor<i8>) outs(%ye : tensor<2x3x4x5xi8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<2x3x4x5xi8>
  return %y : tensor<2x3x4x5xi8>
}

// -----

// A batched matmul has no per-column correction, so a non-zero input zero
// point keeps the float matmul.

// CHECK: hip.matmul(
// CHECK-NOT: hip.quant_matmul
func.func @main_graph(%ctx: !hip.context, %x: tensor<2x3x4x8xi8>, %w: tensor<2x3x8x5xi8>)
    -> tensor<2x3x4x5xi8> {
  %as = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %az = hip.constant {value = dense<3> : tensor<i8>} : tensor<i8>
  %ae = tensor.empty() : tensor<2x3x4x8xf32>
  %ad = hip.dequantize_linear(%ctx) ins(%x, %as : tensor<2x3x4x8xi8>, tensor<f32>)
          zero_point(%az : tensor<i8>) outs(%ae : tensor<2x3x4x8xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3x4x8xf32>
  %bs = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %bz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %be = tensor.empty() : tensor<2x3x8x5xf32>
  %bd = hip.dequantize_linear(%ctx) ins(%w, %bs : tensor<2x3x8x5xi8>, tensor<f32>)
          zero_point(%bz : tensor<i8>) outs(%be : tensor<2x3x8x5xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3x8x5xf32>
  %ge = tensor.empty() : tensor<2x3x4x5xf32>
  %g = hip.matmul(%ctx) ins(%ad, %bd : tensor<2x3x4x8xf32>, tensor<2x3x8x5xf32>)
         outs(%ge : tensor<2x3x4x5xf32>) : tensor<2x3x4x5xf32>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ye = tensor.empty() : tensor<2x3x4x5xi8>
  %y = hip.quantize_linear(%ctx) ins(%g, %ys : tensor<2x3x4x5xf32>, tensor<f32>)
         zero_point(%yz : tensor<i8>) outs(%ye : tensor<2x3x4x5xi8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<2x3x4x5xi8>
  return %y : tensor<2x3x4x5xi8>
}

// -----

// A row-broadcast gemm bias [M, 1] is not a column bias even when M == N,
// so the gemm stays float instead of reshaping C to [1, N].

// CHECK: hip.gemm(
// CHECK-NOT: hip.quant_matmul
func.func @main_graph(%ctx: !hip.context, %x: tensor<2x8xi8>)
    -> tensor<2x2xi8> {
  %xs = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %xz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %xe = tensor.empty() : tensor<2x8xf32>
  %dx = hip.dequantize_linear(%ctx) ins(%x, %xs : tensor<2x8xi8>, tensor<f32>)
          zero_point(%xz : tensor<i8>) outs(%xe : tensor<2x8xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<2x8xf32>
  %w = hip.constant {value = dense<1> : tensor<2x8xi8>} : tensor<2x8xi8>
  %ws = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %wz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %we = tensor.empty() : tensor<2x8xf32>
  %dw = hip.dequantize_linear(%ctx) ins(%w, %ws : tensor<2x8xi8>, tensor<f32>)
          zero_point(%wz : tensor<i8>) outs(%we : tensor<2x8xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<2x8xf32>
  %c = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %ge = tensor.empty() : tensor<2x2xf32>
  %g = hip.gemm(%ctx) ins(%dx, %dw, %c : tensor<2x8xf32>, tensor<2x8xf32>,
                                         tensor<2x1xf32>)
         outs(%ge : tensor<2x2xf32>)
         {alpha = 1.0 : f32, beta = 1.0 : f32, transA = 0 : i64,
          transB = 1 : i64} : tensor<2x2xf32>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ye = tensor.empty() : tensor<2x2xi8>
  %y = hip.quantize_linear(%ctx) ins(%g, %ys : tensor<2x2xf32>, tensor<f32>)
         zero_point(%yz : tensor<i8>) outs(%ye : tensor<2x2xi8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<2x2xi8>
  return %y : tensor<2x2xi8>
}

// -----

// An empty output dimension (N == 0) keeps the float matmul rather than
// constructing an empty per-column multiplier vector.

// CHECK: hip.matmul(
// CHECK-NOT: hip.quant_matmul
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x8xi8>, %w: tensor<8x0xi8>)
    -> tensor<4x0xi8> {
  %as = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %az = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ae = tensor.empty() : tensor<4x8xf32>
  %ad = hip.dequantize_linear(%ctx) ins(%x, %as : tensor<4x8xi8>, tensor<f32>)
          zero_point(%az : tensor<i8>) outs(%ae : tensor<4x8xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<4x8xf32>
  %bs = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %bz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %be = tensor.empty() : tensor<8x0xf32>
  %bd = hip.dequantize_linear(%ctx) ins(%w, %bs : tensor<8x0xi8>, tensor<f32>)
          zero_point(%bz : tensor<i8>) outs(%be : tensor<8x0xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<8x0xf32>
  %ge = tensor.empty() : tensor<4x0xf32>
  %g = hip.matmul(%ctx) ins(%ad, %bd : tensor<4x8xf32>, tensor<8x0xf32>)
         outs(%ge : tensor<4x0xf32>) : tensor<4x0xf32>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ye = tensor.empty() : tensor<4x0xi8>
  %y = hip.quantize_linear(%ctx) ins(%g, %ys : tensor<4x0xf32>, tensor<f32>)
         zero_point(%yz : tensor<i8>) outs(%ye : tensor<4x0xi8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<4x0xi8>
  return %y : tensor<4x0xi8>
}

// -----

// A scale whose byte dequantize can overflow f32 (255 * 1e38 -> +inf) keeps
// the float matmul even when a_scale * b_scale (100.0) is finite.

// CHECK: hip.matmul(
// CHECK-NOT: hip.quant_matmul
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x8xi8>)
    -> tensor<4x6xi8> {
  %w = hip.constant {value = dense<1> : tensor<8x6xi8>} : tensor<8x6xi8>
  %as = hip.constant {value = dense<1.0e+38> : tensor<f32>} : tensor<f32>
  %az = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ae = tensor.empty() : tensor<4x8xf32>
  %ad = hip.dequantize_linear(%ctx) ins(%x, %as : tensor<4x8xi8>, tensor<f32>)
          zero_point(%az : tensor<i8>) outs(%ae : tensor<4x8xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<4x8xf32>
  %bs = hip.constant {value = dense<1.0e-36> : tensor<f32>} : tensor<f32>
  %bz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %be = tensor.empty() : tensor<8x6xf32>
  %bd = hip.dequantize_linear(%ctx) ins(%w, %bs : tensor<8x6xi8>, tensor<f32>)
          zero_point(%bz : tensor<i8>) outs(%be : tensor<8x6xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<8x6xf32>
  %ge = tensor.empty() : tensor<4x6xf32>
  %g = hip.matmul(%ctx) ins(%ad, %bd : tensor<4x8xf32>, tensor<8x6xf32>)
         outs(%ge : tensor<4x6xf32>) : tensor<4x6xf32>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ye = tensor.empty() : tensor<4x6xi8>
  %y = hip.quantize_linear(%ctx) ins(%g, %ys : tensor<4x6xf32>, tensor<f32>)
         zero_point(%yz : tensor<i8>) outs(%ye : tensor<4x6xi8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<4x6xi8>
  return %y : tensor<4x6xi8>
}

// -----

// The same rank-2 i8 matmul with normal scales converts to hip.quant_matmul.

// CHECK-LABEL: func.func @mlir_quant_matmul_{{[a-z0-9_]+}}
// CHECK: hip.quant_matmul(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<4x8xi8>, tensor<8x6xi8>) outs(%{{.*}} : tensor<4x6xi32>)
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x8xi8>)
    -> tensor<4x6xi8> {
  %w = hip.constant {value = dense<1> : tensor<8x6xi8>} : tensor<8x6xi8>
  %as = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %az = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ae = tensor.empty() : tensor<4x8xf32>
  %ad = hip.dequantize_linear(%ctx) ins(%x, %as : tensor<4x8xi8>, tensor<f32>)
          zero_point(%az : tensor<i8>) outs(%ae : tensor<4x8xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<4x8xf32>
  %bs = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %bz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %be = tensor.empty() : tensor<8x6xf32>
  %bd = hip.dequantize_linear(%ctx) ins(%w, %bs : tensor<8x6xi8>, tensor<f32>)
          zero_point(%bz : tensor<i8>) outs(%be : tensor<8x6xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<8x6xf32>
  %ge = tensor.empty() : tensor<4x6xf32>
  %g = hip.matmul(%ctx) ins(%ad, %bd : tensor<4x8xf32>, tensor<8x6xf32>)
         outs(%ge : tensor<4x6xf32>) : tensor<4x6xf32>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ye = tensor.empty() : tensor<4x6xi8>
  %y = hip.quantize_linear(%ctx) ins(%g, %ys : tensor<4x6xf32>, tensor<f32>)
         zero_point(%yz : tensor<i8>) outs(%ye : tensor<4x6xi8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<4x6xi8>
  return %y : tensor<4x6xi8>
}

// -----

// An overflowing scale on the second operand also keeps a batched activation
// matmul on the float path even when a_scale * b_scale is finite.

// CHECK: hip.matmul(
// CHECK-NOT: hip.quant_matmul
func.func @main_graph(%ctx: !hip.context, %x: tensor<2x3x4x8xi8>, %w: tensor<2x3x8x5xi8>)
    -> tensor<2x3x4x5xi8> {
  %as = hip.constant {value = dense<1.0e-36> : tensor<f32>} : tensor<f32>
  %az = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ae = tensor.empty() : tensor<2x3x4x8xf32>
  %ad = hip.dequantize_linear(%ctx) ins(%x, %as : tensor<2x3x4x8xi8>, tensor<f32>)
          zero_point(%az : tensor<i8>) outs(%ae : tensor<2x3x4x8xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3x4x8xf32>
  %bs = hip.constant {value = dense<1.0e+38> : tensor<f32>} : tensor<f32>
  %bz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %be = tensor.empty() : tensor<2x3x8x5xf32>
  %bd = hip.dequantize_linear(%ctx) ins(%w, %bs : tensor<2x3x8x5xi8>, tensor<f32>)
          zero_point(%bz : tensor<i8>) outs(%be : tensor<2x3x8x5xf32>)
          {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3x8x5xf32>
  %ge = tensor.empty() : tensor<2x3x4x5xf32>
  %g = hip.matmul(%ctx) ins(%ad, %bd : tensor<2x3x4x8xf32>, tensor<2x3x8x5xf32>)
         outs(%ge : tensor<2x3x4x5xf32>) : tensor<2x3x4x5xf32>
  %ys = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %ye = tensor.empty() : tensor<2x3x4x5xi8>
  %y = hip.quantize_linear(%ctx) ins(%g, %ys : tensor<2x3x4x5xf32>, tensor<f32>)
         zero_point(%yz : tensor<i8>) outs(%ye : tensor<2x3x4x5xi8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<2x3x4x5xi8>
  return %y : tensor<2x3x4x5xi8>
}
