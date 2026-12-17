// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// DequantizeLinear -> softmax -> QuantizeLinear on 8-bit attention scores
// becomes one hip.qsoftmax that reads and writes the scores as bytes. Input
// and output parameters differ (the probabilities are in [0, 1], the scores
// are not), so the checks prove both pairs reach the attributes.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// CHECK-LABEL: func.func @qsoftmax
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x8x256xi8>) -> tensor<2x8x256xi8> {
// CHECK-NEXT:    %[[INIT:.*]] = tensor.empty() : tensor<2x8x256xi8>
// CHECK-NEXT:    %[[Q:.*]] = hip.qsoftmax(%[[CTX]]) ins(%[[X]] : tensor<2x8x256xi8>) outs(%[[INIT]] : tensor<2x8x256xi8>) {input_scale = 2.000000e-01 : f32, input_zp = -3 : i64, output_scale = 3.906250e-03 : f32, output_zp = -128 : i64} : tensor<2x8x256xi8>
// CHECK-NEXT:    return %[[Q]] : tensor<2x8x256xi8>
// CHECK-NEXT:  }
func.func @qsoftmax(%ctx: !hip.context,
                    %x: tensor<2x8x256xi8>) -> tensor<2x8x256xi8> {
  %in_s = hip.constant {value = dense<2.000000e-01> : tensor<f32>} : tensor<f32>
  %in_z = hip.constant {value = dense<-3> : tensor<i8>} : tensor<i8>
  %out_s = hip.constant {value = dense<3.906250e-03> : tensor<f32>} : tensor<f32>
  %out_z = hip.constant {value = dense<-128> : tensor<i8>} : tensor<i8>

  %e0 = tensor.empty() : tensor<2x8x256xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %in_s : tensor<2x8x256xi8>, tensor<f32>)
      zero_point(%in_z : tensor<i8>)
      outs(%e0 : tensor<2x8x256xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x8x256xf32>
  %e1 = tensor.empty() : tensor<2x8x256xf32>
  %p = hip.miopen.softmax(%ctx) ins(%dq : tensor<2x8x256xf32>)
      outs(%e1 : tensor<2x8x256xf32>) -> tensor<2x8x256xf32>
  %e2 = tensor.empty() : tensor<2x8x256xi8>
  %q = hip.quantize_linear(%ctx)
      ins(%p, %out_s : tensor<2x8x256xf32>, tensor<f32>)
      zero_point(%out_z : tensor<i8>)
      outs(%e2 : tensor<2x8x256xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<2x8x256xi8>
  return %q : tensor<2x8x256xi8>
}

// -----

// uint8 on both sides, no zero point operands (zero).
// CHECK-LABEL: func.func @qsoftmax_u8
// CHECK: hip.qsoftmax(%{{.*}}) ins(%{{.*}} : tensor<64x64xui8>) outs(%{{.*}} : tensor<64x64xui8>) {input_scale = 5.000000e-02 : f32, input_zp = 0 : i64, output_scale = 3.906250e-03 : f32, output_zp = 0 : i64}
func.func @qsoftmax_u8(%ctx: !hip.context,
                       %x: tensor<64x64xui8>) -> tensor<64x64xui8> {
  %in_s = hip.constant {value = dense<5.000000e-02> : tensor<f32>} : tensor<f32>
  %out_s = hip.constant {value = dense<3.906250e-03> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<64x64xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %in_s : tensor<64x64xui8>, tensor<f32>)
      outs(%e0 : tensor<64x64xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<64x64xf32>
  %e1 = tensor.empty() : tensor<64x64xf32>
  %p = hip.miopen.softmax(%ctx) ins(%dq : tensor<64x64xf32>)
      outs(%e1 : tensor<64x64xf32>) -> tensor<64x64xf32>
  %e2 = tensor.empty() : tensor<64x64xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%p, %out_s : tensor<64x64xf32>, tensor<f32>)
      outs(%e2 : tensor<64x64xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<64x64xui8>
  return %q : tensor<64x64xui8>
}

// -----

// The probabilities are also read in fp32: the softmax stays.
// CHECK-LABEL: func.func @keeps_softmax_with_second_reader
// CHECK-NOT: hip.qsoftmax
// CHECK: hip.miopen.softmax
func.func @keeps_softmax_with_second_reader(%ctx: !hip.context,
    %x: tensor<4x16xi8>) -> (tensor<4x16xi8>, tensor<4x16xf32>) {
  %s = hip.constant {value = dense<2.000000e-01> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<4x16xf32>
  %dq = hip.dequantize_linear(%ctx) ins(%x, %s : tensor<4x16xi8>, tensor<f32>)
      outs(%e0 : tensor<4x16xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<4x16xf32>
  %e1 = tensor.empty() : tensor<4x16xf32>
  %p = hip.miopen.softmax(%ctx) ins(%dq : tensor<4x16xf32>)
      outs(%e1 : tensor<4x16xf32>) -> tensor<4x16xf32>
  %e2 = tensor.empty() : tensor<4x16xi8>
  %q = hip.quantize_linear(%ctx) ins(%p, %s : tensor<4x16xf32>, tensor<f32>)
      outs(%e2 : tensor<4x16xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64, saturate = 1 : i64} : tensor<4x16xi8>
  return %q, %p : tensor<4x16xi8>, tensor<4x16xf32>
}

// -----

// A dynamic row count is not fused: the fusion is for static shapes.
// CHECK-LABEL: func.func @keeps_dynamic
// CHECK-NOT: hip.qsoftmax
// CHECK: hip.miopen.softmax
func.func @keeps_dynamic(%ctx: !hip.context, %x: tensor<?x16xi8>) -> tensor<?x16xi8> {
  %c0 = arith.constant 0 : index
  %s = hip.constant {value = dense<2.000000e-01> : tensor<f32>} : tensor<f32>
  %d = tensor.dim %x, %c0 : tensor<?x16xi8>
  %e0 = tensor.empty(%d) : tensor<?x16xf32>
  %dq = hip.dequantize_linear(%ctx) ins(%x, %s : tensor<?x16xi8>, tensor<f32>)
      outs(%e0 : tensor<?x16xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<?x16xf32>
  %e1 = tensor.empty(%d) : tensor<?x16xf32>
  %p = hip.miopen.softmax(%ctx) ins(%dq : tensor<?x16xf32>)
      outs(%e1 : tensor<?x16xf32>) -> tensor<?x16xf32>
  %e2 = tensor.empty(%d) : tensor<?x16xi8>
  %q = hip.quantize_linear(%ctx) ins(%p, %s : tensor<?x16xf32>, tensor<f32>)
      outs(%e2 : tensor<?x16xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64, saturate = 1 : i64} : tensor<?x16xi8>
  return %q : tensor<?x16xi8>
}

// -----

// A row wider than the kernel supports (32768) keeps the three ops.
// CHECK-LABEL: func.func @keeps_too_wide
// CHECK-NOT: hip.qsoftmax
// CHECK: hip.miopen.softmax
func.func @keeps_too_wide(%ctx: !hip.context, %x: tensor<2x40000xi8>) -> tensor<2x40000xi8> {
  %s = hip.constant {value = dense<2.000000e-01> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x40000xf32>
  %dq = hip.dequantize_linear(%ctx) ins(%x, %s : tensor<2x40000xi8>, tensor<f32>)
      outs(%e0 : tensor<2x40000xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<2x40000xf32>
  %e1 = tensor.empty() : tensor<2x40000xf32>
  %p = hip.miopen.softmax(%ctx) ins(%dq : tensor<2x40000xf32>)
      outs(%e1 : tensor<2x40000xf32>) -> tensor<2x40000xf32>
  %e2 = tensor.empty() : tensor<2x40000xi8>
  %q = hip.quantize_linear(%ctx) ins(%p, %s : tensor<2x40000xf32>, tensor<f32>)
      outs(%e2 : tensor<2x40000xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64, saturate = 1 : i64} : tensor<2x40000xi8>
  return %q : tensor<2x40000xi8>
}
