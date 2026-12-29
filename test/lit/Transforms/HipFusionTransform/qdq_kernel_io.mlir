// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A dequantize / float op / quantize chain becomes the op with quantized
// I/O (QdqKernelIo.pdll): the op keeps its name and operands, reads and
// writes the codes and carries the parameters of the two ends as its qdq_*
// attributes. The op computes new values, so the two ends have different
// parameters throughout.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// CHECK-LABEL: func.func @qdq_softmax_ui8
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x8x64xui8>) -> tensor<2x8x64xui8> {
// CHECK-NEXT:    %[[INIT:.*]] = tensor.empty() : tensor<2x8x64xui8>
// CHECK-NEXT:    %[[S:.*]] = hip.miopen.softmax(%[[CTX]]) ins(%[[X]] : tensor<2x8x64xui8>) outs(%[[INIT]] : tensor<2x8x64xui8>) {qdq_input_scale = 5.000000e-02 : f32, qdq_input_zp = 128 : i64, qdq_output_scale = 3.906250e-03 : f32, qdq_output_zp = 0 : i64} -> tensor<2x8x64xui8>
// CHECK-NEXT:    return %[[S]] : tensor<2x8x64xui8>
// CHECK-NEXT:  }
func.func @qdq_softmax_ui8(%ctx: !hip.context,
    %x: tensor<2x8x64xui8>) -> tensor<2x8x64xui8> {
  %in_s = hip.constant {value = dense<5.000000e-02> : tensor<f32>} : tensor<f32>
  %in_z = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %out_s = hip.constant {value = dense<3.906250e-03> : tensor<f32>} : tensor<f32>
  %out_z = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>

  %e0 = tensor.empty() : tensor<2x8x64xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %in_s : tensor<2x8x64xui8>, tensor<f32>)
      zero_point(%in_z : tensor<ui8>)
      outs(%e0 : tensor<2x8x64xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x8x64xf32>

  %e1 = tensor.empty() : tensor<2x8x64xf32>
  %s = hip.miopen.softmax(%ctx) ins(%dq : tensor<2x8x64xf32>)
      outs(%e1 : tensor<2x8x64xf32>) -> tensor<2x8x64xf32>

  %e2 = tensor.empty() : tensor<2x8x64xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%s, %out_s : tensor<2x8x64xf32>, tensor<f32>)
      zero_point(%out_z : tensor<ui8>)
      outs(%e2 : tensor<2x8x64xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 1 : i64,
       saturate = 1 : i64} : tensor<2x8x64xui8>

  return %q : tensor<2x8x64xui8>
}

// -----

// Signed 16-bit codes with a negative zero point on the output.
// CHECK-LABEL: func.func @qdq_softmax_i16
// CHECK-NOT:     hip.dequantize_linear
// CHECK-NOT:     hip.quantize_linear
// CHECK:         hip.miopen.softmax(%{{.*}}) ins(%{{.*}} : tensor<4x1000xi16>) outs(%{{.*}} : tensor<4x1000xi16>) {qdq_input_scale = 1.000000e-03 : f32, qdq_input_zp = 12 : i64, qdq_output_scale = 1.52587891E-5 : f32, qdq_output_zp = -32768 : i64} -> tensor<4x1000xi16>
func.func @qdq_softmax_i16(%ctx: !hip.context,
    %x: tensor<4x1000xi16>) -> tensor<4x1000xi16> {
  %in_s = hip.constant {value = dense<1.000000e-03> : tensor<f32>} : tensor<f32>
  %in_z = hip.constant {value = dense<12> : tensor<i16>} : tensor<i16>
  %out_s = hip.constant {value = dense<1.52587891E-5> : tensor<f32>} : tensor<f32>
  %out_z = hip.constant {value = dense<-32768> : tensor<i16>} : tensor<i16>

  %e0 = tensor.empty() : tensor<4x1000xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %in_s : tensor<4x1000xi16>, tensor<f32>)
      zero_point(%in_z : tensor<i16>)
      outs(%e0 : tensor<4x1000xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<4x1000xf32>

  %e1 = tensor.empty() : tensor<4x1000xf32>
  %s = hip.miopen.softmax(%ctx) ins(%dq : tensor<4x1000xf32>)
      outs(%e1 : tensor<4x1000xf32>) -> tensor<4x1000xf32>

  %e2 = tensor.empty() : tensor<4x1000xi16>
  %q = hip.quantize_linear(%ctx)
      ins(%s, %out_s : tensor<4x1000xf32>, tensor<f32>)
      zero_point(%out_z : tensor<i16>)
      outs(%e2 : tensor<4x1000xi16>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 1 : i64,
       saturate = 1 : i64} : tensor<4x1000xi16>

  return %q : tensor<4x1000xi16>
}

// -----

// KEEP: the float softmax has a second reader, which would keep the float
// chain alive beside the fused op.
// CHECK-LABEL: func.func @softmax_read_twice
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear
// CHECK:         %[[S:.*]] = hip.miopen.softmax(%{{.*}}) ins(%[[DQ]] : tensor<2x64xf32>)
// CHECK:         hip.quantize_linear(%{{.*}}) ins(%[[S]],
func.func @softmax_read_twice(%ctx: !hip.context,
    %x: tensor<2x64xui8>) -> (tensor<2x64xui8>, tensor<2x64xf32>) {
  %in_s = hip.constant {value = dense<5.000000e-02> : tensor<f32>} : tensor<f32>
  %in_z = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %out_s = hip.constant {value = dense<3.906250e-03> : tensor<f32>} : tensor<f32>
  %out_z = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>

  %e0 = tensor.empty() : tensor<2x64xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %in_s : tensor<2x64xui8>, tensor<f32>)
      zero_point(%in_z : tensor<ui8>)
      outs(%e0 : tensor<2x64xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x64xf32>

  %e1 = tensor.empty() : tensor<2x64xf32>
  %s = hip.miopen.softmax(%ctx) ins(%dq : tensor<2x64xf32>)
      outs(%e1 : tensor<2x64xf32>) -> tensor<2x64xf32>

  %e2 = tensor.empty() : tensor<2x64xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%s, %out_s : tensor<2x64xf32>, tensor<f32>)
      zero_point(%out_z : tensor<ui8>)
      outs(%e2 : tensor<2x64xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 1 : i64,
       saturate = 1 : i64} : tensor<2x64xui8>

  return %q, %s : tensor<2x64xui8>, tensor<2x64xf32>
}

// -----

// KEEP: a quantize that wraps around instead of saturating; the kernels
// saturate what they write.
// CHECK-LABEL: func.func @softmax_quantize_not_saturating
// CHECK:         hip.dequantize_linear
// CHECK:         hip.miopen.softmax(%{{.*}}) ins(%{{.*}} : tensor<2x64xf32>)
// CHECK:         hip.quantize_linear
func.func @softmax_quantize_not_saturating(%ctx: !hip.context,
    %x: tensor<2x64xui8>) -> tensor<2x64xui8> {
  %in_s = hip.constant {value = dense<5.000000e-02> : tensor<f32>} : tensor<f32>
  %in_z = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %out_s = hip.constant {value = dense<3.906250e-03> : tensor<f32>} : tensor<f32>
  %out_z = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>

  %e0 = tensor.empty() : tensor<2x64xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %in_s : tensor<2x64xui8>, tensor<f32>)
      zero_point(%in_z : tensor<ui8>)
      outs(%e0 : tensor<2x64xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x64xf32>

  %e1 = tensor.empty() : tensor<2x64xf32>
  %s = hip.miopen.softmax(%ctx) ins(%dq : tensor<2x64xf32>)
      outs(%e1 : tensor<2x64xf32>) -> tensor<2x64xf32>

  %e2 = tensor.empty() : tensor<2x64xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%s, %out_s : tensor<2x64xf32>, tensor<f32>)
      zero_point(%out_z : tensor<ui8>)
      outs(%e2 : tensor<2x64xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 1 : i64,
       saturate = 0 : i64} : tensor<2x64xui8>

  return %q : tensor<2x64xui8>
}

// -----

// KEEP: the chain computes in f16; the kernels dequantize to f32.
// CHECK-LABEL: func.func @softmax_in_f16
// CHECK:         hip.dequantize_linear
// CHECK:         hip.miopen.softmax(%{{.*}}) ins(%{{.*}} : tensor<2x64xf16>)
// CHECK:         hip.quantize_linear
func.func @softmax_in_f16(%ctx: !hip.context,
    %x: tensor<2x64xui8>) -> tensor<2x64xui8> {
  %in_s = hip.constant {value = dense<5.000000e-02> : tensor<f32>} : tensor<f32>
  %in_z = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %out_s = hip.constant {value = dense<3.906250e-03> : tensor<f32>} : tensor<f32>
  %out_z = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>

  %e0 = tensor.empty() : tensor<2x64xf16>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %in_s : tensor<2x64xui8>, tensor<f32>)
      zero_point(%in_z : tensor<ui8>)
      outs(%e0 : tensor<2x64xf16>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x64xf16>

  %e1 = tensor.empty() : tensor<2x64xf16>
  %s = hip.miopen.softmax(%ctx) ins(%dq : tensor<2x64xf16>)
      outs(%e1 : tensor<2x64xf16>) -> tensor<2x64xf16>

  %e2 = tensor.empty() : tensor<2x64xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%s, %out_s : tensor<2x64xf16>, tensor<f32>)
      zero_point(%out_z : tensor<ui8>)
      outs(%e2 : tensor<2x64xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 1 : i64,
       saturate = 1 : i64} : tensor<2x64xui8>

  return %q : tensor<2x64xui8>
}

// -----

// KEEP: an op whose kernel does not take quantized I/O.
// CHECK-LABEL: func.func @tanh_has_no_qdq_kernel
// CHECK:         hip.dequantize_linear
// CHECK:         hip.tanh(%{{.*}}) ins(%{{.*}} : tensor<2x64xf32>)
// CHECK:         hip.quantize_linear
func.func @tanh_has_no_qdq_kernel(%ctx: !hip.context,
    %x: tensor<2x64xui8>) -> tensor<2x64xui8> {
  %in_s = hip.constant {value = dense<5.000000e-02> : tensor<f32>} : tensor<f32>
  %in_z = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %out_s = hip.constant {value = dense<3.906250e-03> : tensor<f32>} : tensor<f32>
  %out_z = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>

  %e0 = tensor.empty() : tensor<2x64xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %in_s : tensor<2x64xui8>, tensor<f32>)
      zero_point(%in_z : tensor<ui8>)
      outs(%e0 : tensor<2x64xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x64xf32>

  %e1 = tensor.empty() : tensor<2x64xf32>
  %s = hip.tanh(%ctx) ins(%dq : tensor<2x64xf32>)
      outs(%e1 : tensor<2x64xf32>) : tensor<2x64xf32>

  %e2 = tensor.empty() : tensor<2x64xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%s, %out_s : tensor<2x64xf32>, tensor<f32>)
      zero_point(%out_z : tensor<ui8>)
      outs(%e2 : tensor<2x64xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 1 : i64,
       saturate = 1 : i64} : tensor<2x64xui8>

  return %q : tensor<2x64xui8>
}

// -----

// KEEP: two storage types; one kernel reads and writes one of them.
// CHECK-LABEL: func.func @softmax_two_storage_types
// CHECK:         hip.dequantize_linear
// CHECK:         hip.miopen.softmax(%{{.*}}) ins(%{{.*}} : tensor<2x64xf32>)
// CHECK:         hip.quantize_linear
func.func @softmax_two_storage_types(%ctx: !hip.context,
    %x: tensor<2x64xui16>) -> tensor<2x64xui8> {
  %in_s = hip.constant {value = dense<5.000000e-04> : tensor<f32>} : tensor<f32>
  %in_z = hip.constant {value = dense<32768> : tensor<ui16>} : tensor<ui16>
  %out_s = hip.constant {value = dense<3.906250e-03> : tensor<f32>} : tensor<f32>
  %out_z = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>

  %e0 = tensor.empty() : tensor<2x64xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %in_s : tensor<2x64xui16>, tensor<f32>)
      zero_point(%in_z : tensor<ui16>)
      outs(%e0 : tensor<2x64xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x64xf32>

  %e1 = tensor.empty() : tensor<2x64xf32>
  %s = hip.miopen.softmax(%ctx) ins(%dq : tensor<2x64xf32>)
      outs(%e1 : tensor<2x64xf32>) -> tensor<2x64xf32>

  %e2 = tensor.empty() : tensor<2x64xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%s, %out_s : tensor<2x64xf32>, tensor<f32>)
      zero_point(%out_z : tensor<ui8>)
      outs(%e2 : tensor<2x64xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 1 : i64,
       saturate = 1 : i64} : tensor<2x64xui8>

  return %q : tensor<2x64xui8>
}

// -----

// KEEP: a per-axis scale on the dequantize has no single value for the
// kernel.
// CHECK-LABEL: func.func @softmax_per_axis_scale
// CHECK:         hip.dequantize_linear
// CHECK:         hip.miopen.softmax(%{{.*}}) ins(%{{.*}} : tensor<2x4xf32>)
// CHECK:         hip.quantize_linear
func.func @softmax_per_axis_scale(%ctx: !hip.context,
    %x: tensor<2x4xui8>) -> tensor<2x4xui8> {
  %in_s = hip.constant {value = dense<[5.000000e-02, 1.000000e-01]> : tensor<2xf32>} : tensor<2xf32>
  %in_z = hip.constant {value = dense<[128, 100]> : tensor<2xui8>} : tensor<2xui8>
  %out_s = hip.constant {value = dense<3.906250e-03> : tensor<f32>} : tensor<f32>
  %out_z = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>

  %e0 = tensor.empty() : tensor<2x4xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %in_s : tensor<2x4xui8>, tensor<2xf32>)
      zero_point(%in_z : tensor<2xui8>)
      outs(%e0 : tensor<2x4xf32>)
      {axis = 0 : i64, block_size = 0 : i64} : tensor<2x4xf32>

  %e1 = tensor.empty() : tensor<2x4xf32>
  %s = hip.miopen.softmax(%ctx) ins(%dq : tensor<2x4xf32>)
      outs(%e1 : tensor<2x4xf32>) -> tensor<2x4xf32>

  %e2 = tensor.empty() : tensor<2x4xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%s, %out_s : tensor<2x4xf32>, tensor<f32>)
      zero_point(%out_z : tensor<ui8>)
      outs(%e2 : tensor<2x4xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 1 : i64,
       saturate = 1 : i64} : tensor<2x4xui8>

  return %q : tensor<2x4xui8>
}

// -----

// An average pool keeps its window attributes and takes the parameters of
// the two ends.
// CHECK-LABEL: func.func @qdq_average_pool
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x4x8x8xui8>) -> tensor<1x4x4x4xui8> {
// CHECK-NEXT:    %[[INIT:.*]] = tensor.empty() : tensor<1x4x4x4xui8>
// CHECK-NEXT:    %[[P:.*]] = hip.pool(%[[CTX]]) ins(%[[X]] : tensor<1x4x8x8xui8>) outs(%[[INIT]] : tensor<1x4x4x4xui8>) {ceil_mode = 0 : i64, count_include_pad = 1 : i64, dilations = [1, 1], kernel_shape = [3, 3], pads = [1, 1, 1, 1], pool_mode = 0 : i64, qdq_input_scale = 2.000000e-02 : f32, qdq_input_zp = 128 : i64, qdq_output_scale = 3.500000e-02 : f32, qdq_output_zp = 110 : i64, storage_order = 0 : i64, strides = [2, 2]} : tensor<1x4x4x4xui8>
// CHECK-NEXT:    return %[[P]] : tensor<1x4x4x4xui8>
// CHECK-NEXT:  }
func.func @qdq_average_pool(%ctx: !hip.context,
    %x: tensor<1x4x8x8xui8>) -> tensor<1x4x4x4xui8> {
  %in_s = hip.constant {value = dense<2.000000e-02> : tensor<f32>} : tensor<f32>
  %in_z = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %out_s = hip.constant {value = dense<3.500000e-02> : tensor<f32>} : tensor<f32>
  %out_z = hip.constant {value = dense<110> : tensor<ui8>} : tensor<ui8>

  %e0 = tensor.empty() : tensor<1x4x8x8xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %in_s : tensor<1x4x8x8xui8>, tensor<f32>)
      zero_point(%in_z : tensor<ui8>)
      outs(%e0 : tensor<1x4x8x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x4x8x8xf32>

  %e1 = tensor.empty() : tensor<1x4x4x4xf32>

  %p = hip.pool(%ctx) ins(%dq : tensor<1x4x8x8xf32>)
      outs(%e1 : tensor<1x4x4x4xf32>)
      {ceil_mode = 0 : i64, count_include_pad = 1 : i64, dilations = [1, 1], kernel_shape = [3, 3], p = 2 : i64, pads = [1, 1, 1, 1], pool_mode = 0 : i64, storage_order = 0 : i64, strides = [2, 2]} : tensor<1x4x4x4xf32>

  %e2 = tensor.empty() : tensor<1x4x4x4xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%p, %out_s : tensor<1x4x4x4xf32>, tensor<f32>)
      zero_point(%out_z : tensor<ui8>)
      outs(%e2 : tensor<1x4x4x4xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 1 : i64,
       saturate = 1 : i64} : tensor<1x4x4x4xui8>

  return %q : tensor<1x4x4x4xui8>
}

// -----

// A max pool whose two ends differ: the float kernel takes the maximum of
// the dequantized window and quantizes it.
// CHECK-LABEL: func.func @qdq_max_pool_two_scales
// CHECK-NOT:     hip.dequantize_linear
// CHECK-NOT:     hip.quantize_linear
// CHECK:         hip.pool(%{{.*}}) ins(%{{.*}} : tensor<1x4x8x8xi16>) outs(%{{.*}} : tensor<1x4x4x4xi16>)
// CHECK-SAME:    pool_mode = 1 : i64, qdq_input_scale = 1.000000e-03 : f32, qdq_input_zp = 0 : i64, qdq_output_scale = 2.000000e-03 : f32, qdq_output_zp = -7 : i64
func.func @qdq_max_pool_two_scales(%ctx: !hip.context,
    %x: tensor<1x4x8x8xi16>) -> tensor<1x4x4x4xi16> {
  %in_s = hip.constant {value = dense<1.000000e-03> : tensor<f32>} : tensor<f32>
  %in_z = hip.constant {value = dense<0> : tensor<i16>} : tensor<i16>
  %out_s = hip.constant {value = dense<2.000000e-03> : tensor<f32>} : tensor<f32>
  %out_z = hip.constant {value = dense<-7> : tensor<i16>} : tensor<i16>

  %e0 = tensor.empty() : tensor<1x4x8x8xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %in_s : tensor<1x4x8x8xi16>, tensor<f32>)
      zero_point(%in_z : tensor<i16>)
      outs(%e0 : tensor<1x4x8x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x4x8x8xf32>

  %e1 = tensor.empty() : tensor<1x4x4x4xf32>

  %p = hip.pool(%ctx) ins(%dq : tensor<1x4x8x8xf32>)
      outs(%e1 : tensor<1x4x4x4xf32>)
      {ceil_mode = 0 : i64, count_include_pad = 0 : i64, dilations = [1, 1], kernel_shape = [2, 2], p = 2 : i64, pads = [0, 0, 0, 0], pool_mode = 1 : i64, storage_order = 0 : i64, strides = [2, 2]} : tensor<1x4x4x4xf32>

  %e2 = tensor.empty() : tensor<1x4x4x4xi16>
  %q = hip.quantize_linear(%ctx)
      ins(%p, %out_s : tensor<1x4x4x4xf32>, tensor<f32>)
      zero_point(%out_z : tensor<i16>)
      outs(%e2 : tensor<1x4x4x4xi16>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 1 : i64,
       saturate = 1 : i64} : tensor<1x4x4x4xi16>

  return %q : tensor<1x4x4x4xi16>
}

// -----

// KEEP: a max pool that also returns the argmax indices; there is no
// quantized form of those.
// CHECK-LABEL: func.func @max_pool_with_indices
// CHECK:         hip.dequantize_linear
// CHECK:         hip.pool(%{{.*}}) ins(%{{.*}} : tensor<1x4x8x8xf32>)
// CHECK:         hip.quantize_linear
func.func @max_pool_with_indices(%ctx: !hip.context,
    %x: tensor<1x4x8x8xui8>) -> tensor<1x4x4x4xui8> {
  %in_s = hip.constant {value = dense<2.000000e-02> : tensor<f32>} : tensor<f32>
  %in_z = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %out_s = hip.constant {value = dense<3.500000e-02> : tensor<f32>} : tensor<f32>
  %out_z = hip.constant {value = dense<110> : tensor<ui8>} : tensor<ui8>

  %e0 = tensor.empty() : tensor<1x4x8x8xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %in_s : tensor<1x4x8x8xui8>, tensor<f32>)
      zero_point(%in_z : tensor<ui8>)
      outs(%e0 : tensor<1x4x8x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x4x8x8xf32>

  %e1 = tensor.empty() : tensor<1x4x4x4xf32>
  %ei = tensor.empty() : tensor<1x4x4x4xi64>
  %p, %idx = hip.pool(%ctx) ins(%dq : tensor<1x4x8x8xf32>)
      outs(%e1, %ei : tensor<1x4x4x4xf32>, tensor<1x4x4x4xi64>)
      {ceil_mode = 0 : i64, count_include_pad = 0 : i64, dilations = [1, 1], kernel_shape = [2, 2], p = 2 : i64, pads = [0, 0, 0, 0], pool_mode = 1 : i64, storage_order = 0 : i64, strides = [2, 2]} : tensor<1x4x4x4xf32>, tensor<1x4x4x4xi64>

  %e2 = tensor.empty() : tensor<1x4x4x4xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%p, %out_s : tensor<1x4x4x4xf32>, tensor<f32>)
      zero_point(%out_z : tensor<ui8>)
      outs(%e2 : tensor<1x4x4x4xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 1 : i64,
       saturate = 1 : i64} : tensor<1x4x4x4xui8>

  return %q : tensor<1x4x4x4xui8>
}

// -----

// A layer norm: the rows become codes, scale and bias stay fp32.
// CHECK-LABEL: func.func @qdq_layer_norm
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x197x768xui8>, %[[G:.*]]: tensor<768xf32>, %[[B:.*]]: tensor<768xf32>) -> tensor<2x197x768xui8> {
// CHECK-NEXT:    %[[INIT:.*]] = tensor.empty() : tensor<2x197x768xui8>
// CHECK-NEXT:    %[[N:.*]] = hip.layer_norm(%[[CTX]]) ins(%[[X]], %[[G]], %[[B]] : tensor<2x197x768xui8>, tensor<768xf32>, tensor<768xf32>) outs(%[[INIT]] : tensor<2x197x768xui8>) {qdq_input_scale = 2.000000e-02 : f32, qdq_input_zp = 128 : i64, qdq_output_scale = 3.500000e-02 : f32, qdq_output_zp = 110 : i64} : tensor<2x197x768xui8>
// CHECK-NEXT:    return %[[N]] : tensor<2x197x768xui8>
// CHECK-NEXT:  }
func.func @qdq_layer_norm(%ctx: !hip.context, %x: tensor<2x197x768xui8>,
    %g: tensor<768xf32>, %b: tensor<768xf32>) -> tensor<2x197x768xui8> {
  %in_s = hip.constant {value = dense<2.000000e-02> : tensor<f32>} : tensor<f32>
  %in_z = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %out_s = hip.constant {value = dense<3.500000e-02> : tensor<f32>} : tensor<f32>
  %out_z = hip.constant {value = dense<110> : tensor<ui8>} : tensor<ui8>

  %e0 = tensor.empty() : tensor<2x197x768xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %in_s : tensor<2x197x768xui8>, tensor<f32>)
      zero_point(%in_z : tensor<ui8>)
      outs(%e0 : tensor<2x197x768xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x197x768xf32>

  %e1 = tensor.empty() : tensor<2x197x768xf32>
  %n = hip.layer_norm(%ctx)
      ins(%dq, %g, %b : tensor<2x197x768xf32>, tensor<768xf32>, tensor<768xf32>)
      outs(%e1 : tensor<2x197x768xf32>) : tensor<2x197x768xf32>

  %e2 = tensor.empty() : tensor<2x197x768xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%n, %out_s : tensor<2x197x768xf32>, tensor<f32>)
      zero_point(%out_z : tensor<ui8>)
      outs(%e2 : tensor<2x197x768xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 1 : i64,
       saturate = 1 : i64} : tensor<2x197x768xui8>

  return %q : tensor<2x197x768xui8>
}

// -----

// A residual layer norm whose two addends come from dequantizes: both stay
// codes, the skip with its own parameters (qdq_input2_*).
// CHECK-LABEL: func.func @qdq_skip_layer_norm
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x197x768xui16>, %[[S:.*]]: tensor<2x197x768xui16>, %[[G:.*]]: tensor<768xf32>, %[[B:.*]]: tensor<768xf32>) -> tensor<2x197x768xui16> {
// CHECK-NEXT:    %[[INIT:.*]] = tensor.empty() : tensor<2x197x768xui16>
// CHECK-NEXT:    %[[N:.*]] = hip.skip_layer_norm(%[[CTX]]) ins(%[[X]], %[[S]], %[[G]] : tensor<2x197x768xui16>, tensor<2x197x768xui16>, tensor<768xf32>, beta %[[B]] : tensor<768xf32>) outs(%[[INIT]] : tensor<2x197x768xui16>) {epsilon = 9.99999974E-6 : f32, qdq_input2_scale = 3.000000e-04 : f32, qdq_input2_zp = 29000 : i64, qdq_input_scale = 2.000000e-04 : f32, qdq_input_zp = 30000 : i64, qdq_output_scale = 1.250000e-04 : f32, qdq_output_zp = 31000 : i64} : tensor<2x197x768xui16>
// CHECK-NEXT:    return %[[N]] : tensor<2x197x768xui16>
// CHECK-NEXT:  }
func.func @qdq_skip_layer_norm(%ctx: !hip.context, %x: tensor<2x197x768xui16>,
    %skip: tensor<2x197x768xui16>, %g: tensor<768xf32>, %b: tensor<768xf32>)
    -> tensor<2x197x768xui16> {
  %x_s = hip.constant {value = dense<2.000000e-04> : tensor<f32>} : tensor<f32>
  %x_z = hip.constant {value = dense<30000> : tensor<ui16>} : tensor<ui16>
  %k_s = hip.constant {value = dense<3.000000e-04> : tensor<f32>} : tensor<f32>
  %k_z = hip.constant {value = dense<29000> : tensor<ui16>} : tensor<ui16>
  %out_s = hip.constant {value = dense<1.250000e-04> : tensor<f32>} : tensor<f32>
  %out_z = hip.constant {value = dense<31000> : tensor<ui16>} : tensor<ui16>

  %e0 = tensor.empty() : tensor<2x197x768xf32>
  %dx = hip.dequantize_linear(%ctx)
      ins(%x, %x_s : tensor<2x197x768xui16>, tensor<f32>)
      zero_point(%x_z : tensor<ui16>)
      outs(%e0 : tensor<2x197x768xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x197x768xf32>
  %e1 = tensor.empty() : tensor<2x197x768xf32>
  %dk = hip.dequantize_linear(%ctx)
      ins(%skip, %k_s : tensor<2x197x768xui16>, tensor<f32>)
      zero_point(%k_z : tensor<ui16>)
      outs(%e1 : tensor<2x197x768xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x197x768xf32>

  %e2 = tensor.empty() : tensor<2x197x768xf32>
  %n = hip.skip_layer_norm(%ctx)
      ins(%dx, %dk, %g : tensor<2x197x768xf32>, tensor<2x197x768xf32>, tensor<768xf32>,
          beta %b : tensor<768xf32>)
      outs(%e2 : tensor<2x197x768xf32>)
      {epsilon = 9.99999974E-6 : f32} : tensor<2x197x768xf32>

  %e3 = tensor.empty() : tensor<2x197x768xui16>
  %q = hip.quantize_linear(%ctx)
      ins(%n, %out_s : tensor<2x197x768xf32>, tensor<f32>)
      zero_point(%out_z : tensor<ui16>)
      outs(%e3 : tensor<2x197x768xui16>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 1 : i64,
       saturate = 1 : i64} : tensor<2x197x768xui16>

  return %q : tensor<2x197x768xui16>
}

// -----

// KEEP: only the input of the residual layer norm comes from a dequantize;
// the float skip has no codes for the kernel to read.
// CHECK-LABEL: func.func @skip_layer_norm_float_skip
// CHECK:         hip.dequantize_linear
// CHECK:         hip.skip_layer_norm(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<2x64xf32>, tensor<2x64xf32>, tensor<64xf32>)
// CHECK:         hip.quantize_linear
func.func @skip_layer_norm_float_skip(%ctx: !hip.context, %x: tensor<2x64xui8>,
    %skip: tensor<2x64xf32>, %g: tensor<64xf32>) -> tensor<2x64xui8> {
  %x_s = hip.constant {value = dense<2.000000e-02> : tensor<f32>} : tensor<f32>
  %x_z = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %e0 = tensor.empty() : tensor<2x64xf32>
  %dx = hip.dequantize_linear(%ctx)
      ins(%x, %x_s : tensor<2x64xui8>, tensor<f32>)
      zero_point(%x_z : tensor<ui8>)
      outs(%e0 : tensor<2x64xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x64xf32>
  %e2 = tensor.empty() : tensor<2x64xf32>
  %n = hip.skip_layer_norm(%ctx)
      ins(%dx, %skip, %g : tensor<2x64xf32>, tensor<2x64xf32>, tensor<64xf32>)
      outs(%e2 : tensor<2x64xf32>)
      {epsilon = 9.99999974E-6 : f32} : tensor<2x64xf32>
  %e3 = tensor.empty() : tensor<2x64xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%n, %x_s : tensor<2x64xf32>, tensor<f32>)
      zero_point(%x_z : tensor<ui8>)
      outs(%e3 : tensor<2x64xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 1 : i64,
       saturate = 1 : i64} : tensor<2x64xui8>
  return %q : tensor<2x64xui8>
}

// -----

// A group norm with its fused SiLU, channels first: the attributes stay.
// CHECK-LABEL: func.func @qdq_group_norm
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x32x16x16xi8>, %[[G:.*]]: tensor<32xf32>, %[[B:.*]]: tensor<32xf32>) -> tensor<1x32x16x16xi8> {
// CHECK-NEXT:    %[[INIT:.*]] = tensor.empty() : tensor<1x32x16x16xi8>
// CHECK-NEXT:    %[[N:.*]] = hip.group_norm(%[[CTX]]) ins(%[[X]], %[[G]], %[[B]] : tensor<1x32x16x16xi8>, tensor<32xf32>, tensor<32xf32>) outs(%[[INIT]] : tensor<1x32x16x16xi8>) {activation = 1 : i64, channels_last = 0 : i64, groups = 8 : i64, qdq_input_scale = 5.000000e-02 : f32, qdq_input_zp = -7 : i64, qdq_output_scale = 3.000000e-02 : f32, qdq_output_zp = 3 : i64} : tensor<1x32x16x16xi8>
// CHECK-NEXT:    return %[[N]] : tensor<1x32x16x16xi8>
// CHECK-NEXT:  }
func.func @qdq_group_norm(%ctx: !hip.context, %x: tensor<1x32x16x16xi8>,
    %g: tensor<32xf32>, %b: tensor<32xf32>) -> tensor<1x32x16x16xi8> {
  %in_s = hip.constant {value = dense<5.000000e-02> : tensor<f32>} : tensor<f32>
  %in_z = hip.constant {value = dense<-7> : tensor<i8>} : tensor<i8>
  %out_s = hip.constant {value = dense<3.000000e-02> : tensor<f32>} : tensor<f32>
  %out_z = hip.constant {value = dense<3> : tensor<i8>} : tensor<i8>

  %e0 = tensor.empty() : tensor<1x32x16x16xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %in_s : tensor<1x32x16x16xi8>, tensor<f32>)
      zero_point(%in_z : tensor<i8>)
      outs(%e0 : tensor<1x32x16x16xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x32x16x16xf32>

  %e1 = tensor.empty() : tensor<1x32x16x16xf32>
  %n = hip.group_norm(%ctx)
      ins(%dq, %g, %b : tensor<1x32x16x16xf32>, tensor<32xf32>, tensor<32xf32>)
      outs(%e1 : tensor<1x32x16x16xf32>)
      {groups = 8 : i64, activation = 1 : i64, channels_last = 0 : i64} : tensor<1x32x16x16xf32>

  %e2 = tensor.empty() : tensor<1x32x16x16xi8>
  %q = hip.quantize_linear(%ctx)
      ins(%n, %out_s : tensor<1x32x16x16xf32>, tensor<f32>)
      zero_point(%out_z : tensor<i8>)
      outs(%e2 : tensor<1x32x16x16xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 1 : i64,
       saturate = 1 : i64} : tensor<1x32x16x16xi8>

  return %q : tensor<1x32x16x16xi8>
}

// -----

// An instance norm.
// CHECK-LABEL: func.func @qdq_instance_norm
// CHECK-NOT:     hip.dequantize_linear
// CHECK-NOT:     hip.quantize_linear
// CHECK:         hip.instance_norm(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<2x16x8x8xui16>, tensor<16xf32>, tensor<16xf32>) outs(%{{.*}} : tensor<2x16x8x8xui16>) {qdq_input_scale = 2.000000e-04 : f32, qdq_input_zp = 30000 : i64, qdq_output_scale = 1.250000e-04 : f32, qdq_output_zp = 31000 : i64}
func.func @qdq_instance_norm(%ctx: !hip.context, %x: tensor<2x16x8x8xui16>,
    %g: tensor<16xf32>, %b: tensor<16xf32>) -> tensor<2x16x8x8xui16> {
  %in_s = hip.constant {value = dense<2.000000e-04> : tensor<f32>} : tensor<f32>
  %in_z = hip.constant {value = dense<30000> : tensor<ui16>} : tensor<ui16>
  %out_s = hip.constant {value = dense<1.250000e-04> : tensor<f32>} : tensor<f32>
  %out_z = hip.constant {value = dense<31000> : tensor<ui16>} : tensor<ui16>

  %e0 = tensor.empty() : tensor<2x16x8x8xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %in_s : tensor<2x16x8x8xui16>, tensor<f32>)
      zero_point(%in_z : tensor<ui16>)
      outs(%e0 : tensor<2x16x8x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x16x8x8xf32>

  %e1 = tensor.empty() : tensor<2x16x8x8xf32>
  %n = hip.instance_norm(%ctx)
      ins(%dq, %g, %b : tensor<2x16x8x8xf32>, tensor<16xf32>, tensor<16xf32>)
      outs(%e1 : tensor<2x16x8x8xf32>) : tensor<2x16x8x8xf32>

  %e2 = tensor.empty() : tensor<2x16x8x8xui16>
  %q = hip.quantize_linear(%ctx)
      ins(%n, %out_s : tensor<2x16x8x8xf32>, tensor<f32>)
      zero_point(%out_z : tensor<ui16>)
      outs(%e2 : tensor<2x16x8x8xui16>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 1 : i64,
       saturate = 1 : i64} : tensor<2x16x8x8xui16>

  return %q : tensor<2x16x8x8xui16>
}

// -----

// A batch norm: the four per-channel vectors stay fp32.
// CHECK-LABEL: func.func @qdq_batch_norm
// CHECK-NOT:     hip.dequantize_linear
// CHECK-NOT:     hip.quantize_linear
// CHECK:         hip.batch_norm(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : tensor<2x16x8x8xui8>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>) outs(%{{.*}} : tensor<2x16x8x8xui8>) {qdq_input_scale = 2.000000e-02 : f32, qdq_input_zp = 128 : i64, qdq_output_scale = 3.000000e-02 : f32, qdq_output_zp = 121 : i64}
func.func @qdq_batch_norm(%ctx: !hip.context, %x: tensor<2x16x8x8xui8>,
    %g: tensor<16xf32>, %b: tensor<16xf32>, %m: tensor<16xf32>,
    %v: tensor<16xf32>) -> tensor<2x16x8x8xui8> {
  %in_s = hip.constant {value = dense<2.000000e-02> : tensor<f32>} : tensor<f32>
  %in_z = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %out_s = hip.constant {value = dense<3.000000e-02> : tensor<f32>} : tensor<f32>
  %out_z = hip.constant {value = dense<121> : tensor<ui8>} : tensor<ui8>

  %e0 = tensor.empty() : tensor<2x16x8x8xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %in_s : tensor<2x16x8x8xui8>, tensor<f32>)
      zero_point(%in_z : tensor<ui8>)
      outs(%e0 : tensor<2x16x8x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x16x8x8xf32>

  %e1 = tensor.empty() : tensor<2x16x8x8xf32>
  %n = hip.batch_norm(%ctx)
      ins(%dq, %g, %b, %m, %v : tensor<2x16x8x8xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>)
      outs(%e1 : tensor<2x16x8x8xf32>) : tensor<2x16x8x8xf32>

  %e2 = tensor.empty() : tensor<2x16x8x8xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%n, %out_s : tensor<2x16x8x8xf32>, tensor<f32>)
      zero_point(%out_z : tensor<ui8>)
      outs(%e2 : tensor<2x16x8x8xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 1 : i64,
       saturate = 1 : i64} : tensor<2x16x8x8xui8>

  return %q : tensor<2x16x8x8xui8>
}

// -----

// KEEP: a quantize that asks for another precision than fp32 (10 is FLOAT16
// in the ONNX enum). The kernels divide in fp32.
// CHECK-LABEL: func.func @quantize_precision_f16_stays
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear
// CHECK:         %[[S:.*]] = hip.miopen.softmax(%{{.*}}) ins(%[[DQ]] : tensor<2x8x64xf32>)
// CHECK:         %[[Q:.*]] = hip.quantize_linear(%{{.*}}) ins(%[[S]],
// CHECK:         return %[[Q]]
func.func @quantize_precision_f16_stays(%ctx: !hip.context,
    %x: tensor<2x8x64xui8>) -> tensor<2x8x64xui8> {
  %in_s = hip.constant {value = dense<5.000000e-02> : tensor<f32>} : tensor<f32>
  %in_z = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %out_s = hip.constant {value = dense<3.906250e-03> : tensor<f32>} : tensor<f32>
  %out_z = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>

  %e0 = tensor.empty() : tensor<2x8x64xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %in_s : tensor<2x8x64xui8>, tensor<f32>)
      zero_point(%in_z : tensor<ui8>)
      outs(%e0 : tensor<2x8x64xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x8x64xf32>

  %e1 = tensor.empty() : tensor<2x8x64xf32>
  %s = hip.miopen.softmax(%ctx) ins(%dq : tensor<2x8x64xf32>)
      outs(%e1 : tensor<2x8x64xf32>) -> tensor<2x8x64xf32>

  %e2 = tensor.empty() : tensor<2x8x64xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%s, %out_s : tensor<2x8x64xf32>, tensor<f32>)
      zero_point(%out_z : tensor<ui8>)
      outs(%e2 : tensor<2x8x64xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 10 : i64,
       saturate = 1 : i64} : tensor<2x8x64xui8>

  return %q : tensor<2x8x64xui8>
}
