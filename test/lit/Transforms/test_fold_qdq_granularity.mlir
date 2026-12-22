// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-fold-qdq-to-quant-types for every ONNX Q/DQ granularity: per-axis Q/DQ
// become UniformQuantizedPerAxisType, blocked ones UniformQuantizedSubChannelType,
// and packed_int4 storage 4-bit storage types (in an 8-bit tensor). The op is
// whatever quant-capable op consumes them; no kernel is checked here. With
// fold-per-axis-and-blocked=false (the production setting) only per-tensor,
// unpacked Q/DQ fold, and the rest stays for the Q-specific fusions.

// RUN: hip-mlir-opt --split-input-file --hip-fold-qdq-to-quant-types %s | FileCheck %s
// RUN: hip-mlir-opt --split-input-file \
// RUN:   --hip-fold-qdq-to-quant-types="fold-per-axis-and-blocked=false" %s \
// RUN:   | FileCheck %s --check-prefix=OFF

// A per-column weight: the per-tensor activation and the per-axis weight fold.
// CHECK-LABEL: func.func @per_column_weight
// CHECK:         %[[QW:.*]] = hip.storage_cast %{{.*}} : tensor<8x6xi8> to tensor<8x6x!quant.uniform<i8:f32:1, {0.10000000149011612,0.20000000298023224,0.30000001192092896,0.40000000596046448,5.000000e-01,0.60000002384185791}>>
// CHECK:         %[[M:.*]] = hip.matmul(%{{.*}}) ins(%{{.*}}, %[[QW]] : tensor<4x8x!quant.uniform<u16:f32, 2.500000e-01:32768>>, tensor<8x6x!quant.uniform<i8:f32:1, {{.*}}>>) outs(%{{.*}} : tensor<4x6x!quant.uniform<u16:f32, 5.000000e-01:32768>>)
// CHECK-NEXT:    hip.storage_cast %[[M]]
// CHECK-NOT:     hip.dequantize_linear
// OFF-LABEL:   func.func @per_column_weight
// OFF:           hip.matmul(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<4x8xf32>, tensor<8x6xf32>)
// OFF-NOT:       hip.storage_cast
func.func @per_column_weight(%ctx: !hip.context, %a: tensor<4x8xui16>, %w: tensor<8x6xi8>) -> tensor<4x6xui16> {
  %sa = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %sy = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %sw = hip.constant {value = dense<[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]> : tensor<6xf32>} : tensor<6xf32>
  %za = hip.constant {value = dense<32768> : tensor<ui16>} : tensor<ui16>
  %zw = hip.constant {value = dense<[0, 0, 0, 0, 0, 0]> : tensor<6xi8>} : tensor<6xi8>
  %da_e = tensor.empty() : tensor<4x8xf32>
  %da = hip.dequantize_linear(%ctx)
      ins(%a, %sa : tensor<4x8xui16>, tensor<f32>)
      zero_point(%za : tensor<ui16>)
      outs(%da_e : tensor<4x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<4x8xf32>
  %e1 = tensor.empty() : tensor<8x6xf32>
  %dw = hip.dequantize_linear(%ctx) ins(%w, %sw : tensor<8x6xi8>, tensor<6xf32>)
      zero_point(%zw : tensor<6xi8>) outs(%e1 : tensor<8x6xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<8x6xf32>
  %e = tensor.empty() : tensor<4x6xf32>
  %m = hip.matmul(%ctx) ins(%da, %dw : tensor<4x8xf32>, tensor<8x6xf32>) outs(%e : tensor<4x6xf32>) : tensor<4x6xf32>
  %y_e = tensor.empty() : tensor<4x6xui16>
  %y = hip.quantize_linear(%ctx) ins(%m, %sy : tensor<4x6xf32>, tensor<f32>)
      zero_point(%za : tensor<ui16>) outs(%y_e : tensor<4x6xui16>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<4x6xui16>
  return %y : tensor<4x6xui16>
}

// -----

// Per-axis on both sides of an attached op; a negative axis is normalized, a
// per-index zero point is kept, and a splat scale with differing zero points is
// still per-axis.
// CHECK-LABEL: func.func @per_axis_in_and_out
// CHECK:         hip.storage_cast %{{.*}} : tensor<2x3xui8> to tensor<2x3x!quant.uniform<u8:f32:0, {2.500000e-01:1,2.500000e-01:2}>>
// CHECK:         %[[G:.*]] = hip.gelu(%{{.*}}) ins(%{{.*}} : tensor<2x3x!quant.uniform<u8:f32:0, {{.*}}>>) outs(%{{.*}} : tensor<2x3x!quant.uniform<u8:f32:1, {5.000000e-01,1.000000e+00,2.000000e+00}>>)
// CHECK-NEXT:    hip.storage_cast %[[G]] : tensor<2x3x!quant.uniform<u8:f32:1, {{.*}}>> to tensor<2x3xui8>
// CHECK-NOT:     hip.quantize_linear
// OFF-LABEL:   func.func @per_axis_in_and_out
// OFF:           hip.gelu(%{{.*}}) ins(%{{.*}} : tensor<2x3xf32>) outs(%{{.*}} : tensor<2x3xf32>)
// OFF:           hip.quantize_linear
func.func @per_axis_in_and_out(%ctx: !hip.context, %x: tensor<2x3xui8>) -> tensor<2x3xui8> {
  %sx = hip.constant {value = dense<0.25> : tensor<2xf32>} : tensor<2xf32>
  %zx = hip.constant {value = dense<[1, 2]> : tensor<2xui8>} : tensor<2xui8>
  %sy = hip.constant {value = dense<[0.5, 1.0, 2.0]> : tensor<3xf32>} : tensor<3xf32>
  %dx_e = tensor.empty() : tensor<2x3xf32>
  %dx = hip.dequantize_linear(%ctx)
      ins(%x, %sx : tensor<2x3xui8>, tensor<2xf32>)
      zero_point(%zx : tensor<2xui8>)
      outs(%dx_e : tensor<2x3xf32>)
      {axis = -2 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e = tensor.empty() : tensor<2x3xf32>
  %g = hip.gelu(%ctx) ins(%dx : tensor<2x3xf32>) outs(%e : tensor<2x3xf32>) : tensor<2x3xf32>
  %y_e = tensor.empty() : tensor<2x3xui8>
  %y = hip.quantize_linear(%ctx) ins(%g, %sy : tensor<2x3xf32>, tensor<3xf32>)
      outs(%y_e : tensor<2x3xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<2x3xui8>
  return %y : tensor<2x3xui8>
}

// -----

// Blocked weight-only matmul: blocks of 4 along K (axis 0), one scale per
// column. The sub-channel scales take the expressed type (f16); an absent zero
// point is zeros.
// CHECK-LABEL: func.func @blocked_weight_only
// CHECK-SAME:    %[[A:[^:]*]]: tensor<2x8xf16>
// CHECK:         %[[QW:.*]] = hip.storage_cast %{{.*}} : tensor<8x3xi8> to tensor<8x3x!quant.uniform<i8:f16:{0:4, 1:1}, {{\{}}{1.000000e+00, 2.000000e+00, 3.000000e+00}, {4.000000e+00, 5.000000e+00, 6.000000e+00}}>>
// CHECK:         hip.matmul(%{{.*}}) ins(%[[A]], %[[QW]] : tensor<2x8xf16>, tensor<8x3x!quant.uniform<i8:f16:{0:4, 1:1}, {{.*}}>>) outs(%{{.*}} : tensor<2x3xf16>)
// CHECK-NOT:     hip.dequantize_linear
// OFF-LABEL:   func.func @blocked_weight_only
// OFF:           hip.dequantize_linear
// OFF-NOT:       hip.storage_cast
func.func @blocked_weight_only(%ctx: !hip.context, %a: tensor<2x8xf16>) -> tensor<2x3xf16> {
  %w = hip.constant {value = dense<1> : tensor<8x3xi8>} : tensor<8x3xi8>
  %sw = hip.constant {value = dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]> : tensor<2x3xf16>} : tensor<2x3xf16>
  %dw_e = tensor.empty() : tensor<8x3xf16>
  %dw = hip.dequantize_linear(%ctx)
      ins(%w, %sw : tensor<8x3xi8>, tensor<2x3xf16>)
      outs(%dw_e : tensor<8x3xf16>)
      {axis = 0 : i64, block_size = 4 : i64} : tensor<8x3xf16>
  %e = tensor.empty() : tensor<2x3xf16>
  %m = hip.matmul(%ctx) ins(%a, %dw : tensor<2x8xf16>, tensor<8x3xf16>) outs(%e : tensor<2x3xf16>) : tensor<2x3xf16>
  return %m : tensor<2x3xf16>
}

// -----

// Blocked with per-block zero points, along the last axis.
// CHECK-LABEL: func.func @blocked_zero_points
// CHECK:         hip.storage_cast %{{.*}} : tensor<2x4xui8> to tensor<2x4x!quant.uniform<u8:f32:{0:1, 1:2}, {{\{}}{1.000000e+00:1, 2.000000e+00:2}, {3.000000e+00:3, 4.000000e+00:4}}>>
// CHECK:         hip.gelu
// CHECK-NOT:     hip.dequantize_linear
func.func @blocked_zero_points(%ctx: !hip.context, %x: tensor<2x4xui8>) -> tensor<2x4xf32> {
  %s = hip.constant {value = dense<[[1.0, 2.0], [3.0, 4.0]]> : tensor<2x2xf32>} : tensor<2x2xf32>
  %z = hip.constant {value = dense<[[1, 2], [3, 4]]> : tensor<2x2xui8>} : tensor<2x2xui8>
  %d_e = tensor.empty() : tensor<2x4xf32>
  %d = hip.dequantize_linear(%ctx)
      ins(%x, %s : tensor<2x4xui8>, tensor<2x2xf32>)
      zero_point(%z : tensor<2x2xui8>)
      outs(%d_e : tensor<2x4xf32>)
      {axis = 1 : i64, block_size = 2 : i64} : tensor<2x4xf32>
  %e = tensor.empty() : tensor<2x4xf32>
  %g = hip.gelu(%ctx) ins(%d : tensor<2x4xf32>) outs(%e : tensor<2x4xf32>) : tensor<2x4xf32>
  return %g : tensor<2x4xf32>
}

// -----

// A partial last block, as ONNX allows: 6 rows in blocks of 4 have
// ceil(6 / 4) = 2 rows of scales, the second for the last 2 rows.
// CHECK-LABEL: func.func @blocked_partial_last_block
// CHECK:         hip.storage_cast %{{.*}} : tensor<6x3xi8> to tensor<6x3x!quant.uniform<i8:f32:{0:4, 1:1}, {{\{}}{1.000000e+00, 2.000000e+00, 3.000000e+00}, {4.000000e+00, 5.000000e+00, 6.000000e+00}}>>
// CHECK-NOT:     hip.dequantize_linear
func.func @blocked_partial_last_block(%ctx: !hip.context, %a: tensor<2x6xf32>) -> tensor<2x3xf32> {
  %w = hip.constant {value = dense<1> : tensor<6x3xi8>} : tensor<6x3xi8>
  %sw = hip.constant {value = dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]> : tensor<2x3xf32>} : tensor<2x3xf32>
  %dw_e = tensor.empty() : tensor<6x3xf32>
  %dw = hip.dequantize_linear(%ctx)
      ins(%w, %sw : tensor<6x3xi8>, tensor<2x3xf32>)
      outs(%dw_e : tensor<6x3xf32>)
      {axis = 0 : i64, block_size = 4 : i64} : tensor<6x3xf32>
  %e = tensor.empty() : tensor<2x3xf32>
  %m = hip.matmul(%ctx) ins(%a, %dw : tensor<2x6xf32>, tensor<6x3xf32>) outs(%e : tensor<2x3xf32>) : tensor<2x3xf32>
  return %m : tensor<2x3xf32>
}

// -----

// A per-axis scale whose length is not the axis size is malformed: not folded.
// CHECK-LABEL: func.func @per_axis_wrong_length
// CHECK:         hip.dequantize_linear
// CHECK-NOT:     hip.storage_cast
func.func @per_axis_wrong_length(%ctx: !hip.context, %x: tensor<2x3xui8>) -> tensor<2x3xf32> {
  %s = hip.constant {value = dense<[0.5, 1.0]> : tensor<2xf32>} : tensor<2xf32>
  %d_e = tensor.empty() : tensor<2x3xf32>
  %d = hip.dequantize_linear(%ctx)
      ins(%x, %s : tensor<2x3xui8>, tensor<2xf32>)
      outs(%d_e : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e = tensor.empty() : tensor<2x3xf32>
  %g = hip.gelu(%ctx) ins(%d : tensor<2x3xf32>) outs(%e : tensor<2x3xf32>) : tensor<2x3xf32>
  return %g : tensor<2x3xf32>
}

// -----

// Packed 4-bit storage: the quant type stores i4, the tensor stays i8 at the
// logical element count (the packed_int4 layout). A scalar zero point is read
// from its low nibble (0xF -> -1).
// CHECK-LABEL: func.func @packed_int4_per_tensor
// CHECK:         %[[QW:.*]] = hip.storage_cast %{{.*}} : tensor<8x6xi8> to tensor<8x6x!quant.uniform<i4:f32, 1.250000e-01:-1>>
// CHECK:         hip.matmul(%{{.*}}) ins(%{{.*}}, %[[QW]] : tensor<4x8x!quant.uniform<i8:f32, 2.500000e-01>>, tensor<8x6x!quant.uniform<i4:f32, 1.250000e-01:-1>>)
// OFF-LABEL:   func.func @packed_int4_per_tensor
// OFF:           hip.matmul(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<4x8xf32>, tensor<8x6xf32>)
// OFF-NOT:       hip.storage_cast
func.func @packed_int4_per_tensor(%ctx: !hip.context, %a: tensor<4x8xi8>, %w: tensor<8x6xi8>) -> tensor<4x6xi8> {
  %sa = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %sb = hip.constant {value = dense<0.125> : tensor<f32>} : tensor<f32>
  %sy = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %z = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %zw = hip.constant {value = dense<15> : tensor<i8>} : tensor<i8>
  %da_e = tensor.empty() : tensor<4x8xf32>
  %da = hip.dequantize_linear(%ctx)
      ins(%a, %sa : tensor<4x8xi8>, tensor<f32>)
      zero_point(%z : tensor<i8>)
      outs(%da_e : tensor<4x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<4x8xf32>
  %dw_e = tensor.empty() : tensor<8x6xf32>
  %dw = hip.dequantize_linear(%ctx)
      ins(%w, %sb : tensor<8x6xi8>, tensor<f32>)
      zero_point(%zw : tensor<i8>)
      outs(%dw_e : tensor<8x6xf32>)
      {axis = 1 : i64, block_size = 0 : i64, packed_int4} : tensor<8x6xf32>
  %e = tensor.empty() : tensor<4x6xf32>
  %m = hip.matmul(%ctx) ins(%da, %dw : tensor<4x8xf32>, tensor<8x6xf32>) outs(%e : tensor<4x6xf32>) : tensor<4x6xf32>
  %y_e = tensor.empty() : tensor<4x6xi8>
  %y = hip.quantize_linear(%ctx) ins(%m, %sy : tensor<4x6xf32>, tensor<f32>)
      zero_point(%z : tensor<i8>) outs(%y_e : tensor<4x6xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<4x6xi8>
  return %y : tensor<4x6xi8>
}

// -----

// Packed 4-bit, blocked, without a zero point: the usual int4 weight-only
// layout.
// CHECK-LABEL: func.func @packed_uint4_blocked
// CHECK:         hip.storage_cast %{{.*}} : tensor<8x2xui8> to tensor<8x2x!quant.uniform<u4:f32:{0:4, 1:1}, {{\{}}{5.000000e-01, 2.500000e-01}, {1.250000e-01, 6.250000e-02}}>>
// CHECK:         hip.matmul
// CHECK-NOT:     hip.dequantize_linear
func.func @packed_uint4_blocked(%ctx: !hip.context, %a: tensor<1x8xf32>, %w: tensor<8x2xui8>) -> tensor<1x2xf32> {
  %sw = hip.constant {value = dense<[[0.5, 0.25], [0.125, 0.0625]]> : tensor<2x2xf32>} : tensor<2x2xf32>
  %dw_e = tensor.empty() : tensor<8x2xf32>
  %dw = hip.dequantize_linear(%ctx)
      ins(%w, %sw : tensor<8x2xui8>, tensor<2x2xf32>)
      outs(%dw_e : tensor<8x2xf32>)
      {axis = 0 : i64, block_size = 4 : i64, packed_int4} : tensor<8x2xf32>
  %e = tensor.empty() : tensor<1x2xf32>
  %m = hip.matmul(%ctx) ins(%a, %dw : tensor<1x8xf32>, tensor<8x2xf32>) outs(%e : tensor<1x2xf32>) : tensor<1x2xf32>
  return %m : tensor<1x2xf32>
}

// -----

// An inline zero point holds one byte per element, so it cannot be packed
// data for a packed DQ (the importer passes packed constants by file or
// memory address): not folded. See test_fold_qdq_granularity_external.mlir
// for decoded packed zero points.
// CHECK-LABEL: func.func @packed_int4_zero_point_array
// CHECK:         hip.dequantize_linear
// CHECK-NOT:     hip.storage_cast
func.func @packed_int4_zero_point_array(%ctx: !hip.context, %a: tensor<1x8xf32>, %w: tensor<8x2xi8>) -> tensor<1x2xf32> {
  %sw = hip.constant {value = dense<[0.5, 0.25]> : tensor<2xf32>} : tensor<2xf32>
  %zw = hip.constant {value = dense<[1, 2]> : tensor<2xi8>} : tensor<2xi8>
  %dw_e = tensor.empty() : tensor<8x2xf32>
  %dw = hip.dequantize_linear(%ctx)
      ins(%w, %sw : tensor<8x2xi8>, tensor<2xf32>)
      zero_point(%zw : tensor<2xi8>)
      outs(%dw_e : tensor<8x2xf32>)
      {axis = 1 : i64, block_size = 0 : i64, packed_int4} : tensor<8x2xf32>
  %e = tensor.empty() : tensor<1x2xf32>
  %m = hip.matmul(%ctx) ins(%a, %dw : tensor<1x8xf32>, tensor<8x2xf32>) outs(%e : tensor<1x2xf32>) : tensor<1x2xf32>
  return %m : tensor<1x2xf32>
}

// -----

// The quant types need each scale within the expressed type's range: an f32
// scale below f16's smallest value cannot describe an f16 tensor, at any
// granularity.
// CHECK-LABEL: func.func @scale_outside_expressed_range
// CHECK:         hip.dequantize_linear
// CHECK-NOT:     hip.storage_cast
// OFF-LABEL:   func.func @scale_outside_expressed_range
// OFF-NOT:       hip.storage_cast
func.func @scale_outside_expressed_range(%ctx: !hip.context, %a: tensor<2x8xf16>, %w: tensor<8x3xi8>) -> tensor<2x3xf16> {
  %sw = hip.constant {value = dense<1.0e-09> : tensor<f32>} : tensor<f32>
  %dw_e = tensor.empty() : tensor<8x3xf16>
  %dw = hip.dequantize_linear(%ctx)
      ins(%w, %sw : tensor<8x3xi8>, tensor<f32>)
      outs(%dw_e : tensor<8x3xf16>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<8x3xf16>
  %e = tensor.empty() : tensor<2x3xf16>
  %m = hip.matmul(%ctx) ins(%a, %dw : tensor<2x8xf16>, tensor<8x3xf16>) outs(%e : tensor<2x3xf16>) : tensor<2x3xf16>
  return %m : tensor<2x3xf16>
}

// -----

// A packed Q result would be a packed runtime tensor: the inputs fold, the
// result stays float and the Q stays.
// CHECK-LABEL: func.func @packed_int4_q_not_folded
// CHECK:         hip.gelu(%{{.*}}) ins(%{{.*}} : tensor<8x!quant.uniform<u8:f32, 2.500000e-01>>) outs(%{{.*}} : tensor<8xf32>)
// CHECK:         hip.quantize_linear
// OFF-LABEL:   func.func @packed_int4_q_not_folded
// OFF:           hip.gelu(%{{.*}}) ins(%{{.*}} : tensor<8x!quant.uniform<u8:f32, 2.500000e-01>>) outs(%{{.*}} : tensor<8xf32>)
// OFF:           hip.quantize_linear
func.func @packed_int4_q_not_folded(%ctx: !hip.context, %x: tensor<8xui8>) -> tensor<8xi8> {
  %s = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %d_e = tensor.empty() : tensor<8xf32>
  %d = hip.dequantize_linear(%ctx)
      ins(%x, %s : tensor<8xui8>, tensor<f32>)
      outs(%d_e : tensor<8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<8xf32>
  %e = tensor.empty() : tensor<8xf32>
  %g = hip.gelu(%ctx) ins(%d : tensor<8xf32>) outs(%e : tensor<8xf32>) : tensor<8xf32>
  %y_e = tensor.empty() : tensor<8xi8>
  %y = hip.quantize_linear(%ctx) ins(%g, %s : tensor<8xf32>, tensor<f32>)
      outs(%y_e : tensor<8xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64, packed_int4} : tensor<8xi8>
  return %y : tensor<8xi8>
}

// -----

// ONNX gives the zero point the scale's shape: a scalar zero point against a
// per-axis scale is malformed and does not fold.
// CHECK-LABEL: func.func @per_axis_scalar_zero_point
// CHECK:         hip.dequantize_linear
// CHECK-NOT:     hip.storage_cast
func.func @per_axis_scalar_zero_point(%ctx: !hip.context, %x: tensor<2x3xui8>) -> tensor<2x3xf32> {
  %s = hip.constant {value = dense<[0.5, 1.0, 2.0]> : tensor<3xf32>} : tensor<3xf32>
  %z = hip.constant {value = dense<3> : tensor<ui8>} : tensor<ui8>
  %d_e = tensor.empty() : tensor<2x3xf32>
  %d = hip.dequantize_linear(%ctx)
      ins(%x, %s : tensor<2x3xui8>, tensor<3xf32>)
      zero_point(%z : tensor<ui8>)
      outs(%d_e : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e = tensor.empty() : tensor<2x3xf32>
  %g = hip.gelu(%ctx) ins(%d : tensor<2x3xf32>) outs(%e : tensor<2x3xf32>) : tensor<2x3xf32>
  return %g : tensor<2x3xf32>
}

// -----

// Dynamic shapes: the scale shape stands for a dynamic dim, blocked along a
// dynamic axis (ceil(dim / 4) = 2 blocks at run time) and per-axis along one.
// CHECK-LABEL: func.func @blocked_dynamic
// CHECK:         hip.storage_cast %{{.*}} : tensor<?x?xui8> to tensor<?x?x!quant.uniform<u8:f32:{0:1, 1:4}, {{\{}}{1.000000e+00, 2.000000e+00}, {3.000000e+00, 4.000000e+00}}>>
// CHECK:         hip.storage_cast %{{.*}} : tensor<?x3xui8> to tensor<?x3x!quant.uniform<u8:f32:0, {5.000000e-01,2.500000e-01}>>
// CHECK-NOT:     hip.dequantize_linear
func.func @blocked_dynamic(%ctx: !hip.context, %x: tensor<?x?xui8>, %y: tensor<?x3xui8>, %n: index, %m: index)
    -> (tensor<?x?xf32>, tensor<?x3xf32>) {
  %s = hip.constant {value = dense<[[1.0, 2.0], [3.0, 4.0]]> : tensor<2x2xf32>} : tensor<2x2xf32>
  %d_e = tensor.empty(%n, %m) : tensor<?x?xf32>
  %d = hip.dequantize_linear(%ctx)
      ins(%x, %s : tensor<?x?xui8>, tensor<2x2xf32>)
      outs(%d_e : tensor<?x?xf32>)
      {axis = 1 : i64, block_size = 4 : i64} : tensor<?x?xf32>
  %e = tensor.empty(%n, %m) : tensor<?x?xf32>
  %g = hip.gelu(%ctx) ins(%d : tensor<?x?xf32>) outs(%e : tensor<?x?xf32>) : tensor<?x?xf32>
  %sy = hip.constant {value = dense<[0.5, 0.25]> : tensor<2xf32>} : tensor<2xf32>
  %dy_e = tensor.empty(%n) : tensor<?x3xf32>
  %dy = hip.dequantize_linear(%ctx)
      ins(%y, %sy : tensor<?x3xui8>, tensor<2xf32>)
      outs(%dy_e : tensor<?x3xf32>)
      {axis = 0 : i64, block_size = 0 : i64} : tensor<?x3xf32>
  %ey = tensor.empty(%n) : tensor<?x3xf32>
  %gy = hip.gelu(%ctx) ins(%dy : tensor<?x3xf32>) outs(%ey : tensor<?x3xf32>) : tensor<?x3xf32>
  return %g, %gy : tensor<?x?xf32>, tensor<?x3xf32>
}

// -----

// A static dim that does not match the scale shape is still malformed.
// CHECK-LABEL: func.func @blocked_wrong_block_count
// CHECK:         hip.dequantize_linear
// CHECK-NOT:     hip.storage_cast
func.func @blocked_wrong_block_count(%ctx: !hip.context, %x: tensor<2x9xui8>) -> tensor<2x9xf32> {
  %s = hip.constant {value = dense<[[1.0, 2.0], [3.0, 4.0]]> : tensor<2x2xf32>} : tensor<2x2xf32>
  %d_e = tensor.empty() : tensor<2x9xf32>
  %d = hip.dequantize_linear(%ctx)
      ins(%x, %s : tensor<2x9xui8>, tensor<2x2xf32>)
      outs(%d_e : tensor<2x9xf32>)
      {axis = 1 : i64, block_size = 4 : i64} : tensor<2x9xf32>
  %e = tensor.empty() : tensor<2x9xf32>
  %g = hip.gelu(%ctx) ins(%d : tensor<2x9xf32>) outs(%e : tensor<2x9xf32>) : tensor<2x9xf32>
  return %g : tensor<2x9xf32>
}
