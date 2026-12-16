// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A per-tensor dequantize, a hip.reduce_sum or hip.reduce_mean and a
// per-tensor quantize become the reduction with quantized I/O
// (QdqKernelIo.pdll): it keeps its name and takes the parameters of the two
// as its qdq_* attributes, and its kernel adds the codes as integers and
// converts once. The two ends may carry different parameters; they need one
// 8- or 16-bit storage type.
//
// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// CHECK-LABEL: func.func @qdq_reduce_mean
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x4x8x8xui8>) -> tensor<2x4x1x1xui8> {
// CHECK-NEXT:    %[[AXES:.*]] = hip.constant {value = dense<[2, 3]> : tensor<2xi64>} : tensor<2xi64>
// CHECK-NEXT:    %[[INIT:.*]] = tensor.empty() : tensor<2x4x1x1xui8>
// CHECK-NEXT:    %[[R:.*]] = hip.reduce_mean(%[[CTX]]) ins(%[[X]], %[[AXES]] : tensor<2x4x8x8xui8>, tensor<2xi64>) outs(%[[INIT]] : tensor<2x4x1x1xui8>) {qdq_input_scale = 1.250000e-01 : f32, qdq_input_zp = 128 : i64, qdq_output_scale = 2.500000e-01 : f32, qdq_output_zp = 100 : i64, reduced_axes = array<i64: 2, 3>} : tensor<2x4x1x1xui8>
// CHECK-NEXT:    return %[[R]] : tensor<2x4x1x1xui8>
// CHECK-NEXT:  }
func.func @qdq_reduce_mean(%ctx: !hip.context,
    %x: tensor<2x4x8x8xui8>) -> tensor<2x4x1x1xui8> {
  %s0 = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %z0 = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %s1 = hip.constant {value = dense<2.500000e-01> : tensor<f32>} : tensor<f32>
  %z1 = hip.constant {value = dense<100> : tensor<ui8>} : tensor<ui8>
  %axes = hip.constant {value = dense<[2, 3]> : tensor<2xi64>} : tensor<2xi64>

  %e0 = tensor.empty() : tensor<2x4x8x8xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %s0 : tensor<2x4x8x8xui8>, tensor<f32>)
      zero_point(%z0 : tensor<ui8>)
      outs(%e0 : tensor<2x4x8x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x4x8x8xf32>

  %e1 = tensor.empty() : tensor<2x4x1x1xf32>
  %r = hip.reduce_mean(%ctx) ins(%dq, %axes : tensor<2x4x8x8xf32>, tensor<2xi64>)
      outs(%e1 : tensor<2x4x1x1xf32>) {reduced_axes = array<i64: 2, 3>} : tensor<2x4x1x1xf32>

  %e2 = tensor.empty() : tensor<2x4x1x1xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%r, %s1 : tensor<2x4x1x1xf32>, tensor<f32>)
      zero_point(%z1 : tensor<ui8>)
      outs(%e2 : tensor<2x4x1x1xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<2x4x1x1xui8>

  return %q : tensor<2x4x1x1xui8>
}

// -----

// A sum over the last axis without keepdims, 16-bit storage, no zero point on
// the dequantize (0).
// CHECK-LABEL: func.func @qdq_reduce_sum_i16
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x8x16xi16>) -> tensor<2x8xi16> {
// CHECK-NEXT:    %[[AXES:.*]] = hip.constant {value = dense<-1> : tensor<1xi64>} : tensor<1xi64>
// CHECK-NEXT:    %[[INIT:.*]] = tensor.empty() : tensor<2x8xi16>
// CHECK-NEXT:    %[[R:.*]] = hip.reduce_sum(%[[CTX]]) ins(%[[X]], %[[AXES]] : tensor<2x8x16xi16>, tensor<1xi64>) outs(%[[INIT]] : tensor<2x8xi16>) {keepdims = 0 : i64, qdq_input_scale = 1.250000e-01 : f32, qdq_input_zp = 0 : i64, qdq_output_scale = 2.000000e+00 : f32, qdq_output_zp = -7 : i64} : tensor<2x8xi16>
// CHECK-NEXT:    return %[[R]] : tensor<2x8xi16>
// CHECK-NEXT:  }
func.func @qdq_reduce_sum_i16(%ctx: !hip.context,
    %x: tensor<2x8x16xi16>) -> tensor<2x8xi16> {
  %s0 = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %s1 = hip.constant {value = dense<2.000000e+00> : tensor<f32>} : tensor<f32>
  %z1 = hip.constant {value = dense<-7> : tensor<i16>} : tensor<i16>
  %axes = hip.constant {value = dense<-1> : tensor<1xi64>} : tensor<1xi64>

  %e0 = tensor.empty() : tensor<2x8x16xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %s0 : tensor<2x8x16xi16>, tensor<f32>)
      outs(%e0 : tensor<2x8x16xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x8x16xf32>

  %e1 = tensor.empty() : tensor<2x8xf32>
  %r = hip.reduce_sum(%ctx) ins(%dq, %axes : tensor<2x8x16xf32>, tensor<1xi64>)
      outs(%e1 : tensor<2x8xf32>) {keepdims = 0 : i64} : tensor<2x8xf32>

  %e2 = tensor.empty() : tensor<2x8xi16>
  %q = hip.quantize_linear(%ctx)
      ins(%r, %s1 : tensor<2x8xf32>, tensor<f32>)
      zero_point(%z1 : tensor<i16>)
      outs(%e2 : tensor<2x8xi16>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<2x8xi16>

  return %q : tensor<2x8xi16>
}

// -----

// The float mean has a second reader, which keeps the dequantize and the
// reduction alive, so nothing is fused.
// CHECK-LABEL: func.func @mean_with_second_reader_stays
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear
// CHECK:         %[[R:.*]] = hip.reduce_mean(%{{.*}}) ins(%[[DQ]],
// CHECK:         %[[Q:.*]] = hip.quantize_linear(%{{.*}}) ins(%[[R]],
// CHECK:         return %[[Q]], %[[R]]
func.func @mean_with_second_reader_stays(%ctx: !hip.context,
    %x: tensor<2x4x8x8xui8>) -> (tensor<2x4x1x1xui8>, tensor<2x4x1x1xf32>) {
  %s0 = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %z0 = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %axes = hip.constant {value = dense<[2, 3]> : tensor<2xi64>} : tensor<2xi64>

  %e0 = tensor.empty() : tensor<2x4x8x8xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %s0 : tensor<2x4x8x8xui8>, tensor<f32>)
      zero_point(%z0 : tensor<ui8>)
      outs(%e0 : tensor<2x4x8x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x4x8x8xf32>

  %e1 = tensor.empty() : tensor<2x4x1x1xf32>
  %r = hip.reduce_mean(%ctx) ins(%dq, %axes : tensor<2x4x8x8xf32>, tensor<2xi64>)
      outs(%e1 : tensor<2x4x1x1xf32>) : tensor<2x4x1x1xf32>

  %e2 = tensor.empty() : tensor<2x4x1x1xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%r, %s0 : tensor<2x4x1x1xf32>, tensor<f32>)
      zero_point(%z0 : tensor<ui8>)
      outs(%e2 : tensor<2x4x1x1xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<2x4x1x1xui8>

  return %q, %r : tensor<2x4x1x1xui8>, tensor<2x4x1x1xf32>
}

// -----

// The two ends have different storage types; the kernel reads and writes one.
// CHECK-LABEL: func.func @mean_two_storage_types_stays
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear
// CHECK:         %[[R:.*]] = hip.reduce_mean(%{{.*}}) ins(%[[DQ]],
// CHECK:         %[[Q:.*]] = hip.quantize_linear(%{{.*}}) ins(%[[R]],
// CHECK:         return %[[Q]]
func.func @mean_two_storage_types_stays(%ctx: !hip.context,
    %x: tensor<2x4x8x8xui8>) -> tensor<2x4x1x1xi8> {
  %s0 = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %z0 = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %z1 = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %axes = hip.constant {value = dense<[2, 3]> : tensor<2xi64>} : tensor<2xi64>

  %e0 = tensor.empty() : tensor<2x4x8x8xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %s0 : tensor<2x4x8x8xui8>, tensor<f32>)
      zero_point(%z0 : tensor<ui8>)
      outs(%e0 : tensor<2x4x8x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x4x8x8xf32>

  %e1 = tensor.empty() : tensor<2x4x1x1xf32>
  %r = hip.reduce_mean(%ctx) ins(%dq, %axes : tensor<2x4x8x8xf32>, tensor<2xi64>)
      outs(%e1 : tensor<2x4x1x1xf32>) : tensor<2x4x1x1xf32>

  %e2 = tensor.empty() : tensor<2x4x1x1xi8>
  %q = hip.quantize_linear(%ctx)
      ins(%r, %s0 : tensor<2x4x1x1xf32>, tensor<f32>)
      zero_point(%z1 : tensor<i8>)
      outs(%e2 : tensor<2x4x1x1xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<2x4x1x1xi8>

  return %q : tensor<2x4x1x1xi8>
}

// -----

// An average hip.global_pool is the mean over the spatial dims, here 2 and 3.
// CHECK-LABEL: func.func @qdq_global_average_pool
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x4x8x8xi8>) -> tensor<2x4x1x1xi8> {
// CHECK-DAG:     %[[AXES:.*]] = hip.constant {value = dense<[2, 3]> : tensor<2xi64>} : tensor<2xi64>
// CHECK-DAG:     %[[INIT:.*]] = tensor.empty() : tensor<2x4x1x1xi8>
// CHECK:         %[[R:.*]] = hip.reduce_mean(%[[CTX]]) ins(%[[X]], %[[AXES]] : tensor<2x4x8x8xi8>, tensor<2xi64>) outs(%[[INIT]] : tensor<2x4x1x1xi8>) {qdq_input_scale = 1.250000e-01 : f32, qdq_input_zp = -3 : i64, qdq_output_scale = 2.500000e-01 : f32, qdq_output_zp = 5 : i64, reduced_axes = array<i64: 2, 3>} : tensor<2x4x1x1xi8>
// CHECK-NEXT:    return %[[R]] : tensor<2x4x1x1xi8>
// CHECK-NEXT:  }
func.func @qdq_global_average_pool(%ctx: !hip.context,
    %x: tensor<2x4x8x8xi8>) -> tensor<2x4x1x1xi8> {
  %s0 = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %z0 = hip.constant {value = dense<-3> : tensor<i8>} : tensor<i8>
  %s1 = hip.constant {value = dense<2.500000e-01> : tensor<f32>} : tensor<f32>
  %z1 = hip.constant {value = dense<5> : tensor<i8>} : tensor<i8>

  %e0 = tensor.empty() : tensor<2x4x8x8xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %s0 : tensor<2x4x8x8xi8>, tensor<f32>)
      zero_point(%z0 : tensor<i8>)
      outs(%e0 : tensor<2x4x8x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x4x8x8xf32>

  %e1 = tensor.empty() : tensor<2x4x1x1xf32>
  %p = hip.global_pool(%ctx) ins(%dq : tensor<2x4x8x8xf32>)
      outs(%e1 : tensor<2x4x1x1xf32>) {mode = 0 : i64} : tensor<2x4x1x1xf32>

  %e2 = tensor.empty() : tensor<2x4x1x1xi8>
  %q = hip.quantize_linear(%ctx)
      ins(%p, %s1 : tensor<2x4x1x1xf32>, tensor<f32>)
      zero_point(%z1 : tensor<i8>)
      outs(%e2 : tensor<2x4x1x1xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<2x4x1x1xi8>

  return %q : tensor<2x4x1x1xi8>
}

// -----

// A global max pool is not a sum or a mean.
// CHECK-LABEL: func.func @global_max_pool_stays
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear
// CHECK:         %[[P:.*]] = hip.global_pool(%{{.*}}) ins(%[[DQ]] :
// CHECK:         %[[Q:.*]] = hip.quantize_linear(%{{.*}}) ins(%[[P]],
// CHECK:         return %[[Q]]
func.func @global_max_pool_stays(%ctx: !hip.context,
    %x: tensor<2x4x8x8xi8>) -> tensor<2x4x1x1xi8> {
  %s0 = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %z0 = hip.constant {value = dense<-3> : tensor<i8>} : tensor<i8>
  %s1 = hip.constant {value = dense<2.500000e-01> : tensor<f32>} : tensor<f32>
  %z1 = hip.constant {value = dense<5> : tensor<i8>} : tensor<i8>

  %e0 = tensor.empty() : tensor<2x4x8x8xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %s0 : tensor<2x4x8x8xi8>, tensor<f32>)
      zero_point(%z0 : tensor<i8>)
      outs(%e0 : tensor<2x4x8x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x4x8x8xf32>

  %e1 = tensor.empty() : tensor<2x4x1x1xf32>
  %p = hip.global_pool(%ctx) ins(%dq : tensor<2x4x8x8xf32>)
      outs(%e1 : tensor<2x4x1x1xf32>) {mode = 1 : i64} : tensor<2x4x1x1xf32>

  %e2 = tensor.empty() : tensor<2x4x1x1xi8>
  %q = hip.quantize_linear(%ctx)
      ins(%p, %s1 : tensor<2x4x1x1xf32>, tensor<f32>)
      zero_point(%z1 : tensor<i8>)
      outs(%e2 : tensor<2x4x1x1xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<2x4x1x1xi8>

  return %q : tensor<2x4x1x1xi8>
}

// -----

// KEEP: with this scale a dequantized value can leave the fp32 range, which
// the float chain turns into an infinity and the integer sum would not.
// CHECK-LABEL: func.func @mean_out_of_float_range_stays
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear
// CHECK:         %[[R:.*]] = hip.reduce_mean(%{{.*}}) ins(%[[DQ]],
// CHECK:         %[[Q:.*]] = hip.quantize_linear(%{{.*}}) ins(%[[R]],
// CHECK:         return %[[Q]]
func.func @mean_out_of_float_range_stays(%ctx: !hip.context,
    %x: tensor<2x4x8x8xui8>) -> tensor<2x4x1x1xui8> {
  %s0 = hip.constant {value = dense<1.000000e+38> : tensor<f32>} : tensor<f32>
  %z0 = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>
  %axes = hip.constant {value = dense<[2, 3]> : tensor<2xi64>} : tensor<2xi64>

  %e0 = tensor.empty() : tensor<2x4x8x8xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %s0 : tensor<2x4x8x8xui8>, tensor<f32>)
      zero_point(%z0 : tensor<ui8>)
      outs(%e0 : tensor<2x4x8x8xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x4x8x8xf32>

  %e1 = tensor.empty() : tensor<2x4x1x1xf32>
  %r = hip.reduce_mean(%ctx) ins(%dq, %axes : tensor<2x4x8x8xf32>, tensor<2xi64>)
      outs(%e1 : tensor<2x4x1x1xf32>) {reduced_axes = array<i64: 2, 3>} : tensor<2x4x1x1xf32>

  %e2 = tensor.empty() : tensor<2x4x1x1xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%r, %s0 : tensor<2x4x1x1xf32>, tensor<f32>)
      zero_point(%z0 : tensor<ui8>)
      outs(%e2 : tensor<2x4x1x1xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<2x4x1x1xui8>

  return %q : tensor<2x4x1x1xui8>
}

// -----

// KEEP: an output step far below the fp32 rounding of the dequantized sum.
// The float chain's rounding then decides the code, and the exact integer
// sum would give another one.
// CHECK-LABEL: func.func @sum_finer_than_float_rounding_stays
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear
// CHECK:         %[[R:.*]] = hip.reduce_sum(%{{.*}}) ins(%[[DQ]],
// CHECK:         %[[Q:.*]] = hip.quantize_linear(%{{.*}}) ins(%[[R]],
// CHECK:         return %[[Q]]
func.func @sum_finer_than_float_rounding_stays(%ctx: !hip.context,
    %x: tensor<4x2xi16>) -> tensor<4xi16> {
  %s0 = hip.constant {value = dense<1.000000e-01> : tensor<f32>} : tensor<f32>
  %s1 = hip.constant {value = dense<1.000000e-05> : tensor<f32>} : tensor<f32>
  %z = hip.constant {value = dense<0> : tensor<i16>} : tensor<i16>
  %axes = hip.constant {value = dense<[1]> : tensor<1xi64>} : tensor<1xi64>

  %e0 = tensor.empty() : tensor<4x2xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %s0 : tensor<4x2xi16>, tensor<f32>)
      zero_point(%z : tensor<i16>)
      outs(%e0 : tensor<4x2xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<4x2xf32>

  %e1 = tensor.empty() : tensor<4xf32>
  %r = hip.reduce_sum(%ctx) ins(%dq, %axes : tensor<4x2xf32>, tensor<1xi64>)
      outs(%e1 : tensor<4xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<4xf32>

  %e2 = tensor.empty() : tensor<4xi16>
  %q = hip.quantize_linear(%ctx)
      ins(%r, %s1 : tensor<4xf32>, tensor<f32>)
      zero_point(%z : tensor<i16>)
      outs(%e2 : tensor<4xi16>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<4xi16>

  return %q : tensor<4xi16>
}

// -----

// KEEP: a long mean of 16-bit codes. The float chain adds 65536 values of up
// to 2^16 input steps, hundreds of them one after the other in each thread,
// and the rounding of that sum is not far below the output step.
// CHECK-LABEL: func.func @long_mean_of_wide_codes_stays
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear
// CHECK:         %[[R:.*]] = hip.reduce_mean(%{{.*}}) ins(%[[DQ]],
// CHECK:         %[[Q:.*]] = hip.quantize_linear(%{{.*}}) ins(%[[R]],
// CHECK:         return %[[Q]]
func.func @long_mean_of_wide_codes_stays(%ctx: !hip.context,
    %x: tensor<4x65536xi16>) -> tensor<4xi16> {
  %s0 = hip.constant {value = dense<1.000000e-01> : tensor<f32>} : tensor<f32>
  %s1 = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %z = hip.constant {value = dense<0> : tensor<i16>} : tensor<i16>
  %axes = hip.constant {value = dense<[1]> : tensor<1xi64>} : tensor<1xi64>

  %e0 = tensor.empty() : tensor<4x65536xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %s0 : tensor<4x65536xi16>, tensor<f32>)
      zero_point(%z : tensor<i16>)
      outs(%e0 : tensor<4x65536xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<4x65536xf32>

  %e1 = tensor.empty() : tensor<4xf32>
  %r = hip.reduce_mean(%ctx) ins(%dq, %axes : tensor<4x65536xf32>, tensor<1xi64>)
      outs(%e1 : tensor<4xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<4xf32>

  %e2 = tensor.empty() : tensor<4xi16>
  %q = hip.quantize_linear(%ctx)
      ins(%r, %s1 : tensor<4xf32>, tensor<f32>)
      zero_point(%z : tensor<i16>)
      outs(%e2 : tensor<4xi16>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<4xi16>

  return %q : tensor<4xi16>
}

// -----

// KEEP: a mean over an empty axis. The float chain gives NaN and the
// quantize its lowest code; the three ops are left to do that.
// CHECK-LABEL: func.func @mean_of_empty_slice_stays
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear
// CHECK:         %[[R:.*]] = hip.reduce_mean(%{{.*}}) ins(%[[DQ]],
// CHECK:         %[[Q:.*]] = hip.quantize_linear(%{{.*}}) ins(%[[R]],
// CHECK:         return %[[Q]]
func.func @mean_of_empty_slice_stays(%ctx: !hip.context,
    %x: tensor<2x0xui8>) -> tensor<2xui8> {
  %s0 = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %z = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %axes = hip.constant {value = dense<[1]> : tensor<1xi64>} : tensor<1xi64>

  %e0 = tensor.empty() : tensor<2x0xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %s0 : tensor<2x0xui8>, tensor<f32>)
      zero_point(%z : tensor<ui8>)
      outs(%e0 : tensor<2x0xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x0xf32>

  %e1 = tensor.empty() : tensor<2xf32>
  %r = hip.reduce_mean(%ctx) ins(%dq, %axes : tensor<2x0xf32>, tensor<1xi64>)
      outs(%e1 : tensor<2xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<2xf32>

  %e2 = tensor.empty() : tensor<2xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%r, %s0 : tensor<2xf32>, tensor<f32>)
      zero_point(%z : tensor<ui8>)
      outs(%e2 : tensor<2xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<2xui8>

  return %q : tensor<2xui8>
}
