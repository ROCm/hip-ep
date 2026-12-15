// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The rules of the quantized I/O attributes (qdq_*) on an op that takes them.

// RUN: hip-mlir-opt --verify-diagnostics --split-input-file %s

func.func @some_of_the_four(%ctx: !hip.context, %x: memref<2x64xui8, 1>,
    %out: memref<2x64xui8, 1>) {
  // expected-error @+1 {{takes the four qdq_* attributes together or none of them}}
  hip.miopen.softmax(%ctx) ins(%x : memref<2x64xui8, 1>)
      outs(%out : memref<2x64xui8, 1>)
      {qdq_input_scale = 5.000000e-02 : f32, qdq_input_zp = 128 : i64}
  return
}

// -----

func.func @float_tensors(%ctx: !hip.context, %x: memref<2x64xf32, 1>,
    %out: memref<2x64xf32, 1>) {
  // expected-error @+1 {{with qdq_* attributes reads and writes one 8- or 16-bit integer type}}
  hip.miopen.softmax(%ctx) ins(%x : memref<2x64xf32, 1>)
      outs(%out : memref<2x64xf32, 1>)
      {qdq_input_scale = 5.000000e-02 : f32, qdq_input_zp = 128 : i64,
       qdq_output_scale = 3.906250e-03 : f32, qdq_output_zp = 0 : i64}
  return
}

// -----

func.func @two_storage_types(%ctx: !hip.context, %x: memref<2x64xui16, 1>,
    %out: memref<2x64xui8, 1>) {
  // expected-error @+1 {{with qdq_* attributes reads and writes one 8- or 16-bit integer type}}
  hip.miopen.softmax(%ctx) ins(%x : memref<2x64xui16, 1>)
      outs(%out : memref<2x64xui8, 1>)
      {qdq_input_scale = 5.000000e-02 : f32, qdq_input_zp = 128 : i64,
       qdq_output_scale = 3.906250e-03 : f32, qdq_output_zp = 0 : i64}
  return
}

// -----

func.func @scale_not_positive(%ctx: !hip.context, %x: memref<2x64xui8, 1>,
    %out: memref<2x64xui8, 1>) {
  // expected-error @+1 {{qdq scales must be finite and positive}}
  hip.miopen.softmax(%ctx) ins(%x : memref<2x64xui8, 1>)
      outs(%out : memref<2x64xui8, 1>)
      {qdq_input_scale = 0.000000e+00 : f32, qdq_input_zp = 128 : i64,
       qdq_output_scale = 3.906250e-03 : f32, qdq_output_zp = 0 : i64}
  return
}

// -----

func.func @zero_point_out_of_range(%ctx: !hip.context, %x: memref<2x64xi8, 1>,
    %out: memref<2x64xi8, 1>) {
  // expected-error @+1 {{qdq zero point 128 is outside the range of 'i8'}}
  hip.miopen.softmax(%ctx) ins(%x : memref<2x64xi8, 1>)
      outs(%out : memref<2x64xi8, 1>)
      {qdq_input_scale = 5.000000e-02 : f32, qdq_input_zp = 128 : i64,
       qdq_output_scale = 3.906250e-03 : f32, qdq_output_zp = 0 : i64}
  return
}

// -----

func.func @pool_with_indices(%ctx: !hip.context, %x: memref<1x4x8x8xui8, 1>,
    %out: memref<1x4x4x4xui8, 1>, %idx: memref<1x4x4x4xi64, 1>) {
  // expected-error @+1 {{with qdq_* attributes has one output}}
  hip.pool(%ctx) ins(%x : memref<1x4x8x8xui8, 1>)
      outs(%out, %idx : memref<1x4x4x4xui8, 1>, memref<1x4x4x4xi64, 1>)
      {ceil_mode = 0 : i64, count_include_pad = 0 : i64, dilations = [1, 1],
       kernel_shape = [2, 2], p = 2 : i64, pads = [0, 0, 0, 0],
       pool_mode = 1 : i64, storage_order = 0 : i64, strides = [2, 2],
       qdq_input_scale = 5.000000e-02 : f32, qdq_input_zp = 128 : i64,
       qdq_output_scale = 3.906250e-03 : f32, qdq_output_zp = 0 : i64}
  return
}

// -----

// The reductions take the same four attributes.
func.func @reduce_mean_float_tensors(%ctx: !hip.context,
    %x: memref<1x4x8x8xf32, 1>, %axes: memref<2xi64, 1>,
    %out: memref<1x4x1x1xf32, 1>) {
  // expected-error @+1 {{with qdq_* attributes reads and writes one 8- or 16-bit integer type}}
  hip.reduce_mean(%ctx) ins(%x, %axes : memref<1x4x8x8xf32, 1>, memref<2xi64, 1>)
      outs(%out : memref<1x4x1x1xf32, 1>)
      {qdq_input_scale = 5.000000e-02 : f32, qdq_input_zp = 128 : i64,
       qdq_output_scale = 3.906250e-03 : f32, qdq_output_zp = 0 : i64}
  return
}

// -----

func.func @reduce_sum_some_of_the_four(%ctx: !hip.context,
    %x: memref<1x4x8x8xui8, 1>, %axes: memref<2xi64, 1>,
    %out: memref<1x4x1x1xui8, 1>) {
  // expected-error @+1 {{takes the four qdq_* attributes together or none of them}}
  hip.reduce_sum(%ctx) ins(%x, %axes : memref<1x4x8x8xui8, 1>, memref<2xi64, 1>)
      outs(%out : memref<1x4x1x1xui8, 1>)
      {qdq_input_scale = 5.000000e-02 : f32, qdq_input_zp = 128 : i64}
  return
}
