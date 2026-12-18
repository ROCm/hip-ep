// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A quantize whose zero point is the lowest code of its storage type clamps
// every input at or below zero to that code, the code of zero, so a Relu in
// front of it changes nothing and the quantize reads the Relu's input
// (QdqRoundTrip.pdll). Each KEEP case differs from a rewritten one in the
// single fact that makes the Relu matter, or that leaves the clamp unproven.
//
// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// DQ - Relu - Q with one set of parameters, unsigned storage and a zero point
// of 0: the Relu goes, and the pair that is left is a round trip.
// CHECK-LABEL: func.func @identity_ui8
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x3xui8>) -> tensor<2x3xui8> {
// CHECK-NEXT:    return %[[X]] : tensor<2x3xui8>
// CHECK-NEXT:  }
func.func @identity_ui8(%ctx: !hip.context,
                        %x: tensor<2x3xui8>) -> tensor<2x3xui8> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %scale : tensor<2x3xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.max(%ctx) ins(%dq, %zero : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) : tensor<2x3xf32>
  %e2 = tensor.empty() : tensor<2x3xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%r, %scale : tensor<2x3xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e2 : tensor<2x3xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64,
       saturate = 1 : i64} : tensor<2x3xui8>
  return %q : tensor<2x3xui8>
}

// -----

// A float input, signed storage with the zero point at -128, zero as the
// first operand of the max: the quantize reads the input.
// CHECK-LABEL: func.func @relu_of_float_i8
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x3xf32>) -> tensor<2x3xi8> {
// CHECK-NOT:     hip.max
// CHECK:         %[[Q:.*]] = hip.quantize_linear(%[[CTX]]) ins(%[[X]], %{{.*}} : tensor<2x3xf32>, tensor<f32>)
// CHECK-NOT:     hip.max
// CHECK:         return %[[Q]] : tensor<2x3xi8>
func.func @relu_of_float_i8(%ctx: !hip.context,
                            %x: tensor<2x3xf32>) -> tensor<2x3xi8> {
  %scale = hip.constant {value = dense<5.000000e-02> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<-128> : tensor<i8>} : tensor<i8>
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.max(%ctx) ins(%zero, %x : tensor<f32>, tensor<2x3xf32>)
      outs(%e1 : tensor<2x3xf32>) : tensor<2x3xf32>
  %e2 = tensor.empty() : tensor<2x3xi8>
  %q = hip.quantize_linear(%ctx)
      ins(%r, %scale : tensor<2x3xf32>, tensor<f32>)
      zero_point(%zp : tensor<i8>) outs(%e2 : tensor<2x3xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64,
       saturate = 1 : i64} : tensor<2x3xi8>
  return %q : tensor<2x3xi8>
}

// -----

// A requantize through a Relu: the dequantize has other parameters, so it and
// the quantize stay, without the Relu between them. No zero point operand on
// the quantize: zero, the lowest ui16 code.
// CHECK-LABEL: func.func @requantize_ui16
// CHECK:         %[[DQ:.*]] = hip.dequantize_linear
// CHECK-NOT:     hip.max
// CHECK:         hip.quantize_linear(%{{.*}}) ins(%[[DQ]],
func.func @requantize_ui16(%ctx: !hip.context,
                           %x: tensor<2x3xui16>) -> tensor<2x3xui16> {
  %s0 = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zp0 = hip.constant {value = dense<32768> : tensor<ui16>} : tensor<ui16>
  %s1 = hip.constant {value = dense<6.250000e-02> : tensor<f32>} : tensor<f32>
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x3xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %s0 : tensor<2x3xui16>, tensor<f32>)
      zero_point(%zp0 : tensor<ui16>) outs(%e0 : tensor<2x3xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.max(%ctx) ins(%dq, %zero : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) : tensor<2x3xf32>
  %e2 = tensor.empty() : tensor<2x3xui16>
  %q = hip.quantize_linear(%ctx)
      ins(%r, %s1 : tensor<2x3xf32>, tensor<f32>)
      outs(%e2 : tensor<2x3xui16>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 16 : i64,
       saturate = 1 : i64} : tensor<2x3xui16>
  return %q : tensor<2x3xui16>
}

// -----

// The Relu has a second reader: it stays for that reader, and the quantize
// reads the input.
// CHECK-LABEL: func.func @relu_read_twice
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x3xf32>)
// CHECK-DAG:     %[[R:.*]] = hip.max(%[[CTX]]) ins(%[[X]],
// CHECK-DAG:     %[[Q:.*]] = hip.quantize_linear(%[[CTX]]) ins(%[[X]],
// CHECK:         return %[[Q]], %[[R]]
func.func @relu_read_twice(%ctx: !hip.context, %x: tensor<2x3xf32>)
    -> (tensor<2x3xui8>, tensor<2x3xf32>) {
  %scale = hip.constant {value = dense<5.000000e-02> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.max(%ctx) ins(%x, %zero : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) : tensor<2x3xf32>
  %e2 = tensor.empty() : tensor<2x3xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%r, %scale : tensor<2x3xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e2 : tensor<2x3xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64,
       saturate = 1 : i64} : tensor<2x3xui8>
  return %q, %r : tensor<2x3xui8>, tensor<2x3xf32>
}

// -----

// KEEP: a zero point of 128 leaves codes below it for negative inputs, which
// the Relu turns into 128.
// CHECK-LABEL: func.func @zero_point_mid_range_kept
// CHECK:         %[[R:.*]] = hip.max
// CHECK:         hip.quantize_linear(%{{.*}}) ins(%[[R]],
func.func @zero_point_mid_range_kept(%ctx: !hip.context,
                                     %x: tensor<2x3xf32>) -> tensor<2x3xui8> {
  %scale = hip.constant {value = dense<5.000000e-02> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.max(%ctx) ins(%x, %zero : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) : tensor<2x3xf32>
  %e2 = tensor.empty() : tensor<2x3xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%r, %scale : tensor<2x3xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e2 : tensor<2x3xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64,
       saturate = 1 : i64} : tensor<2x3xui8>
  return %q : tensor<2x3xui8>
}

// -----

// KEEP: signed storage with a zero point of 0, the middle of its range.
// CHECK-LABEL: func.func @signed_zero_point_zero_kept
// CHECK:         %[[R:.*]] = hip.max
// CHECK:         hip.quantize_linear(%{{.*}}) ins(%[[R]],
func.func @signed_zero_point_zero_kept(%ctx: !hip.context,
                                       %x: tensor<2x3xf32>) -> tensor<2x3xi8> {
  %scale = hip.constant {value = dense<5.000000e-02> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.max(%ctx) ins(%x, %zero : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) : tensor<2x3xf32>
  %e2 = tensor.empty() : tensor<2x3xi8>
  %q = hip.quantize_linear(%ctx)
      ins(%r, %scale : tensor<2x3xf32>, tensor<f32>)
      zero_point(%zp : tensor<i8>) outs(%e2 : tensor<2x3xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64,
       saturate = 1 : i64} : tensor<2x3xi8>
  return %q : tensor<2x3xi8>
}

// -----

// KEEP: a max against 1, not a Relu.
// CHECK-LABEL: func.func @max_with_one_kept
// CHECK:         %[[R:.*]] = hip.max
// CHECK:         hip.quantize_linear(%{{.*}}) ins(%[[R]],
func.func @max_with_one_kept(%ctx: !hip.context,
                             %x: tensor<2x3xf32>) -> tensor<2x3xui8> {
  %scale = hip.constant {value = dense<5.000000e-02> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>
  %one = hip.constant {value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.max(%ctx) ins(%x, %one : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) : tensor<2x3xf32>
  %e2 = tensor.empty() : tensor<2x3xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%r, %scale : tensor<2x3xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e2 : tensor<2x3xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64,
       saturate = 1 : i64} : tensor<2x3xui8>
  return %q : tensor<2x3xui8>
}

// -----

// KEEP: the scale is computed at run time, so its sign is not known.
// CHECK-LABEL: func.func @runtime_scale_kept
// CHECK:         %[[R:.*]] = hip.max
// CHECK:         hip.quantize_linear(%{{.*}}) ins(%[[R]],
func.func @runtime_scale_kept(%ctx: !hip.context, %x: tensor<2x3xf32>,
                              %scale: tensor<f32>) -> tensor<2x3xui8> {
  %zp = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.max(%ctx) ins(%x, %zero : tensor<2x3xf32>, tensor<f32>)
      outs(%e1 : tensor<2x3xf32>) : tensor<2x3xf32>
  %e2 = tensor.empty() : tensor<2x3xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%r, %scale : tensor<2x3xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e2 : tensor<2x3xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64,
       saturate = 1 : i64} : tensor<2x3xui8>
  return %q : tensor<2x3xui8>
}

// -----

// KEEP: a scalar x against a tensor of zeros is a broadcast, and its result is
// not x.
// CHECK-LABEL: func.func @broadcast_zero_kept
// CHECK:         %[[R:.*]] = hip.max
// CHECK:         hip.quantize_linear(%{{.*}}) ins(%[[R]],
func.func @broadcast_zero_kept(%ctx: !hip.context,
                               %x: tensor<f32>) -> tensor<2x3xui8> {
  %scale = hip.constant {value = dense<5.000000e-02> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<2x3xf32>} : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %r = hip.max(%ctx) ins(%x, %zero : tensor<f32>, tensor<2x3xf32>)
      outs(%e1 : tensor<2x3xf32>) : tensor<2x3xf32>
  %e2 = tensor.empty() : tensor<2x3xui8>
  %q = hip.quantize_linear(%ctx)
      ins(%r, %scale : tensor<2x3xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%e2 : tensor<2x3xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64,
       saturate = 1 : i64} : tensor<2x3xui8>
  return %q : tensor<2x3xui8>
}
