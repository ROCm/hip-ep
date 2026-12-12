// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The runtime indexes hip.hyper_connection_up_pre_mix's weight rows as
// c * hidden + h and its activation rows by K, so the verifier ties every
// operand shape to branches, hidden, K and block_size.
//
// RUN: hip-mlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s

// CHECK-LABEL: func.func @valid
// CHECK:         hip.hyper_connection_up_pre_mix
func.func @valid(%ctx: !hip.context, %s: memref<1x3x64xf16, 1>,
                 %x: memref<1x3x64xf16, 1>, %w: memref<64x2x16xui8, 1>,
                 %sc: memref<64x2xf16, 1>, %y: memref<1x3x32xf16, 1>) {
  hip.hyper_connection_up_pre_mix(%ctx)
      ins(%s, %x, %w, %sc : memref<1x3x64xf16, 1>, memref<1x3x64xf16, 1>,
          memref<64x2x16xui8, 1>, memref<64x2xf16, 1>)
      outs(%y : memref<1x3x32xf16, 1>)
      {K = 64 : i64, alpha = 1.0 : f64, block_size = 32 : i64,
       branches = 2 : i64, hidden = 32 : i64, input_scale = 2.5e-01 : f64,
       reduction_scale = 5.000000e-01 : f32}
  return
}

// -----

func.func @weight_rows(%ctx: !hip.context, %s: memref<1x1x64xf16, 1>,
                       %x: memref<1x1x64xf16, 1>, %w: memref<32x2x16xui8, 1>,
                       %sc: memref<64x2xf16, 1>, %y: memref<1x1x32xf16, 1>) {
  // expected-error @+1 {{weight must be ui8 [branches * hidden, K / block_size, block_size / 2]}}
  hip.hyper_connection_up_pre_mix(%ctx)
      ins(%s, %x, %w, %sc : memref<1x1x64xf16, 1>, memref<1x1x64xf16, 1>,
          memref<32x2x16xui8, 1>, memref<64x2xf16, 1>)
      outs(%y : memref<1x1x32xf16, 1>)
      {K = 64 : i64, alpha = 1.0 : f64, block_size = 32 : i64,
       branches = 2 : i64, hidden = 32 : i64, input_scale = 2.5e-01 : f64,
       reduction_scale = 5.000000e-01 : f32}
  return
}

// -----

func.func @x_width(%ctx: !hip.context, %s: memref<1x1x64xf16, 1>,
                   %x: memref<1x1x32xf16, 1>, %w: memref<64x2x16xui8, 1>,
                   %sc: memref<64x2xf16, 1>, %y: memref<1x1x32xf16, 1>) {
  // expected-error @+1 {{x must end in K}}
  hip.hyper_connection_up_pre_mix(%ctx)
      ins(%s, %x, %w, %sc : memref<1x1x64xf16, 1>, memref<1x1x32xf16, 1>,
          memref<64x2x16xui8, 1>, memref<64x2xf16, 1>)
      outs(%y : memref<1x1x32xf16, 1>)
      {K = 64 : i64, alpha = 1.0 : f64, block_size = 32 : i64,
       branches = 2 : i64, hidden = 32 : i64, input_scale = 2.5e-01 : f64,
       reduction_scale = 5.000000e-01 : f32}
  return
}

// -----

func.func @rows_differ(%ctx: !hip.context, %s: memref<1x2x64xf16, 1>,
                       %x: memref<1x1x64xf16, 1>, %w: memref<64x2x16xui8, 1>,
                       %sc: memref<64x2xf16, 1>, %y: memref<1x2x32xf16, 1>) {
  // expected-error @+1 {{leading dimensions must match streams}}
  hip.hyper_connection_up_pre_mix(%ctx)
      ins(%s, %x, %w, %sc : memref<1x2x64xf16, 1>, memref<1x1x64xf16, 1>,
          memref<64x2x16xui8, 1>, memref<64x2xf16, 1>)
      outs(%y : memref<1x2x32xf16, 1>)
      {K = 64 : i64, alpha = 1.0 : f64, block_size = 32 : i64,
       branches = 2 : i64, hidden = 32 : i64, input_scale = 2.5e-01 : f64,
       reduction_scale = 5.000000e-01 : f32}
  return
}

// -----

func.func @f32_streams(%ctx: !hip.context, %s: memref<1x1x64xf32, 1>,
                       %x: memref<1x1x64xf32, 1>, %w: memref<64x2x16xui8, 1>,
                       %sc: memref<64x2xf16, 1>, %y: memref<1x1x32xf32, 1>) {
  // expected-error @+1 {{streams, x and output must be f16}}
  hip.hyper_connection_up_pre_mix(%ctx)
      ins(%s, %x, %w, %sc : memref<1x1x64xf32, 1>, memref<1x1x64xf32, 1>,
          memref<64x2x16xui8, 1>, memref<64x2xf16, 1>)
      outs(%y : memref<1x1x32xf32, 1>)
      {K = 64 : i64, alpha = 1.0 : f64, block_size = 32 : i64,
       branches = 2 : i64, hidden = 32 : i64, input_scale = 2.5e-01 : f64,
       reduction_scale = 5.000000e-01 : f32}
  return
}
