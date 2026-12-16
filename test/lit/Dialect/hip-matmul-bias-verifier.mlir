// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip.matmul's optional bias: a rank-1 [N] row bias, a rank-2 B, and transA = 0
// when A has rank > 2.

// RUN: hip-mlir-opt --verify-diagnostics --split-input-file %s

func.func @matmul_bias_rank2(%ctx: !hip.context, %a: memref<4x8xf32>, %b: memref<8x6xf32>,
                             %bias: memref<4x6xf32>, %out: memref<4x6xf32>) {
  // expected-error @+1 {{bias must be rank 1}}
  hip.matmul(%ctx) ins(%a, %b, %bias : memref<4x8xf32>, memref<8x6xf32>, memref<4x6xf32>)
      outs(%out : memref<4x6xf32>)
  return
}

// -----

func.func @matmul_bias_length(%ctx: !hip.context, %a: memref<4x8xf32>, %b: memref<8x6xf32>,
                              %bias: memref<5xf32>, %out: memref<4x6xf32>) {
  // expected-error @+1 {{bias length 5 does not match N = 6}}
  hip.matmul(%ctx) ins(%a, %b, %bias : memref<4x8xf32>, memref<8x6xf32>, memref<5xf32>)
      outs(%out : memref<4x6xf32>)
  return
}

// -----

func.func @matmul_bias_rank3_weight(%ctx: !hip.context, %a: memref<2x4x8xf32>, %b: memref<2x8x6xf32>,
                                    %bias: memref<6xf32>, %out: memref<2x4x6xf32>) {
  // expected-error @+1 {{bias requires a rank-2 B}}
  hip.matmul(%ctx) ins(%a, %b, %bias : memref<2x4x8xf32>, memref<2x8x6xf32>, memref<6xf32>)
      outs(%out : memref<2x4x6xf32>)
  return
}

// -----

func.func @matmul_bias_trans_a(%ctx: !hip.context, %a: memref<2x8x4xf32>, %b: memref<8x6xf32>,
                               %bias: memref<6xf32>, %out: memref<2x4x6xf32>) {
  // expected-error @+1 {{bias with a rank > 2 A requires transA = 0}}
  hip.matmul(%ctx) ins(%a, %b, %bias : memref<2x8x4xf32>, memref<8x6xf32>, memref<6xf32>)
      outs(%out : memref<2x4x6xf32>) {transA = 1 : i64}
  return
}

// -----

func.func @matmul_bias_elem_type(%ctx: !hip.context, %a: memref<4x8xf16>, %b: memref<8x6xf16>,
                                 %bias: memref<6xf32>, %out: memref<4x6xf16>) {
  // expected-error @+1 {{bias element type 'f32' must match the element type of A, B and the output}}
  hip.matmul(%ctx) ins(%a, %b, %bias : memref<4x8xf16>, memref<8x6xf16>, memref<6xf32>)
      outs(%out : memref<4x6xf16>)
  return
}

// -----

func.func @matmul_bias_b_elem_type(%ctx: !hip.context, %a: memref<4x8xf16>, %b: memref<8x6xf32>,
                                   %bias: memref<6xf16>, %out: memref<4x6xf16>) {
  // expected-error @+1 {{bias element type 'f16' must match the element type of A, B and the output}}
  hip.matmul(%ctx) ins(%a, %b, %bias : memref<4x8xf16>, memref<8x6xf32>, memref<6xf16>)
      outs(%out : memref<4x6xf16>)
  return
}
