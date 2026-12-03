// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s

// Rows [10240, 16384) of a static weight, with flattened scales.
// CHECK-LABEL: func.func @valid
// CHECK: row_offset = 10240 : i64
func.func @valid(%ctx: !hip.context, %a: tensor<?x?x2560xf16>,
                 %b: tensor<16384x80x16xui8>, %s: tensor<1310720xf16>,
                 %e: tensor<?x?x6144xf16>) -> tensor<?x?x6144xf16> {
  %y = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<?x?x2560xf16>, tensor<16384x80x16xui8>, tensor<1310720xf16>) outs(%e : tensor<?x?x6144xf16>) {K = 2560 : i64, N = 6144 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 2 : i64, row_offset = 10240 : i64} : tensor<?x?x6144xf16>
  return %y : tensor<?x?x6144xf16>
}

// -----

func.func @past_end(%ctx: !hip.context, %a: tensor<1x8x2560xf16>,
                    %b: tensor<16384x80x16xui8>, %s: tensor<16384x80xf16>,
                    %e: tensor<1x8x6144xf16>) -> tensor<1x8x6144xf16> {
  // expected-error @+1 {{row_offset needs a static B with at least row_offset + N rows}}
  %y = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<1x8x2560xf16>, tensor<16384x80x16xui8>, tensor<16384x80xf16>) outs(%e : tensor<1x8x6144xf16>) {K = 2560 : i64, N = 6144 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 2 : i64, row_offset = 10241 : i64} : tensor<1x8x6144xf16>
  return %y : tensor<1x8x6144xf16>
}

// -----

func.func @dynamic_b(%ctx: !hip.context, %a: tensor<1x8x2560xf16>,
                     %b: tensor<?x80x16xui8>, %s: tensor<16384x80xf16>,
                     %e: tensor<1x8x6144xf16>) -> tensor<1x8x6144xf16> {
  // expected-error @+1 {{row_offset needs a static B with at least row_offset + N rows}}
  %y = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<1x8x2560xf16>, tensor<?x80x16xui8>, tensor<16384x80xf16>) outs(%e : tensor<1x8x6144xf16>) {K = 2560 : i64, N = 6144 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 2 : i64, row_offset = 10240 : i64} : tensor<1x8x6144xf16>
  return %y : tensor<1x8x6144xf16>
}

// -----

func.func @ragged_scales(%ctx: !hip.context, %a: tensor<1x8x2560xf16>,
                         %b: tensor<16384x80x16xui8>, %s: tensor<1310721xf16>,
                         %e: tensor<1x8x6144xf16>) -> tensor<1x8x6144xf16> {
  // expected-error @+1 {{row_offset needs static scales, zero_points and bias holding a whole number of elements per B row}}
  %y = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<1x8x2560xf16>, tensor<16384x80x16xui8>, tensor<1310721xf16>) outs(%e : tensor<1x8x6144xf16>) {K = 2560 : i64, N = 6144 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 2 : i64, row_offset = 10240 : i64} : tensor<1x8x6144xf16>
  return %y : tensor<1x8x6144xf16>
}

// -----

func.func @negative(%ctx: !hip.context, %a: tensor<1x8x2560xf16>,
                    %b: tensor<16384x80x16xui8>, %s: tensor<16384x80xf16>,
                    %e: tensor<1x8x6144xf16>) -> tensor<1x8x6144xf16> {
  // expected-error @+1 {{row_offset must be non-negative}}
  %y = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<1x8x2560xf16>, tensor<16384x80x16xui8>, tensor<16384x80xf16>) outs(%e : tensor<1x8x6144xf16>) {K = 2560 : i64, N = 6144 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 2 : i64, row_offset = -1 : i64} : tensor<1x8x6144xf16>
  return %y : tensor<1x8x6144xf16>
}

// -----

func.func @short_scales(%ctx: !hip.context, %a: tensor<?x?x2560xf16>,
                 %b: tensor<16384x80x16xui8>, %s: tensor<16384xf16>,
                 %e: tensor<?x?x6144xf16>) -> tensor<?x?x6144xf16> {
  // expected-error @+1 {{row_offset operand widths must match K, block_size and bits}}
  %y = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<?x?x2560xf16>, tensor<16384x80x16xui8>, tensor<16384xf16>) outs(%e : tensor<?x?x6144xf16>) {K = 2560 : i64, N = 6144 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 2 : i64, row_offset = 10240 : i64} : tensor<?x?x6144xf16>
  return %y : tensor<?x?x6144xf16>
}

// -----

func.func @short_zero_points(%ctx: !hip.context, %a: tensor<?x?x2560xf16>,
                 %b: tensor<16384x80x16xui8>, %s: tensor<1310720xf16>,
                 %zp: tensor<16384xui8>,
                 %e: tensor<?x?x6144xf16>) -> tensor<?x?x6144xf16> {
  // expected-error @+1 {{row_offset operand widths must match K, block_size and bits}}
  %y = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<?x?x2560xf16>, tensor<16384x80x16xui8>, tensor<1310720xf16>) zero_points(%zp : tensor<16384xui8>) outs(%e : tensor<?x?x6144xf16>) {K = 2560 : i64, N = 6144 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 2 : i64, row_offset = 10240 : i64} : tensor<?x?x6144xf16>
  return %y : tensor<?x?x6144xf16>
}


// -----

func.func @short_bias(%ctx: !hip.context, %a: tensor<?x?x2560xf16>,
                 %b: tensor<16384x80x16xui8>, %s: tensor<1310720xf16>,
                 %bias: tensor<32768xf16>,
                 %e: tensor<?x?x6144xf16>) -> tensor<?x?x6144xf16> {
  // expected-error @+1 {{row_offset operand widths must match K, block_size and bits}}
  %y = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<?x?x2560xf16>, tensor<16384x80x16xui8>, tensor<1310720xf16>) bias(%bias : tensor<32768xf16>) outs(%e : tensor<?x?x6144xf16>) {K = 2560 : i64, N = 6144 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 2 : i64, row_offset = 10240 : i64} : tensor<?x?x6144xf16>
  return %y : tensor<?x?x6144xf16>
}

// -----
// CHECK-LABEL: func.func @partial_final_block
func.func @partial_final_block(%ctx: !hip.context, %a: tensor<?x?x2550xf16>,
                 %b: tensor<16384x80x16xui8>, %s: tensor<1310720xf16>,
                 %e: tensor<?x?x6144xf16>) -> tensor<?x?x6144xf16> {
  %y = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<?x?x2550xf16>, tensor<16384x80x16xui8>, tensor<1310720xf16>) outs(%e : tensor<?x?x6144xf16>) {K = 2550 : i64, N = 6144 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 32 : i64, zp_elem_size = 2 : i64, row_offset = 10240 : i64} : tensor<?x?x6144xf16>
  return %y : tensor<?x?x6144xf16>
}
