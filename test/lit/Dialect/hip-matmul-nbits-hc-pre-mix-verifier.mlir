// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s

// CHECK-LABEL: func.func @valid
// CHECK: hip.matmul_nbits_hc_pre_mix
func.func @valid(%ctx: !hip.context, %a: tensor<?x?x320xf16>,
                 %b: tensor<10240x10x16xui8>, %s: tensor<10240x10xf16>,
                 %x: tensor<?x?x10240xf16>, %e: tensor<?x?x2560xf16>)
    -> tensor<?x?x2560xf16> {
  %y = hip.matmul_nbits_hc_pre_mix(%ctx) ins(%a, %b, %s, %x : tensor<?x?x320xf16>, tensor<10240x10x16xui8>, tensor<10240x10xf16>, tensor<?x?x10240xf16>) outs(%e : tensor<?x?x2560xf16>) {K = 320 : i64, N = 10240 : i64, bits = 4 : i64, block_size = 32 : i64, branches = 4 : i64, hidden = 2560 : i64, reduction_scale = 2.500000e-01 : f32} : tensor<?x?x2560xf16>
  return %y : tensor<?x?x2560xf16>
}

// -----

func.func @n_mismatch(%ctx: !hip.context, %a: tensor<1x8x320xf16>,
                      %b: tensor<10240x10x16xui8>, %s: tensor<10240x10xf16>,
                      %x: tensor<1x8x10240xf16>, %e: tensor<1x8x2560xf16>)
    -> tensor<1x8x2560xf16> {
  // expected-error @+1 {{N must be branches * hidden}}
  %y = hip.matmul_nbits_hc_pre_mix(%ctx) ins(%a, %b, %s, %x : tensor<1x8x320xf16>, tensor<10240x10x16xui8>, tensor<10240x10xf16>, tensor<1x8x10240xf16>) outs(%e : tensor<1x8x2560xf16>) {K = 320 : i64, N = 10240 : i64, bits = 4 : i64, block_size = 32 : i64, branches = 2 : i64, hidden = 2560 : i64, reduction_scale = 2.500000e-01 : f32} : tensor<1x8x2560xf16>
  return %y : tensor<1x8x2560xf16>
}

// -----

func.func @output_width(%ctx: !hip.context, %a: tensor<1x8x320xf16>,
                        %b: tensor<10240x10x16xui8>, %s: tensor<10240x10xf16>,
                        %x: tensor<1x8x10240xf16>, %e: tensor<1x8x10240xf16>)
    -> tensor<1x8x10240xf16> {
  // expected-error @+1 {{expected A [..., K], streams [..., N] and output [..., hidden]}}
  %y = hip.matmul_nbits_hc_pre_mix(%ctx) ins(%a, %b, %s, %x : tensor<1x8x320xf16>, tensor<10240x10x16xui8>, tensor<10240x10xf16>, tensor<1x8x10240xf16>) outs(%e : tensor<1x8x10240xf16>) {K = 320 : i64, N = 10240 : i64, bits = 4 : i64, block_size = 32 : i64, branches = 4 : i64, hidden = 2560 : i64, reduction_scale = 2.500000e-01 : f32} : tensor<1x8x10240xf16>
  return %y : tensor<1x8x10240xf16>
}

// -----

func.func @leading_dims(%ctx: !hip.context, %a: tensor<1x8x320xf16>,
                        %b: tensor<10240x10x16xui8>, %s: tensor<10240x10xf16>,
                        %x: tensor<1x4x10240xf16>, %e: tensor<1x8x2560xf16>)
    -> tensor<1x8x2560xf16> {
  // expected-error @+1 {{A, streams and output must share leading dims}}
  %y = hip.matmul_nbits_hc_pre_mix(%ctx) ins(%a, %b, %s, %x : tensor<1x8x320xf16>, tensor<10240x10x16xui8>, tensor<10240x10xf16>, tensor<1x4x10240xf16>) outs(%e : tensor<1x8x2560xf16>) {K = 320 : i64, N = 10240 : i64, bits = 4 : i64, block_size = 32 : i64, branches = 4 : i64, hidden = 2560 : i64, reduction_scale = 2.500000e-01 : f32} : tensor<1x8x2560xf16>
  return %y : tensor<1x8x2560xf16>
}

// -----

func.func @element_type(%ctx: !hip.context, %a: tensor<1x8x320xf16>,
                        %b: tensor<10240x10x16xui8>, %s: tensor<10240x10xf16>,
                        %x: tensor<1x8x10240xf32>, %e: tensor<1x8x2560xf16>)
    -> tensor<1x8x2560xf16> {
  // expected-error @+1 {{A, streams and output must share an element type}}
  %y = hip.matmul_nbits_hc_pre_mix(%ctx) ins(%a, %b, %s, %x : tensor<1x8x320xf16>, tensor<10240x10x16xui8>, tensor<10240x10xf16>, tensor<1x8x10240xf32>) outs(%e : tensor<1x8x2560xf16>) {K = 320 : i64, N = 10240 : i64, bits = 4 : i64, block_size = 32 : i64, branches = 4 : i64, hidden = 2560 : i64, reduction_scale = 2.500000e-01 : f32} : tensor<1x8x2560xf16>
  return %y : tensor<1x8x2560xf16>
}
