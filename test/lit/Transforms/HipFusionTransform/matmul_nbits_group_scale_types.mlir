// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// BF16 scales must retain the individual dtype-coded runtime ABI.
// CHECK-LABEL: func.func @bf16_scales_remain_individual
// CHECK-NOT: hip.matmul_nbits_group
// CHECK: hip.matmul_nbits(
// CHECK-SAME: scale_data_type = 2
// CHECK-NOT: hip.matmul_nbits_group
// CHECK: hip.matmul_nbits(
// CHECK-SAME: scale_data_type = 2
// CHECK-NOT: hip.matmul_nbits_group
// CHECK: return
func.func @bf16_scales_remain_individual(
    %ctx: !hip.context, %x: tensor<1x1x64xf16>,
    %b: tensor<32x2x16xui8>, %b_other: tensor<32x2x16xui8>,
    %s: tensor<32x2xbf16>)
    -> (tensor<1x1x32xf16>, tensor<1x1x32xf16>) {
  %e0 = tensor.empty() : tensor<1x1x32xf16>
  %q = hip.matmul_nbits(%ctx) ins(%x, %b, %s :
      tensor<1x1x64xf16>, tensor<32x2x16xui8>, tensor<32x2xbf16>)
      outs(%e0 : tensor<1x1x32xf16>)
      {K = 64 : i64, N = 32 : i64, bits = 4 : i64, block_size = 32 : i64,
       accuracy_level = 4 : i64, zp_elem_size = 0 : i64,
       scale_data_type = 2 : i64} : tensor<1x1x32xf16>
  %e1 = tensor.empty() : tensor<1x1x32xf16>
  %k = hip.matmul_nbits(%ctx) ins(%x, %b_other, %s :
      tensor<1x1x64xf16>, tensor<32x2x16xui8>, tensor<32x2xbf16>)
      outs(%e1 : tensor<1x1x32xf16>)
      {K = 64 : i64, N = 32 : i64, bits = 4 : i64, block_size = 32 : i64,
       accuracy_level = 4 : i64, zp_elem_size = 0 : i64,
       scale_data_type = 2 : i64} : tensor<1x1x32xf16>
  return %q, %k : tensor<1x1x32xf16>, tensor<1x1x32xf16>
}

// -----

// FLOAT's dtype code is zero, but the grouped ABI must receive four bytes.
// CHECK-LABEL: func.func @f32_scales_group_with_byte_width
// CHECK: hip.matmul_nbits_group(
// CHECK-SAME: scale_elem_size = 4
// CHECK-NOT: hip.matmul_nbits(
// CHECK: return
func.func @f32_scales_group_with_byte_width(
    %ctx: !hip.context, %x: tensor<1x1x64xf16>,
    %b: tensor<32x2x16xui8>, %b_other: tensor<32x2x16xui8>,
    %s: tensor<32x2xf32>)
    -> (tensor<1x1x32xf16>, tensor<1x1x32xf16>) {
  %e0 = tensor.empty() : tensor<1x1x32xf16>
  %q = hip.matmul_nbits(%ctx) ins(%x, %b, %s :
      tensor<1x1x64xf16>, tensor<32x2x16xui8>, tensor<32x2xf32>)
      outs(%e0 : tensor<1x1x32xf16>)
      {K = 64 : i64, N = 32 : i64, bits = 4 : i64, block_size = 32 : i64,
       accuracy_level = 4 : i64, zp_elem_size = 0 : i64,
       scale_data_type = 0 : i64} : tensor<1x1x32xf16>
  %e1 = tensor.empty() : tensor<1x1x32xf16>
  %k = hip.matmul_nbits(%ctx) ins(%x, %b_other, %s :
      tensor<1x1x64xf16>, tensor<32x2x16xui8>, tensor<32x2xf32>)
      outs(%e1 : tensor<1x1x32xf16>)
      {K = 64 : i64, N = 32 : i64, bits = 4 : i64, block_size = 32 : i64,
       accuracy_level = 4 : i64, zp_elem_size = 0 : i64,
       scale_data_type = 0 : i64} : tensor<1x1x32xf16>
  return %q, %k : tensor<1x1x32xf16>, tensor<1x1x32xf16>
}
