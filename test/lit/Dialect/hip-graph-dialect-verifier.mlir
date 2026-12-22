// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --verify-diagnostics --split-input-file %s

func.func @cast_both_int(%a: tensor<8xui16>) -> tensor<8xi16> {
  // expected-error @+1 {{exactly one side must be quantized}}
  %0 = hip.storage_cast %a : tensor<8xui16> to tensor<8xi16>
  return %0 : tensor<8xi16>
}

// -----

func.func @cast_wrong_signedness(%a: tensor<8xi16>)
    -> tensor<8x!quant.uniform<u16:f32, 0.5>> {
  // expected-error @+1 {{storage type 'i16' does not match}}
  %0 = hip.storage_cast %a : tensor<8xi16> to tensor<8x!quant.uniform<u16:f32, 0.5>>
  return %0 : tensor<8x!quant.uniform<u16:f32, 0.5>>
}

// -----

func.func @cast_shape(%a: tensor<8xui16>)
    -> tensor<4x!quant.uniform<u16:f32, 0.5>> {
  // expected-error @+1 {{input and result shapes must match}}
  %0 = hip.storage_cast %a : tensor<8xui16> to tensor<4x!quant.uniform<u16:f32, 0.5>>
  return %0 : tensor<4x!quant.uniform<u16:f32, 0.5>>
}

// -----

// Mixed quantized and float operands are valid (no diagnostic).
func.func @add_mixed(%ctx: !hip.context, %a: tensor<8x!quant.uniform<u16:f32, 0.5>>,
                     %b: tensor<8xf32>) -> tensor<8xf32> {
  %e = tensor.empty() : tensor<8xf32>
  %s = hip.add(%ctx) ins(%a, %b : tensor<8x!quant.uniform<u16:f32, 0.5>>, tensor<8xf32>)
      outs(%e : tensor<8xf32>) -> tensor<8xf32>
  return %s : tensor<8xf32>
}

// -----

func.func @attr_on_quantized(%ctx: !hip.context, %a: tensor<8x!quant.uniform<u16:f32, 0.5>>)
    -> tensor<8x!quant.uniform<u16:f32, 0.5>> {
  %e = tensor.empty() : tensor<8x!quant.uniform<u16:f32, 0.5>>
  // expected-error @+1 {{'quant_types' is only valid on storage-typed operands}}
  %s = hip.add(%ctx) ins(%a, %a : tensor<8x!quant.uniform<u16:f32, 0.5>>, tensor<8x!quant.uniform<u16:f32, 0.5>>)
      outs(%e : tensor<8x!quant.uniform<u16:f32, 0.5>>)
      {quant_types = [!quant.uniform<u16:f32, 0.5>, !quant.uniform<u16:f32, 0.5>, !quant.uniform<u16:f32, 0.5>]}
      -> tensor<8x!quant.uniform<u16:f32, 0.5>>
  return %s : tensor<8x!quant.uniform<u16:f32, 0.5>>
}

// -----

func.func @attr_storage_mismatch(%ctx: !hip.context, %a: memref<8xui8>, %out: memref<8xui16>) {
  // expected-error @+1 {{operand element type 'ui8' does not match the 'quant_types' entry '!quant.uniform<u16:f32, 5.000000e-01>'}}
  hip.add(%ctx) ins(%a, %a : memref<8xui8>, memref<8xui8>) outs(%out : memref<8xui16>)
      {quant_types = [!quant.uniform<u16:f32, 0.5>, !quant.uniform<u16:f32, 0.5>, !quant.uniform<u16:f32, 0.5>]}
  return
}

// -----

func.func @attr_count(%ctx: !hip.context, %a: memref<8xui16>, %out: memref<8xui16>) {
  // expected-error @+1 {{'quant_types' expects 3 entries, got 1}}
  hip.add(%ctx) ins(%a, %a : memref<8xui16>, memref<8xui16>) outs(%out : memref<8xui16>)
      {quant_types = [!quant.uniform<u16:f32, 0.5>]}
  return
}

// -----

// A non-quantized entry must be the operand's own element type.

func.func @float_entry_mismatch(%ctx: !hip.context, %a: memref<8xf32>, %out: memref<8xf32>) {
  // expected-error @+1 {{operand element type 'f32' does not match the 'quant_types' entry 'f16'}}
  hip.add(%ctx) ins(%a, %a : memref<8xf32>, memref<8xf32>) outs(%out : memref<8xf32>)
      {quant_types = [f32, f32, f16]}
  return
}

// -----

// After legalization, a mixed op keeps quantized and float entries.
func.func @entries_mixed(%ctx: !hip.context, %a: memref<8xui16>, %b: memref<8xf32>, %out: memref<8xf32>) {
  hip.add(%ctx) ins(%a, %b : memref<8xui16>, memref<8xf32>) outs(%out : memref<8xf32>)
      {quant_types = [!quant.uniform<u16:f32, 0.5>, f32, f32]}
  return
}

// -----

func.func @matmul_mixed(%ctx: !hip.context, %a: tensor<4x4x!quant.uniform<i8:f32, 0.5>>,
                        %b: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %e = tensor.empty() : tensor<4x4xf32>
  %m = hip.matmul(%ctx) ins(%a, %b : tensor<4x4x!quant.uniform<i8:f32, 0.5>>, tensor<4x4xf32>)
      outs(%e : tensor<4x4xf32>) : tensor<4x4xf32>
  return %m : tensor<4x4xf32>
}

// -----

func.func @gemm_count(%ctx: !hip.context, %a: memref<4x4xi8>, %b: memref<4x4xi8>,
                      %c: memref<4xi32>, %out: memref<4x4xi8>) {
  // expected-error @+1 {{'quant_types' expects 4 entries, got 3}}
  hip.gemm(%ctx) ins(%a, %b, %c : memref<4x4xi8>, memref<4x4xi8>, memref<4xi32>)
      outs(%out : memref<4x4xi8>)
      {quant_types = [!quant.uniform<i8:f32, 0.5>, !quant.uniform<i8:f32, 0.5>, !quant.uniform<i8:f32, 0.5>]}
  return
}

// -----

func.func @matmul_mixed(%ctx: !hip.context, %a: tensor<4x8x!quant.uniform<i8:f32, 0.5>>,
                        %b: tensor<8x6xf32>) -> tensor<4x6xf32> {
  %e = tensor.empty() : tensor<4x6xf32>
  %m = hip.matmul(%ctx) ins(%a, %b : tensor<4x8x!quant.uniform<i8:f32, 0.5>>, tensor<8x6xf32>)
      outs(%e : tensor<4x6xf32>) : tensor<4x6xf32>
  return %m : tensor<4x6xf32>
}

// -----

// A float C with quantized A and B is a valid mixed gemm.

func.func @gemm_mixed_bias(%ctx: !hip.context, %a: tensor<4x8x!quant.uniform<i8:f32, 0.5>>,
                           %b: tensor<8x6x!quant.uniform<i8:f32, 0.5>>, %c: tensor<6xf32>)
    -> tensor<4x6x!quant.uniform<i8:f32, 0.5>> {
  %e = tensor.empty() : tensor<4x6x!quant.uniform<i8:f32, 0.5>>
  %g = hip.gemm(%ctx) ins(%a, %b, %c : tensor<4x8x!quant.uniform<i8:f32, 0.5>>, tensor<8x6x!quant.uniform<i8:f32, 0.5>>, tensor<6xf32>)
      outs(%e : tensor<4x6x!quant.uniform<i8:f32, 0.5>>) : tensor<4x6x!quant.uniform<i8:f32, 0.5>>
  return %g : tensor<4x6x!quant.uniform<i8:f32, 0.5>>
}

// -----

func.func @gemm_attr_count(%ctx: !hip.context, %a: memref<4x8xi8>, %b: memref<8x6xi8>,
                           %c: memref<6xi32>, %out: memref<4x6xi8>) {
  // expected-error @+1 {{'quant_types' expects 4 entries, got 3}}
  hip.gemm(%ctx) ins(%a, %b, %c : memref<4x8xi8>, memref<8x6xi8>, memref<6xi32>)
      outs(%out : memref<4x6xi8>)
      {quant_types = [!quant.uniform<i8:f32, 0.5>, !quant.uniform<i8:f32, 0.5>, !quant.uniform<i8:f32, 0.5>]}
  return
}

// -----

// A per-axis type needs one scale per index of its axis.

func.func @storage_cast_per_axis_count(%a: tensor<4x3xi8>) {
  // expected-error @+1 {{per-axis type has 2 scales for dimension 1 of size 3}}
  %0 = hip.storage_cast %a : tensor<4x3xi8> to tensor<4x3x!quant.uniform<i8:f32:1, {0.5, 0.25}>>
  return
}

// -----

func.func @storage_cast_per_axis_rank(%a: tensor<4xi8>) {
  // expected-error @+1 {{per-axis quantized dimension 1 is out of range for rank 1}}
  %0 = hip.storage_cast %a : tensor<4xi8> to tensor<4x!quant.uniform<i8:f32:1, {0.5, 0.25}>>
  return
}

// -----

// Sub-channel scales must tile the tensor: 8 rows in blocks of 4 need 2 rows
// of scales (a partial last block counts, so 6 rows would need 2 as well).

func.func @storage_cast_sub_channel_tiling(%a: tensor<8x2xi8>) {
  // expected-error @+1 {{sub-channel scales of shape [3, 2] do not tile dimension 0 of size 8 in blocks of 4}}
  %0 = hip.storage_cast %a : tensor<8x2xi8> to tensor<8x2x!quant.uniform<i8:f32:{0:4, 1:1}, {{0.5, 0.5}, {0.5, 0.5}, {0.5, 0.5}}>>
  return
}

// -----

// 4-bit storage lives in an 8-bit tensor (the packed_int4 layout).

func.func @storage_cast_i4_container(%a: tensor<8xi4>) {
  // expected-error @+1 {{storage type 'i4' does not match '!quant.uniform<i4:f32, 5.000000e-01>' (expected 'i8')}}
  %0 = hip.storage_cast %a : tensor<8xi4> to tensor<8x!quant.uniform<i4:f32, 0.5>>
  return
}

// -----

// The interface verifier checks operand shapes against per-axis types too.

func.func @matmul_per_axis_shape(%ctx: !hip.context, %a: tensor<4x8xf32>,
                                 %b: tensor<8x6x!quant.uniform<i8:f32:1, {0.5, 0.25}>>)
    -> tensor<4x6xf32> {
  %e = tensor.empty() : tensor<4x6xf32>
  // expected-error @+1 {{per-axis type has 2 scales for dimension 1 of size 6}}
  %m = hip.matmul(%ctx) ins(%a, %b : tensor<4x8xf32>, tensor<8x6x!quant.uniform<i8:f32:1, {0.5, 0.25}>>)
      outs(%e : tensor<4x6xf32>) : tensor<4x6xf32>
  return %m : tensor<4x6xf32>
}

// -----

// After legalization the `quant_types` entry is checked against the storage
// operand's shape.

func.func @matmul_attr_per_axis_shape(%ctx: !hip.context, %a: memref<4x8xf32>,
                                      %b: memref<8x6xi8>, %out: memref<4x6xf32>) {
  // expected-error @+1 {{per-axis type has 2 scales for dimension 1 of size 6}}
  hip.matmul(%ctx) ins(%a, %b : memref<4x8xf32>, memref<8x6xi8>)
      outs(%out : memref<4x6xf32>)
      {quant_types = [f32, !quant.uniform<i8:f32:1, {0.5, 0.25}>, f32]}
  return
}
