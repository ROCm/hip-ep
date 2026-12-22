// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-fold-qdq-to-quant-types reads Q/DQ scales and zero points from
// file-backed hip.constants as well as inline ones, including packed 4-bit
// zero points (two per byte, low nibble first). Memory-address constants are
// process-local and never resolved, so their Q/DQ do not fold.

// RUN: split-file %s %t
// Bytes 0-15: f32 scales 0.5, 0.25, 0.125, 1.0 (little-endian).
// Bytes 16-17: packed u4 zero points 1, 2, 3, 4 (0x21, 0x43).
// Byte 18: packed i4 zero points -1, 7 (0x7F).
// RUN: printf '\000\000\000\077\000\000\200\076\000\000\000\076\000\000\200\077\041\103\177' > %t/params.bin
// RUN: cd %t && hip-mlir-opt --split-input-file --hip-fold-qdq-to-quant-types file-source.mlir | FileCheck %s --check-prefix=FILE
// RUN: hip-mlir-opt --hip-fold-qdq-to-quant-types %t/memory-source.mlir | FileCheck %s --check-prefix=MEMORY

// FILE-LABEL: func.func @packed_uint4_per_axis
// FILE:         hip.storage_cast %{{.*}} : tensor<8x4xui8> to tensor<8x4x!quant.uniform<u4:f32:1, {5.000000e-01:1,2.500000e-01:2,1.250000e-01:3,1.000000e+00:4}>>
// FILE-NOT:     hip.dequantize_linear

// FILE-LABEL: func.func @packed_int4_per_axis_signed
// FILE:         hip.storage_cast %{{.*}} : tensor<8x2xi8> to tensor<8x2x!quant.uniform<i4:f32:1, {5.000000e-01:-1,2.500000e-01:7}>>
// FILE-NOT:     hip.dequantize_linear

// The packed zero points as a blocked [2, 2] operand: same nibble order,
// flattened row-major.
// FILE-LABEL: func.func @packed_uint4_blocked
// FILE:         hip.storage_cast %{{.*}} : tensor<8x2xui8> to tensor<8x2x!quant.uniform<u4:f32:{0:4, 1:1}, {{\{}}{5.000000e-01:1, 2.500000e-01:2}, {1.250000e-01:3, 1.000000e+00:4}}>>
// FILE-NOT:     hip.dequantize_linear

// MEMORY-LABEL: func.func @memory_scale
// MEMORY:         hip.dequantize_linear
// MEMORY-NOT:     hip.storage_cast

//--- file-source.mlir
func.func @packed_uint4_per_axis(%ctx: !hip.context, %a: tensor<1x8xf32>, %w: tensor<8x4xui8>) -> tensor<1x4xf32> {
  %s = hip.constant {location = "params.bin", offset = 0 : i64, size = 16 : i64} : tensor<4xf32>
  %z = hip.constant {location = "params.bin", offset = 16 : i64, size = 2 : i64} : tensor<4xui8>
  %d_e = tensor.empty() : tensor<8x4xf32>
  %d = hip.dequantize_linear(%ctx)
      ins(%w, %s : tensor<8x4xui8>, tensor<4xf32>)
      zero_point(%z : tensor<4xui8>)
      outs(%d_e : tensor<8x4xf32>)
      {axis = 1 : i64, block_size = 0 : i64, packed_int4} : tensor<8x4xf32>
  %e = tensor.empty() : tensor<1x4xf32>
  %m = hip.matmul(%ctx) ins(%a, %d : tensor<1x8xf32>, tensor<8x4xf32>) outs(%e : tensor<1x4xf32>) : tensor<1x4xf32>
  return %m : tensor<1x4xf32>
}

// -----

func.func @packed_int4_per_axis_signed(%ctx: !hip.context, %a: tensor<1x8xf32>, %w: tensor<8x2xi8>) -> tensor<1x2xf32> {
  %s = hip.constant {value = dense<[0.5, 0.25]> : tensor<2xf32>} : tensor<2xf32>
  %z = hip.constant {location = "params.bin", offset = 18 : i64, size = 1 : i64} : tensor<2xi8>
  %d_e = tensor.empty() : tensor<8x2xf32>
  %d = hip.dequantize_linear(%ctx)
      ins(%w, %s : tensor<8x2xi8>, tensor<2xf32>)
      zero_point(%z : tensor<2xi8>)
      outs(%d_e : tensor<8x2xf32>)
      {axis = 1 : i64, block_size = 0 : i64, packed_int4} : tensor<8x2xf32>
  %e = tensor.empty() : tensor<1x2xf32>
  %m = hip.matmul(%ctx) ins(%a, %d : tensor<1x8xf32>, tensor<8x2xf32>) outs(%e : tensor<1x2xf32>) : tensor<1x2xf32>
  return %m : tensor<1x2xf32>
}

// -----

func.func @packed_uint4_blocked(%ctx: !hip.context, %a: tensor<1x8xf32>, %w: tensor<8x2xui8>) -> tensor<1x2xf32> {
  %s = hip.constant {location = "params.bin", offset = 0 : i64, size = 16 : i64} : tensor<2x2xf32>
  %z = hip.constant {location = "params.bin", offset = 16 : i64, size = 2 : i64} : tensor<2x2xui8>
  %d_e = tensor.empty() : tensor<8x2xf32>
  %d = hip.dequantize_linear(%ctx)
      ins(%w, %s : tensor<8x2xui8>, tensor<2x2xf32>)
      zero_point(%z : tensor<2x2xui8>)
      outs(%d_e : tensor<8x2xf32>)
      {axis = 0 : i64, block_size = 4 : i64, packed_int4} : tensor<8x2xf32>
  %e = tensor.empty() : tensor<1x2xf32>
  %m = hip.matmul(%ctx) ins(%a, %d : tensor<1x8xf32>, tensor<8x2xf32>) outs(%e : tensor<1x2xf32>) : tensor<1x2xf32>
  return %m : tensor<1x2xf32>
}

//--- memory-source.mlir
func.func @memory_scale(%ctx: !hip.context, %a: tensor<1x8xf32>, %w: tensor<8x4xi8>) -> tensor<1x4xf32> {
  %s = hip.constant {memory_address = 4096 : i64, size = 16 : i64} : tensor<4xf32>
  %d_e = tensor.empty() : tensor<8x4xf32>
  %d = hip.dequantize_linear(%ctx)
      ins(%w, %s : tensor<8x4xi8>, tensor<4xf32>)
      outs(%d_e : tensor<8x4xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<8x4xf32>
  %e = tensor.empty() : tensor<1x4xf32>
  %m = hip.matmul(%ctx) ins(%a, %d : tensor<1x8xf32>, tensor<8x4xf32>) outs(%e : tensor<1x4xf32>) : tensor<1x4xf32>
  return %m : tensor<1x4xf32>
}
