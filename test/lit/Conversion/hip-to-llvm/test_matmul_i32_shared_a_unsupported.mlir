// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// An i32 hip.matmul with one A shared by a statically batched B must be
// rejected. The integer kernel takes its batch count from A (1 here) and has
// no A batch stride, so lowering it would compute only B's first matrix and
// leave the rest of the output unwritten, with no error. f32 and f16 take the
// strided hipBLASLt entry point instead (test_matmul.mlir); a dynamic-batch B
// still lowers because it may run with batch 1.

// RUN: hip-mlir-opt --convert-hip-to-llvm --split-input-file --verify-diagnostics %s

// Rank-2 A [M, K] against B [batch, K, N].
func.func @i32_rank2_a_batched_b(%ctx: !hip.context,
                                 %A: memref<8x4xi32, 1>,
                                 %B: memref<2x4x16xi32, 1>,
                                 %output: memref<2x8x16xi32, 1>) {
  // expected-error @+2 {{hip.matmul of i32 does not support a shared A against a batched B: the integer kernel takes its batch count from A}}
  // expected-error @+1 {{failed to legalize operation 'hip.matmul'}}
  hip.matmul(%ctx)
      ins(%A, %B : memref<8x4xi32, 1>, memref<2x4x16xi32, 1>)
      outs(%output : memref<2x8x16xi32, 1>)
  return
}

// -----

// A with unit leading dims [1, M, K] is one matrix too.
func.func @i32_unit_a_batched_b(%ctx: !hip.context,
                                %A: memref<1x8x4xi32, 1>,
                                %B: memref<3x4x16xi32, 1>,
                                %output: memref<3x8x16xi32, 1>) {
  // expected-error @+2 {{hip.matmul of i32 does not support a shared A against a batched B: the integer kernel takes its batch count from A}}
  // expected-error @+1 {{failed to legalize operation 'hip.matmul'}}
  hip.matmul(%ctx)
      ins(%A, %B : memref<1x8x4xi32, 1>, memref<3x4x16xi32, 1>)
      outs(%output : memref<3x8x16xi32, 1>)
  return
}
