// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --pass-pipeline="builtin.module(func.func(hip-fold-transpose-into-matmul))" --split-input-file %s | FileCheck %s

// A last-two-dims hip.transpose feeding hip.matmul / hip.gemm becomes the
// operand's transA / transB flag. See lib/Dialect/Hip/IR/HipMatmulTransposeFold.cpp.

// CHECK-LABEL: func.func @fold_b
// CHECK-NOT:     hip.transpose
// CHECK:         hip.matmul(%{{.*}}) ins(%arg1, %arg2 : tensor<2x4x8xf32>, tensor<2x16x8xf32>)
// CHECK-SAME:    transB = 1
func.func @fold_b(%ctx: !hip.context, %a: tensor<2x4x8xf32>,
                  %k: tensor<2x16x8xf32>) -> tensor<2x4x16xf32> {
  %e = tensor.empty() : tensor<2x8x16xf32>
  %kt = hip.transpose(%ctx) ins(%k : tensor<2x16x8xf32>)
                            outs(%e : tensor<2x8x16xf32>)
                            {perm = [0, 2, 1]} : tensor<2x8x16xf32>
  %o = tensor.empty() : tensor<2x4x16xf32>
  %r = hip.matmul(%ctx) ins(%a, %kt : tensor<2x4x8xf32>, tensor<2x8x16xf32>)
                        outs(%o : tensor<2x4x16xf32>) : tensor<2x4x16xf32>
  return %r : tensor<2x4x16xf32>
}

// -----

// Both operands, and a rank-4 batch whose leading dims stay put.
// CHECK-LABEL: func.func @fold_a_and_b
// CHECK-NOT:     hip.transpose
// CHECK:         hip.matmul(%{{.*}}) ins(%arg1, %arg2 : tensor<2x3x8x4xf32>, tensor<2x3x16x8xf32>)
// CHECK-SAME:    transA = 1
// CHECK-SAME:    transB = 1
func.func @fold_a_and_b(%ctx: !hip.context, %a: tensor<2x3x8x4xf32>,
                        %k: tensor<2x3x16x8xf32>) -> tensor<2x3x4x16xf32> {
  %ea = tensor.empty() : tensor<2x3x4x8xf32>
  %at = hip.transpose(%ctx) ins(%a : tensor<2x3x8x4xf32>)
                            outs(%ea : tensor<2x3x4x8xf32>)
                            {perm = [0, 1, 3, 2]} : tensor<2x3x4x8xf32>
  %eb = tensor.empty() : tensor<2x3x8x16xf32>
  %kt = hip.transpose(%ctx) ins(%k : tensor<2x3x16x8xf32>)
                            outs(%eb : tensor<2x3x8x16xf32>)
                            {perm = [0, 1, 3, 2]} : tensor<2x3x8x16xf32>
  %o = tensor.empty() : tensor<2x3x4x16xf32>
  %r = hip.matmul(%ctx) ins(%at, %kt : tensor<2x3x4x8xf32>, tensor<2x3x8x16xf32>)
                        outs(%o : tensor<2x3x4x16xf32>) : tensor<2x3x4x16xf32>
  return %r : tensor<2x3x4x16xf32>
}

// -----

// A transpose of an operand that is already transposed turns the flag off.
// CHECK-LABEL: func.func @flip_back
// CHECK-NOT:     hip.transpose
// CHECK:         hip.matmul(%{{.*}}) ins(%arg1, %arg2 : tensor<4x8xf32>, tensor<8x16xf32>)
// CHECK-NOT:     transB = 1
func.func @flip_back(%ctx: !hip.context, %a: tensor<4x8xf32>,
                     %b: tensor<8x16xf32>) -> tensor<4x16xf32> {
  %e = tensor.empty() : tensor<16x8xf32>
  %bt = hip.transpose(%ctx) ins(%b : tensor<8x16xf32>)
                            outs(%e : tensor<16x8xf32>)
                            {perm = [1, 0]} : tensor<16x8xf32>
  %o = tensor.empty() : tensor<4x16xf32>
  %r = hip.matmul(%ctx) ins(%a, %bt : tensor<4x8xf32>, tensor<16x8xf32>)
                        outs(%o : tensor<4x16xf32>) {transB = 1 : i64} : tensor<4x16xf32>
  return %r : tensor<4x16xf32>
}

// -----

// Dynamic dims fold the same way: the destination is unchanged.
// CHECK-LABEL: func.func @fold_dynamic
// CHECK-NOT:     hip.transpose
// CHECK:         hip.matmul(%{{.*}}) ins(%arg1, %arg2 : tensor<?x?x64xf16>, tensor<?x?x64xf16>)
// CHECK-SAME:    transB = 1
func.func @fold_dynamic(%ctx: !hip.context, %q: tensor<?x?x64xf16>,
                        %k: tensor<?x?x64xf16>, %d0: index, %d1: index, %d2: index)
    -> tensor<?x?x?xf16> {
  %e = tensor.empty(%d0, %d1) : tensor<?x64x?xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<?x?x64xf16>)
                            outs(%e : tensor<?x64x?xf16>)
                            {perm = [0, 2, 1]} : tensor<?x64x?xf16>
  %o = tensor.empty(%d0, %d1, %d2) : tensor<?x?x?xf16>
  %r = hip.matmul(%ctx) ins(%q, %kt : tensor<?x?x64xf16>, tensor<?x64x?xf16>)
                        outs(%o : tensor<?x?x?xf16>) : tensor<?x?x?xf16>
  return %r : tensor<?x?x?xf16>
}

// -----

// A transpose with a second reader stays: folding would keep it materialized.
// CHECK-LABEL: func.func @multi_use_kept
// CHECK:         hip.transpose
// CHECK:         hip.matmul
// CHECK-NOT:     transB = 1
func.func @multi_use_kept(%ctx: !hip.context, %a: tensor<4x8xf32>,
                          %b: tensor<16x8xf32>)
    -> (tensor<4x16xf32>, tensor<8x16xf32>) {
  %e = tensor.empty() : tensor<8x16xf32>
  %bt = hip.transpose(%ctx) ins(%b : tensor<16x8xf32>)
                            outs(%e : tensor<8x16xf32>)
                            {perm = [1, 0]} : tensor<8x16xf32>
  %o = tensor.empty() : tensor<4x16xf32>
  %r = hip.matmul(%ctx) ins(%a, %bt : tensor<4x8xf32>, tensor<8x16xf32>)
                        outs(%o : tensor<4x16xf32>) : tensor<4x16xf32>
  return %r, %bt : tensor<4x16xf32>, tensor<8x16xf32>
}

// -----

// A tensor.dim of the transpose is a shape query, not a reader: the fold
// applies and the query moves to the transpose's destination. Resolving shape
// queries before the fold would change what the fusions after it match.
// CHECK-LABEL: func.func @dim_reader_folded
// CHECK-NOT:     hip.transpose
// CHECK:         hip.matmul
// CHECK-SAME:    transB = 1
func.func @dim_reader_folded(%ctx: !hip.context, %a: tensor<4x8xf32>,
                             %b: tensor<16x8xf32>) -> (tensor<4x16xf32>, index) {
  %c0 = arith.constant 0 : index
  %e = tensor.empty() : tensor<8x16xf32>
  %bt = hip.transpose(%ctx) ins(%b : tensor<16x8xf32>)
                            outs(%e : tensor<8x16xf32>)
                            {perm = [1, 0]} : tensor<8x16xf32>
  %d = tensor.dim %bt, %c0 : tensor<8x16xf32>
  %o = tensor.empty() : tensor<4x16xf32>
  %r = hip.matmul(%ctx) ins(%a, %bt : tensor<4x8xf32>, tensor<8x16xf32>)
                        outs(%o : tensor<4x16xf32>) : tensor<4x16xf32>
  return %r, %d : tensor<4x16xf32>, index
}

// -----

// A permutation that moves a batch dim is not a last-two swap.
// CHECK-LABEL: func.func @batch_perm_kept
// CHECK:         hip.transpose
// CHECK-NOT:     transB = 1
func.func @batch_perm_kept(%ctx: !hip.context, %a: tensor<2x3x4x8xf32>,
                           %b: tensor<3x2x8x16xf32>) -> tensor<2x3x4x16xf32> {
  %e = tensor.empty() : tensor<2x3x8x16xf32>
  %bt = hip.transpose(%ctx) ins(%b : tensor<3x2x8x16xf32>)
                            outs(%e : tensor<2x3x8x16xf32>)
                            {perm = [1, 0, 2, 3]} : tensor<2x3x8x16xf32>
  %o = tensor.empty() : tensor<2x3x4x16xf32>
  %r = hip.matmul(%ctx) ins(%a, %bt : tensor<2x3x4x8xf32>, tensor<2x3x8x16xf32>)
                        outs(%o : tensor<2x3x4x16xf32>) : tensor<2x3x4x16xf32>
  return %r : tensor<2x3x4x16xf32>
}

// -----

// hip.gemm takes the same fold on its A and B inputs.
// CHECK-LABEL: func.func @gemm_fold
// CHECK-NOT:     hip.transpose
// CHECK:         hip.gemm(%{{.*}}) ins(%arg1, %arg2 : tensor<4x8xf32>, tensor<16x8xf32>)
// CHECK-SAME:    transB = 1
func.func @gemm_fold(%ctx: !hip.context, %a: tensor<4x8xf32>,
                     %b: tensor<16x8xf32>) -> tensor<4x16xf32> {
  %e = tensor.empty() : tensor<8x16xf32>
  %bt = hip.transpose(%ctx) ins(%b : tensor<16x8xf32>)
                            outs(%e : tensor<8x16xf32>)
                            {perm = [1, 0]} : tensor<8x16xf32>
  %o = tensor.empty() : tensor<4x16xf32>
  %r = hip.gemm(%ctx) ins(%a, %bt : tensor<4x8xf32>, tensor<8x16xf32>)
                      outs(%o : tensor<4x16xf32>) : tensor<4x16xf32>
  return %r : tensor<4x16xf32>
}

// -----

// An i32 hip.matmul keeps its transpose: its lowering rejects transpose flags.
// CHECK-LABEL: func.func @i32_matmul_kept
// CHECK:         hip.transpose
// CHECK:         hip.matmul
// CHECK-NOT:     transB = 1
func.func @i32_matmul_kept(%ctx: !hip.context, %a: tensor<4x8xi32>,
                           %b: tensor<16x8xi32>) -> tensor<4x16xi32> {
  %e = tensor.empty() : tensor<8x16xi32>
  %bt = hip.transpose(%ctx) ins(%b : tensor<16x8xi32>)
                            outs(%e : tensor<8x16xi32>)
                            {perm = [1, 0]} : tensor<8x16xi32>
  %o = tensor.empty() : tensor<4x16xi32>
  %r = hip.matmul(%ctx) ins(%a, %bt : tensor<4x8xi32>, tensor<8x16xi32>)
                        outs(%o : tensor<4x16xi32>) : tensor<4x16xi32>
  return %r : tensor<4x16xi32>
}

// -----

// A kernel outlined for rocMLIR keeps its transpose: rocMLIR fuses it.
// CHECK-LABEL: func.func @rocmlir_kernel_kept
// CHECK:         hip.transpose
// CHECK:         hip.matmul
// CHECK-NOT:     transB = 1
func.func @rocmlir_kernel_kept(%ctx: !hip.context, %a: tensor<4x8xf32>,
                               %b: tensor<16x8xf32>) -> tensor<4x16xf32>
    attributes {rock.kernel} {
  %e = tensor.empty() : tensor<8x16xf32>
  %bt = hip.transpose(%ctx) ins(%b : tensor<16x8xf32>)
                            outs(%e : tensor<8x16xf32>)
                            {perm = [1, 0]} : tensor<8x16xf32>
  %o = tensor.empty() : tensor<4x16xf32>
  %r = hip.matmul(%ctx) ins(%a, %bt : tensor<4x8xf32>, tensor<8x16xf32>)
                        outs(%o : tensor<4x16xf32>) : tensor<4x16xf32>
  return %r : tensor<4x16xf32>
}
