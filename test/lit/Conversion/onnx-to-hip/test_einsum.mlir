// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify a binary contraction einsum lowers to hip.matmul.
//
// 1. bhwc,hkc->bhwk  (batch h, contract c)
// 2. bhwc,wkc->bhwk  (batch w, contract c)
// 3. ij,jk->ik       (plain matmul, no transpose)
// 4. bc,d->bcd       (outer product: no contracted index)
// 5. A reordered outer product inserts the unit axes in output order
// 6. Rank 5 stays onnx.Einsum because hip.mul's ABI stops at rank 4
// 7. A single-operand reduction sums the letter out (hip.reduce_sum)
// 8. A permutation, implicit outputs, diagonals and traces
// 9. Matrix-vector and dot products: a matmul with M or N of 1
// 10. Ellipsis axes, also broadcast against a unit axis
// 11. Three operands, contracted left to right
// 12. A letter only one operand has is summed out before the matmul
// 13. f64 needs hip.reduce_sum and stays onnx.Einsum
// ============================================================================

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  func.func @einsum_bhwc_hkc(%A: tensor<2x3x4x5xf16>, %B: tensor<3x6x5xf16>) -> tensor<2x3x4x6xf16> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "bhwc,hkc->bhwk"} : (tensor<2x3x4x5xf16>, tensor<3x6x5xf16>) -> tensor<2x3x4x6xf16>
    return %Y : tensor<2x3x4x6xf16>
  }

  // CHECK-LABEL: func.func @einsum_bhwc_hkc
  // CHECK-NOT: onnx.Einsum
  // CHECK: hip.transpose
  // CHECK: tensor.collapse_shape
  // CHECK: hip.matmul
  // CHECK-SAME: transB = 1
  // CHECK: tensor.expand_shape
  // CHECK: hip.transpose

  func.func @einsum_bhwc_wkc(%A: tensor<2x3x4x5xf16>, %B: tensor<4x6x5xf16>) -> tensor<2x3x4x6xf16> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "bhwc,wkc->bhwk"} : (tensor<2x3x4x5xf16>, tensor<4x6x5xf16>) -> tensor<2x3x4x6xf16>
    return %Y : tensor<2x3x4x6xf16>
  }

  // CHECK-LABEL: func.func @einsum_bhwc_wkc
  // CHECK-NOT: onnx.Einsum
  // CHECK: hip.matmul
  // CHECK-SAME: transB = 1

  func.func @einsum_matmul(%A: tensor<2x3xf32>, %B: tensor<3x4xf32>) -> tensor<2x4xf32> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "ij,jk->ik"} : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
    return %Y : tensor<2x4xf32>
  }

  // CHECK-LABEL: func.func @einsum_matmul
  // CHECK-NOT: onnx.Einsum
  // CHECK-NOT: hip.transpose
  // CHECK: hip.matmul
  // CHECK-NOT: tensor.collapse_shape
  // CHECK-NOT: tensor.expand_shape

  func.func @einsum_outer(%A: tensor<1x3xf16>, %B: tensor<10xf16>) -> tensor<1x3x10xf16> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "bc,d->bcd"} : (tensor<1x3xf16>, tensor<10xf16>) -> tensor<1x3x10xf16>
    return %Y : tensor<1x3x10xf16>
  }

  // CHECK-LABEL: func.func @einsum_outer
  // CHECK: tensor.expand_shape
  // CHECK: tensor<1x3x1xf16>
  // CHECK: tensor.expand_shape
  // CHECK: tensor<1x1x10xf16>
  // CHECK: hip.mul
  // CHECK-NOT: onnx.Einsum
  // CHECK-NOT: hip.matmul

  func.func @einsum_outer_reordered(%A: tensor<10xf16>, %B: tensor<1x3xf16>) -> tensor<3x10x1xf16> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "d,bc->cdb"} : (tensor<10xf16>, tensor<1x3xf16>) -> tensor<3x10x1xf16>
    return %Y : tensor<3x10x1xf16>
  }

  // CHECK-LABEL: func.func @einsum_outer_reordered
  // CHECK: tensor.expand_shape
  // CHECK: tensor<1x10x1xf16>
  // CHECK: hip.transpose
  // CHECK: tensor.expand_shape
  // CHECK: tensor<3x1x1xf16>
  // CHECK: hip.mul
  // CHECK-NOT: onnx.Einsum
  // CHECK-NOT: hip.matmul

  func.func @einsum_outer_f64(%A: tensor<1x3xf64>, %B: tensor<10xf64>) -> tensor<1x3x10xf64> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "bc,d->bcd"} : (tensor<1x3xf64>, tensor<10xf64>) -> tensor<1x3x10xf64>
    return %Y : tensor<1x3x10xf64>
  }

  // CHECK-LABEL: func.func @einsum_outer_f64
  // CHECK: onnx.Einsum
  // CHECK-NOT: hip.mul

  func.func @einsum_outer_rank5(%A: tensor<2x2x2x2x2xf16>, %B: tensor<2xf16>) -> tensor<2x2x2x2x2x2xf16> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "abcde,f->abcdef"} : (tensor<2x2x2x2x2xf16>, tensor<2xf16>) -> tensor<2x2x2x2x2x2xf16>
    return %Y : tensor<2x2x2x2x2x2xf16>
  }

  // CHECK-LABEL: func.func @einsum_outer_rank5
  // CHECK: onnx.Einsum
  // CHECK-NOT: hip.mul

  func.func @einsum_reduce(%A: tensor<2x3xf32>) -> tensor<2xf32> {
    %Y = "onnx.Einsum"(%A) {equation = "ij->i"} : (tensor<2x3xf32>) -> tensor<2xf32>
    return %Y : tensor<2xf32>
  }

  // CHECK-LABEL: func.func @einsum_reduce
  // CHECK-NOT: onnx.Einsum
  // CHECK: hip.reduce_sum
  // CHECK-SAME: tensor<2x3xf32>
  // CHECK-SAME: keepdims = 0
  // CHECK-SAME: tensor<2xf32>
  // CHECK-NOT: hip.matmul

  func.func @einsum_transpose(%A: tensor<2x3xf32>) -> tensor<3x2xf32> {
    %Y = "onnx.Einsum"(%A) {equation = "ij->ji"} : (tensor<2x3xf32>) -> tensor<3x2xf32>
    return %Y : tensor<3x2xf32>
  }

  // CHECK-LABEL: func.func @einsum_transpose
  // CHECK-NOT: onnx.Einsum
  // CHECK: hip.transpose
  // CHECK-SAME: perm = [1, 0]

  // Implicit output: the letters that occur once, in alphabetical order.
  func.func @einsum_implicit_transpose(%A: tensor<2x3xf32>) -> tensor<3x2xf32> {
    %Y = "onnx.Einsum"(%A) {equation = "ba"} : (tensor<2x3xf32>) -> tensor<3x2xf32>
    return %Y : tensor<3x2xf32>
  }

  // CHECK-LABEL: func.func @einsum_implicit_transpose
  // CHECK-NOT: onnx.Einsum
  // CHECK: hip.transpose

  func.func @einsum_implicit_matmul(%A: tensor<2x3xf32>, %B: tensor<3x4xf32>) -> tensor<2x4xf32> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "ij,jk"} : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
    return %Y : tensor<2x4xf32>
  }

  // CHECK-LABEL: func.func @einsum_implicit_matmul
  // CHECK-NOT: onnx.Einsum
  // CHECK: hip.matmul

  // A diagonal: the repeated axes merged and read with a stride of n + 1.
  func.func @einsum_diagonal(%A: tensor<2x4x4xf32>) -> tensor<2x4xf32> {
    %Y = "onnx.Einsum"(%A) {equation = "bii->bi"} : (tensor<2x4x4xf32>) -> tensor<2x4xf32>
    return %Y : tensor<2x4xf32>
  }

  // CHECK-LABEL: func.func @einsum_diagonal
  // CHECK-NOT: onnx.Einsum
  // CHECK-NOT: hip.transpose
  // CHECK: tensor.collapse_shape %{{.*}} {{\[}}[0], [1, 2]] : tensor<2x4x4xf32> into tensor<2x16xf32>
  // CHECK: tensor.extract_slice %{{.*}}[0, 0] [2, 4] [1, 5] : tensor<2x16xf32> to tensor<2x4xf32>

  // A trace: the diagonal, then the sum (implicit output is a scalar).
  func.func @einsum_trace(%A: tensor<3x3xf32>) -> tensor<f32> {
    %Y = "onnx.Einsum"(%A) {equation = "ii"} : (tensor<3x3xf32>) -> tensor<f32>
    return %Y : tensor<f32>
  }

  // CHECK-LABEL: func.func @einsum_trace
  // CHECK-NOT: onnx.Einsum
  // CHECK: tensor.extract_slice %{{.*}}[0] [3] [4] : tensor<9xf32> to tensor<3xf32>
  // CHECK: hip.reduce_sum
  // CHECK-SAME: outs(%{{.*}} : tensor<f32>)

  // The repeated letters are not adjacent: they are moved last first.
  func.func @einsum_diagonal_apart(%A: tensor<4x2x4xf32>) -> tensor<2x4xf32> {
    %Y = "onnx.Einsum"(%A) {equation = "ibi->bi"} : (tensor<4x2x4xf32>) -> tensor<2x4xf32>
    return %Y : tensor<2x4xf32>
  }

  // CHECK-LABEL: func.func @einsum_diagonal_apart
  // CHECK: hip.transpose
  // CHECK-SAME: perm = [1, 0, 2]
  // CHECK: tensor.extract_slice %{{.*}}[0, 0] [2, 4] [1, 5]

  func.func @einsum_matvec(%A: tensor<4x5xf32>, %B: tensor<5xf32>) -> tensor<4xf32> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "ij,j->i"} : (tensor<4x5xf32>, tensor<5xf32>) -> tensor<4xf32>
    return %Y : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @einsum_matvec
  // CHECK-NOT: onnx.Einsum
  // CHECK: tensor.expand_shape %{{.*}} : tensor<5xf32> into tensor<5x1xf32>
  // CHECK: hip.matmul
  // CHECK-SAME: tensor<4x5xf32>, tensor<5x1xf32>
  // CHECK: tensor.collapse_shape %{{.*}} : tensor<4x1xf32> into tensor<4xf32>

  func.func @einsum_vecmat_free_group(%A: tensor<2x8xf32>, %B: tensor<2x8x3x4xf32>) -> tensor<2x3x4xf32> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "bk,bkvw->bvw"} : (tensor<2x8xf32>, tensor<2x8x3x4xf32>) -> tensor<2x3x4xf32>
    return %Y : tensor<2x3x4xf32>
  }

  // CHECK-LABEL: func.func @einsum_vecmat_free_group
  // CHECK-NOT: onnx.Einsum
  // CHECK: hip.matmul
  // CHECK-SAME: tensor<2x1x8xf32>, tensor<2x8x12xf32>
  // CHECK-SAME: tensor<2x1x12xf32>

  func.func @einsum_matvec_k_group(%A: tensor<2x3x4x5xf32>, %B: tensor<2x3x4x5x6xf32>) -> tensor<2x3x6xf32> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "bhkl,bhklv->bhv"} : (tensor<2x3x4x5xf32>, tensor<2x3x4x5x6xf32>) -> tensor<2x3x6xf32>
    return %Y : tensor<2x3x6xf32>
  }

  // CHECK-LABEL: func.func @einsum_matvec_k_group
  // CHECK-NOT: onnx.Einsum
  // CHECK: hip.matmul
  // CHECK-SAME: tensor<2x3x1x20xf32>, tensor<2x3x20x6xf32>
  // CHECK-SAME: tensor<2x3x1x6xf32>

  func.func @einsum_unbatched_vecmat(%A: tensor<8xf32>, %B: tensor<8x6xf32>) -> tensor<6xf32> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "k,kv->v"} : (tensor<8xf32>, tensor<8x6xf32>) -> tensor<6xf32>
    return %Y : tensor<6xf32>
  }

  // CHECK-LABEL: func.func @einsum_unbatched_vecmat
  // CHECK-NOT: onnx.Einsum
  // CHECK: hip.matmul
  // CHECK-SAME: tensor<1x8xf32>, tensor<8x6xf32>
  // CHECK-SAME: tensor<1x6xf32>

  func.func @einsum_dot(%A: tensor<6xf16>, %B: tensor<6xf16>) -> tensor<f16> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "i,i->"} : (tensor<6xf16>, tensor<6xf16>) -> tensor<f16>
    return %Y : tensor<f16>
  }

  // A scalar result is summed out of the 1x1 product, a real rank-0 tensor
  // rather than a view of the 1x1 one.
  // CHECK-LABEL: func.func @einsum_dot
  // CHECK-NOT: onnx.Einsum
  // CHECK: %[[M:.*]] = hip.matmul
  // CHECK-SAME: outs(%{{.*}} : tensor<1x1xf16>)
  // CHECK: hip.reduce_sum(%{{.*}}) ins(%[[M]], %{{.*}} : tensor<1x1xf16>, tensor<2xi64>) outs(%{{.*}} : tensor<f16>)
  // CHECK-NOT: tensor.collapse_shape

  func.func @einsum_ellipsis(%A: tensor<2x3x4x5xf32>, %B: tensor<2x3x5x6xf32>) -> tensor<2x3x4x6xf32> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "...ij,...jk->...ik"} : (tensor<2x3x4x5xf32>, tensor<2x3x5x6xf32>) -> tensor<2x3x4x6xf32>
    return %Y : tensor<2x3x4x6xf32>
  }

  // CHECK-LABEL: func.func @einsum_ellipsis
  // CHECK-NOT: onnx.Einsum
  // CHECK-NOT: hip.transpose
  // CHECK: hip.matmul
  // CHECK-SAME: tensor<2x3x4x5xf32>, tensor<2x3x5x6xf32>
  // CHECK-NOT: hip.transpose

  // The unit ellipsis axis of A broadcasts against B's: it is dropped from A,
  // and the axis comes from B like an N letter.
  func.func @einsum_ellipsis_broadcast(%A: tensor<2x1x4x5xf32>, %B: tensor<2x3x5x6xf32>) -> tensor<2x3x4x6xf32> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "...ij,...jk->...ik"} : (tensor<2x1x4x5xf32>, tensor<2x3x5x6xf32>) -> tensor<2x3x4x6xf32>
    return %Y : tensor<2x3x4x6xf32>
  }

  // CHECK-LABEL: func.func @einsum_ellipsis_broadcast
  // CHECK-NOT: onnx.Einsum
  // CHECK: tensor.collapse_shape %{{.*}} : tensor<2x1x4x5xf32> into tensor<2x4x5xf32>
  // CHECK: hip.matmul
  // CHECK-SAME: tensor<2x4x5xf32>, tensor<2x5x18xf32>
  // CHECK: hip.transpose
  // CHECK-SAME: tensor<2x3x4x6xf32>

  func.func @einsum_three(%A: tensor<2x3xf32>, %B: tensor<3x4xf32>, %C: tensor<4x5xf32>) -> tensor<2x5xf32> {
    %Y = "onnx.Einsum"(%A, %B, %C) {equation = "ij,jk,kl->il"} : (tensor<2x3xf32>, tensor<3x4xf32>, tensor<4x5xf32>) -> tensor<2x5xf32>
    return %Y : tensor<2x5xf32>
  }

  // CHECK-LABEL: func.func @einsum_three
  // CHECK-NOT: onnx.Einsum
  // CHECK: hip.matmul
  // CHECK-SAME: outs(%{{.*}} : tensor<2x4xf32>)
  // CHECK: hip.matmul
  // CHECK-SAME: outs(%{{.*}} : tensor<2x5xf32>)

  func.func @einsum_sum_then_matmul(%A: tensor<2x3x7xf32>, %B: tensor<3x4xf32>) -> tensor<2x4xf32> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "ijk,jl->il"} : (tensor<2x3x7xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
    return %Y : tensor<2x4xf32>
  }

  // CHECK-LABEL: func.func @einsum_sum_then_matmul
  // CHECK-NOT: onnx.Einsum
  // CHECK: hip.reduce_sum
  // CHECK-SAME: outs(%{{.*}} : tensor<2x3xf32>)
  // CHECK: hip.matmul

  func.func @einsum_reduce_f64(%A: tensor<2x3xf64>) -> tensor<2xf64> {
    %Y = "onnx.Einsum"(%A) {equation = "ij->i"} : (tensor<2x3xf64>) -> tensor<2xf64>
    return %Y : tensor<2xf64>
  }

  // CHECK-LABEL: func.func @einsum_reduce_f64
  // CHECK: onnx.Einsum
  // CHECK-NOT: hip.reduce_sum

  // Summed letters that are not next to each other: one hip.reduce_sum per
  // run of adjacent axes, the last run first.
  func.func @einsum_reduce_apart(%A: tensor<2x3x4xf32>) -> tensor<3xf32> {
    %Y = "onnx.Einsum"(%A) {equation = "abc->b"} : (tensor<2x3x4xf32>) -> tensor<3xf32>
    return %Y : tensor<3xf32>
  }

  // CHECK-LABEL: func.func @einsum_reduce_apart
  // CHECK-NOT: onnx.Einsum
  // CHECK: %[[S:.*]] = hip.reduce_sum(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<2x3x4xf32>, tensor<1xi64>) outs(%{{.*}} : tensor<2x3xf32>)
  // CHECK-SAME: reduced_axes = array<i64: 2>
  // CHECK: hip.reduce_sum(%{{.*}}) ins(%[[S]], %{{.*}} : tensor<2x3xf32>, tensor<1xi64>) outs(%{{.*}} : tensor<3xf32>)
  // CHECK-SAME: reduced_axes = array<i64: 0>

  // The diagonal of an operand whose ellipsis axis has extent 1 and
  // broadcasts against the other operand: taken with the operand's own
  // extents.
  func.func @einsum_diagonal_broadcast(%A: tensor<1x3x3xf32>, %B: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "...ii,...i->...i"} : (tensor<1x3x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
    return %Y : tensor<2x3xf32>
  }

  // CHECK-LABEL: func.func @einsum_diagonal_broadcast
  // CHECK-NOT: onnx.Einsum
  // CHECK: tensor.collapse_shape %{{.*}} {{\[}}[0], [1, 2]] : tensor<1x3x3xf32> into tensor<1x9xf32>
  // CHECK: tensor.extract_slice %{{.*}}[0, 0] [1, 3] [1, 4] : tensor<1x9xf32> to tensor<1x3xf32>
  // CHECK: return %{{.*}} : tensor<2x3xf32>
}
