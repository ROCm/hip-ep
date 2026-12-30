// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify onnx.Einsum lowers when some extents are only known at run time.
//
// 1. A run-time batch: its size is read with tensor.dim, and the product
//    with a static extent with arith.muli
// 2. An operand axis takes the static extent another operand gives its
//    letter (tensor.cast); letters dynamic everywhere are read at run time
// 3. A static result type gives the extents the operands leave open
// 4. A result type more dynamic than the operands gets a tensor.cast back
// 5. Outer product, reduction and permutation with run-time extents
// 6. A unit axis broadcasts against a run-time extent, unless the result
//    type says 1 for that letter: then the op stays onnx.Einsum. A result
//    extent of 1 is taken when no operand declares the letter as 1
// 7. A diagonal next to a run-time axis; a diagonal whose own extent is
//    only known at run time stays onnx.Einsum
// 8. Three operands and a dot product
// 9. Static extents that disagree stay onnx.Einsum
// 10. A dynamic axis is compared with its letter's extent before it is
//     used (hip.check_extent): the static extent it is cast to, or the
//     extent read from the first operand that has the letter. The axis a
//     letter's extent is read from has no check
// ============================================================================

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  func.func @dynamic_batch(%A: tensor<?x14x14x64xf16>, %B: tensor<14x27x64xf16>) -> tensor<?x14x14x27xf16> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "bhwc,hkc->bhwk"} : (tensor<?x14x14x64xf16>, tensor<14x27x64xf16>) -> tensor<?x14x14x27xf16>
    return %Y : tensor<?x14x14x27xf16>
  }

  // CHECK-LABEL: func.func @dynamic_batch
  // CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<?x14x14x64xf16>, %[[B:.*]]: tensor<14x27x64xf16>
  // CHECK-NOT: onnx.Einsum
  // CHECK: %[[BATCH:.*]] = tensor.dim %[[A]], %{{.*}} : tensor<?x14x14x64xf16>
  // Only A has a dynamic axis, and the batch is read from it.
  // CHECK-NOT: hip.check_extent
  // CHECK: %[[T:.*]] = hip.transpose(%[[CTX]]) ins(%[[A]] : tensor<?x14x14x64xf16>)
  // CHECK-SAME: perm = [1, 0, 2, 3]
  // CHECK: %[[MK:.*]] = tensor.collapse_shape %[[T]] {{\[}}[0], [1, 2], [3]] : tensor<14x?x14x64xf16> into tensor<14x?x64xf16>
  // CHECK: %[[ROWS:.*]] = arith.muli %[[BATCH]], %{{.*}} : index
  // CHECK: %[[INIT:.*]] = tensor.empty(%[[ROWS]]) : tensor<14x?x27xf16>
  // CHECK: %[[MM:.*]] = hip.matmul(%[[CTX]]) ins(%[[MK]], %[[B]] : tensor<14x?x64xf16>, tensor<14x27x64xf16>) outs(%[[INIT]] : tensor<14x?x27xf16>)
  // CHECK-SAME: transB = 1
  // CHECK: %[[E:.*]] = tensor.expand_shape %[[MM]] {{\[}}[0], [1, 2], [3]] output_shape [14, %[[BATCH]], 14, 27] : tensor<14x?x27xf16> into tensor<14x?x14x27xf16>
  // CHECK: %[[R:.*]] = hip.transpose(%[[CTX]]) ins(%[[E]] : tensor<14x?x14x27xf16>)
  // CHECK-SAME: perm = [1, 0, 2, 3]
  // CHECK: return %[[R]] : tensor<?x14x14x27xf16>

  func.func @dynamic_batch_second_axis(%A: tensor<?x14x14x64xf16>, %B: tensor<14x27x64xf16>) -> tensor<?x14x14x27xf16> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "bhwc,wkc->bhwk"} : (tensor<?x14x14x64xf16>, tensor<14x27x64xf16>) -> tensor<?x14x14x27xf16>
    return %Y : tensor<?x14x14x27xf16>
  }

  // CHECK-LABEL: func.func @dynamic_batch_second_axis
  // CHECK-NOT: onnx.Einsum
  // CHECK: hip.transpose
  // CHECK-SAME: perm = [2, 0, 1, 3]
  // CHECK: hip.matmul
  // CHECK-SAME: transB = 1
  // CHECK: hip.transpose
  // CHECK-SAME: perm = [1, 2, 0, 3]

  func.func @extent_from_other_operand(%A: tensor<?x?x?x?xf16>, %B: tensor<?x?x64xf16>) -> tensor<?x?x?x?xf16> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "bhwc,hkc->bhwk"} : (tensor<?x?x?x?xf16>, tensor<?x?x64xf16>) -> tensor<?x?x?x?xf16>
    return %Y : tensor<?x?x?x?xf16>
  }

  // `c` is static on B, so A is cast to it once its extent is checked. `h` is
  // read from A, and B's is compared with it; b, w and k are read.
  // CHECK-LABEL: func.func @extent_from_other_operand
  // CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<?x?x?x?xf16>, %[[B:.*]]: tensor<?x?x64xf16>
  // CHECK-NOT: onnx.Einsum
  // CHECK: %[[C:.*]] = tensor.dim %[[A]], %c3 :
  // CHECK: hip.check_extent(%[[C]], %c64)
  // CHECK: %[[AC:.*]] = tensor.cast %[[A]] : tensor<?x?x?x?xf16> to tensor<?x?x?x64xf16>
  // CHECK: %[[BH:.*]] = tensor.dim %[[B]], %c0 :
  // CHECK: %[[H:.*]] = tensor.dim %[[A]], %c1 :
  // CHECK: hip.check_extent(%[[BH]], %[[H]])
  // CHECK-DAG: %[[BATCH:.*]] = tensor.dim %[[A]], %c0 :
  // CHECK-DAG: %[[W:.*]] = tensor.dim %[[A]], %c2 :
  // CHECK: hip.transpose(%[[CTX]]) ins(%[[AC]] : tensor<?x?x?x64xf16>)
  // CHECK: tensor.collapse_shape %{{.*}} {{\[}}[0], [1, 2], [3]] : tensor<?x?x?x64xf16> into tensor<?x?x64xf16>
  // CHECK: %[[ROWS:.*]] = arith.muli %[[BATCH]], %[[W]] : index
  // CHECK: %[[K:.*]] = tensor.dim %[[B]], %c1 :
  // CHECK: tensor.empty(%[[H]], %[[ROWS]], %[[K]]) : tensor<?x?x?xf16>
  // CHECK: hip.matmul
  // CHECK-SAME: transB = 1
  // CHECK: tensor.expand_shape %{{.*}} {{\[}}[0], [1, 2], [3]] output_shape [%[[H]], %[[BATCH]], %[[W]], %[[K]]]
  // CHECK: tensor.empty(%[[BATCH]], %[[H]], %[[W]], %[[K]]) : tensor<?x?x?x?xf16>
  // CHECK: hip.transpose

  func.func @extent_from_result(%A: tensor<?x?xf32>, %B: tensor<?x?xf32>) -> tensor<4x6xf32> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "ij,jk->ik"} : (tensor<?x?xf32>, tensor<?x?xf32>) -> tensor<4x6xf32>
    return %Y : tensor<4x6xf32>
  }

  // i and k come from the result type and j from A; each is checked.
  // CHECK-LABEL: func.func @extent_from_result
  // CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<?x?xf32>, %[[B:.*]]: tensor<?x?xf32>
  // CHECK-NOT: onnx.Einsum
  // CHECK: %[[AI:.*]] = tensor.dim %[[A]], %c0 :
  // CHECK: hip.check_extent(%[[AI]], %c4)
  // CHECK: %[[AC:.*]] = tensor.cast %[[A]] : tensor<?x?xf32> to tensor<4x?xf32>
  // CHECK: %[[BJ:.*]] = tensor.dim %[[B]], %c0 :
  // CHECK: %[[AJ:.*]] = tensor.dim %[[A]], %c1 :
  // CHECK: hip.check_extent(%[[BJ]], %[[AJ]])
  // CHECK: %[[BK:.*]] = tensor.dim %[[B]], %c1 :
  // CHECK: hip.check_extent(%[[BK]], %c6)
  // CHECK: %[[BC:.*]] = tensor.cast %[[B]] : tensor<?x?xf32> to tensor<?x6xf32>
  // CHECK: %[[INIT:.*]] = tensor.empty() : tensor<4x6xf32>
  // CHECK: hip.matmul(%{{.*}}) ins(%[[AC]], %[[BC]] : tensor<4x?xf32>, tensor<?x6xf32>) outs(%[[INIT]] : tensor<4x6xf32>)

  func.func @result_more_dynamic(%A: tensor<4x5xf32>, %B: tensor<5x6xf32>) -> tensor<?x?xf32> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "ij,jk->ik"} : (tensor<4x5xf32>, tensor<5x6xf32>) -> tensor<?x?xf32>
    return %Y : tensor<?x?xf32>
  }

  // CHECK-LABEL: func.func @result_more_dynamic
  // CHECK-NOT: onnx.Einsum
  // CHECK: %[[MM:.*]] = hip.matmul
  // CHECK-SAME: : tensor<4x6xf32>
  // CHECK: %[[R:.*]] = tensor.cast %[[MM]] : tensor<4x6xf32> to tensor<?x?xf32>
  // CHECK: return %[[R]]

  func.func @dynamic_outer(%A: tensor<?xf32>, %B: tensor<?xf32>) -> tensor<?x?xf32> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "i,j->ij"} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?x?xf32>
    return %Y : tensor<?x?xf32>
  }

  // CHECK-LABEL: func.func @dynamic_outer
  // CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<?xf32>, %[[B:.*]]: tensor<?xf32>
  // CHECK-NOT: onnx.Einsum
  // CHECK: %[[I:.*]] = tensor.dim %[[A]]
  // CHECK: %[[AE:.*]] = tensor.expand_shape %[[A]] {{\[}}[0, 1]] output_shape [%[[I]], 1] : tensor<?xf32> into tensor<?x1xf32>
  // CHECK: %[[J:.*]] = tensor.dim %[[B]]
  // CHECK: %[[BE:.*]] = tensor.expand_shape %[[B]] {{\[}}[0, 1]] output_shape [1, %[[J]]] : tensor<?xf32> into tensor<1x?xf32>
  // CHECK: %[[INIT:.*]] = tensor.empty(%[[I]], %[[J]]) : tensor<?x?xf32>
  // CHECK: hip.mul(%[[CTX]]) ins(%[[AE]], %[[BE]] : tensor<?x1xf32>, tensor<1x?xf32>) outs(%[[INIT]] : tensor<?x?xf32>)

  func.func @dynamic_reduce(%A: tensor<?x5x?xf32>) -> tensor<?xf32> {
    %Y = "onnx.Einsum"(%A) {equation = "ijk->k"} : (tensor<?x5x?xf32>) -> tensor<?xf32>
    return %Y : tensor<?xf32>
  }

  // CHECK-LABEL: func.func @dynamic_reduce
  // CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<?x5x?xf32>
  // CHECK-NOT: onnx.Einsum
  // CHECK: %[[K:.*]] = tensor.dim %[[A]], %c2 :
  // CHECK: %[[INIT:.*]] = tensor.empty(%[[K]]) : tensor<?xf32>
  // CHECK: hip.reduce_sum(%[[CTX]]) ins(%[[A]], %{{.*}} : tensor<?x5x?xf32>, tensor<2xi64>) outs(%[[INIT]] : tensor<?xf32>)
  // CHECK-SAME: reduced_axes = array<i64: 0, 1>

  func.func @dynamic_permute(%A: tensor<?x5x?xf32>) -> tensor<?x?x5xf32> {
    %Y = "onnx.Einsum"(%A) {equation = "ijk->kij"} : (tensor<?x5x?xf32>) -> tensor<?x?x5xf32>
    return %Y : tensor<?x?x5xf32>
  }

  // CHECK-LABEL: func.func @dynamic_permute
  // CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<?x5x?xf32>
  // CHECK-NOT: onnx.Einsum
  // CHECK-DAG: %[[K:.*]] = tensor.dim %[[A]], %c2 :
  // CHECK-DAG: %[[I:.*]] = tensor.dim %[[A]], %c0 :
  // CHECK: %[[INIT:.*]] = tensor.empty(%[[K]], %[[I]]) : tensor<?x?x5xf32>
  // CHECK: hip.transpose(%[[CTX]]) ins(%[[A]] : tensor<?x5x?xf32>) outs(%[[INIT]] : tensor<?x?x5xf32>)
  // CHECK-SAME: perm = [2, 0, 1]

  func.func @unit_axis_broadcast(%A: tensor<1x4x5xf32>, %B: tensor<?x5x6xf32>) -> tensor<?x4x6xf32> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "bij,bjk->bik"} : (tensor<1x4x5xf32>, tensor<?x5x6xf32>) -> tensor<?x4x6xf32>
    return %Y : tensor<?x4x6xf32>
  }

  // A's unit `b` axis is dropped, so `b` joins the matmul columns.
  // CHECK-LABEL: func.func @unit_axis_broadcast
  // CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<1x4x5xf32>, %[[B:.*]]: tensor<?x5x6xf32>
  // CHECK-NOT: onnx.Einsum
  // CHECK-NOT: hip.check_extent
  // CHECK: %[[A2:.*]] = tensor.collapse_shape %[[A]] {{\[}}[0, 1], [2]] : tensor<1x4x5xf32> into tensor<4x5xf32>
  // CHECK: %[[BATCH:.*]] = tensor.dim %[[B]], %c0 :
  // CHECK: hip.transpose(%[[CTX]]) ins(%[[B]] : tensor<?x5x6xf32>)
  // CHECK-SAME: perm = [1, 0, 2]
  // CHECK: %[[B2:.*]] = tensor.collapse_shape %{{.*}} {{\[}}[0], [1, 2]] : tensor<5x?x6xf32> into tensor<5x?xf32>
  // CHECK: %[[COLS:.*]] = arith.muli %[[BATCH]], %{{.*}} : index
  // CHECK: %[[INIT:.*]] = tensor.empty(%[[COLS]]) : tensor<4x?xf32>
  // CHECK: %[[MM:.*]] = hip.matmul(%[[CTX]]) ins(%[[A2]], %[[B2]] : tensor<4x5xf32>, tensor<5x?xf32>) outs(%[[INIT]] : tensor<4x?xf32>)
  // CHECK: tensor.expand_shape %[[MM]] {{\[}}[0], [1, 2]] output_shape [4, %[[BATCH]], 6] : tensor<4x?xf32> into tensor<4x?x6xf32>
  // CHECK: hip.transpose
  // CHECK-SAME: perm = [1, 0, 2]

  func.func @unit_axis_copied_to_result(%A: tensor<1x4x5xf32>, %B: tensor<?x5x6xf32>) -> tensor<1x4x6xf32> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "bij,bjk->bik"} : (tensor<1x4x5xf32>, tensor<?x5x6xf32>) -> tensor<1x4x6xf32>
    return %Y : tensor<1x4x6xf32>
  }

  // The result's 1 for `b` can be A's broadcast axis copied over, while B
  // has another extent at run time, so B is not cast to it.
  // CHECK-LABEL: func.func @unit_axis_copied_to_result
  // CHECK-NOT: tensor.cast
  // CHECK: onnx.Einsum

  func.func @unit_result_extent(%A: tensor<?x4x5xf32>, %B: tensor<?x5x6xf32>) -> tensor<1x4x6xf32> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "bij,bjk->bik"} : (tensor<?x4x5xf32>, tensor<?x5x6xf32>) -> tensor<1x4x6xf32>
    return %Y : tensor<1x4x6xf32>
  }

  // No operand declares `b` as 1, so the result's 1 is its extent.
  // CHECK-LABEL: func.func @unit_result_extent
  // CHECK-NOT: onnx.Einsum
  // CHECK: hip.check_extent(%{{.*}}, %c1)
  // CHECK: tensor.cast %{{.*}} : tensor<?x4x5xf32> to tensor<1x4x5xf32>
  // CHECK: hip.check_extent(%{{.*}}, %c1)
  // CHECK: tensor.cast %{{.*}} : tensor<?x5x6xf32> to tensor<1x5x6xf32>
  // CHECK: hip.matmul

  func.func @diagonal_next_to_dynamic_axis(%A: tensor<?x3x3xf32>) -> tensor<?x3xf32> {
    %Y = "onnx.Einsum"(%A) {equation = "bii->bi"} : (tensor<?x3x3xf32>) -> tensor<?x3xf32>
    return %Y : tensor<?x3xf32>
  }

  // CHECK-LABEL: func.func @diagonal_next_to_dynamic_axis
  // CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<?x3x3xf32>
  // CHECK-NOT: onnx.Einsum
  // CHECK: %[[BATCH:.*]] = tensor.dim %[[A]], %c0 :
  // CHECK: %[[M:.*]] = tensor.collapse_shape %[[A]] {{\[}}[0], [1, 2]] : tensor<?x3x3xf32> into tensor<?x9xf32>
  // CHECK: tensor.extract_slice %[[M]][0, 0] [%[[BATCH]], 3] [1, 4] : tensor<?x9xf32> to tensor<?x3xf32>

  func.func @diagonal_dynamic_extent(%A: tensor<?x?xf32>) -> tensor<?xf32> {
    %Y = "onnx.Einsum"(%A) {equation = "ii->i"} : (tensor<?x?xf32>) -> tensor<?xf32>
    return %Y : tensor<?xf32>
  }

  // The slice stride is the extent plus one, which has to be a constant.
  // CHECK-LABEL: func.func @diagonal_dynamic_extent
  // CHECK: onnx.Einsum

  func.func @three_operands(%A: tensor<?x4xf32>, %B: tensor<4x?xf32>, %C: tensor<?x6xf32>) -> tensor<?x6xf32> {
    %Y = "onnx.Einsum"(%A, %B, %C) {equation = "ij,jk,kl->il"} : (tensor<?x4xf32>, tensor<4x?xf32>, tensor<?x6xf32>) -> tensor<?x6xf32>
    return %Y : tensor<?x6xf32>
  }

  // CHECK-LABEL: func.func @three_operands
  // CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<?x4xf32>, %[[B:.*]]: tensor<4x?xf32>, %[[C:.*]]: tensor<?x6xf32>
  // CHECK-NOT: onnx.Einsum
  // `k` is read from B, and C's is compared with it.
  // CHECK: %[[CK:.*]] = tensor.dim %[[C]], %c0 :
  // CHECK: %[[K:.*]] = tensor.dim %[[B]], %c1 :
  // CHECK: hip.check_extent(%[[CK]], %[[K]])
  // CHECK: %[[I:.*]] = tensor.dim %[[A]], %c0 :
  // CHECK: %[[INIT0:.*]] = tensor.empty(%[[I]], %[[K]]) : tensor<?x?xf32>
  // CHECK: %[[AB:.*]] = hip.matmul(%[[CTX]]) ins(%[[A]], %[[B]] : tensor<?x4xf32>, tensor<4x?xf32>) outs(%[[INIT0]] : tensor<?x?xf32>)
  // CHECK: %[[INIT1:.*]] = tensor.empty(%[[I]]) : tensor<?x6xf32>
  // CHECK: hip.matmul(%[[CTX]]) ins(%[[AB]], %[[C]] : tensor<?x?xf32>, tensor<?x6xf32>) outs(%[[INIT1]] : tensor<?x6xf32>)

  func.func @dynamic_dot(%A: tensor<?xf32>, %B: tensor<?xf32>) -> tensor<f32> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "i,i->"} : (tensor<?xf32>, tensor<?xf32>) -> tensor<f32>
    return %Y : tensor<f32>
  }

  // CHECK-LABEL: func.func @dynamic_dot
  // CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<?xf32>, %[[B:.*]]: tensor<?xf32>
  // CHECK-NOT: onnx.Einsum
  // CHECK: %[[BI:.*]] = tensor.dim %[[B]]
  // CHECK: %[[I:.*]] = tensor.dim %[[A]]
  // CHECK: hip.check_extent(%[[BI]], %[[I]])
  // CHECK: %[[ROW:.*]] = tensor.expand_shape %[[A]] {{\[}}[0, 1]] output_shape [1, %[[I]]] : tensor<?xf32> into tensor<1x?xf32>
  // CHECK: %[[COL:.*]] = tensor.expand_shape %[[B]] {{\[}}[0, 1]] output_shape [%[[I]], 1] : tensor<?xf32> into tensor<?x1xf32>
  // CHECK: %[[MM:.*]] = hip.matmul(%[[CTX]]) ins(%[[ROW]], %[[COL]] : tensor<1x?xf32>, tensor<?x1xf32>)
  // CHECK: hip.reduce_sum(%[[CTX]]) ins(%[[MM]],

  func.func @static_extents_disagree(%A: tensor<?x5xf32>, %B: tensor<4x6xf32>) -> tensor<?x6xf32> {
    %Y = "onnx.Einsum"(%A, %B) {equation = "ij,jk->ik"} : (tensor<?x5xf32>, tensor<4x6xf32>) -> tensor<?x6xf32>
    return %Y : tensor<?x6xf32>
  }

  // CHECK-LABEL: func.func @static_extents_disagree
  // CHECK: onnx.Einsum
}
