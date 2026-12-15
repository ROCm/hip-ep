// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --canonicalize --verify-each -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --canonicalize --verify-each -o %t.again
// RUN: diff %t %t.again

// A hip.gather_elements whose indices are one index vector along the gather
// axis, broadcast over the other axes by a hip.expand, becomes a hip.gather
// with that vector (lib/Dialect/Hip/IR/HipGatherElementsCanonicalize.cpp). Each
// KEEP case below differs from a rewritten one in the single fact that makes
// the indices more than one vector, or that leaves the rewrite unproven.

// The vector lies along axis 1 of a rank-3 tensor.
// CHECK-LABEL: func.func @vector_along_middle_axis
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<4x32x256xf16>, %[[IDX:[^:, ]+]]: tensor<1x8x1xi64>, %{{[^:, ]+}}: tensor<3xi64>)
// CHECK-NOT: hip.expand
// CHECK-NOT: hip.gather_elements
// CHECK-DAG: %[[V:.*]] = tensor.collapse_shape %[[IDX]] {{\[\[}}0, 1, 2]] : tensor<1x8x1xi64> into tensor<8xi64>
// CHECK-DAG: %[[E:.*]] = tensor.empty() : tensor<4x8x256xf16>
// CHECK: %[[Y:.*]] = hip.gather(%[[CTX]]) ins(%[[X]], %[[V]] : tensor<4x32x256xf16>, tensor<8xi64>) outs(%[[E]] : tensor<4x8x256xf16>) {axis = 1 : i64} : tensor<4x8x256xf16>
// CHECK: return %[[Y]]
func.func @vector_along_middle_axis(%ctx: !hip.context, %x: tensor<4x32x256xf16>,
    %idx: tensor<1x8x1xi64>, %shape: tensor<3xi64>) -> tensor<4x8x256xf16> {
  %e0 = tensor.empty() : tensor<4x8x256xi64>
  %i = hip.expand(%ctx) ins(%idx, %shape : tensor<1x8x1xi64>, tensor<3xi64>)
      outs(%e0 : tensor<4x8x256xi64>) : tensor<4x8x256xi64>
  %e1 = tensor.empty() : tensor<4x8x256xf16>
  %y = hip.gather_elements(%ctx) ins(%x, %i : tensor<4x32x256xf16>, tensor<4x8x256xi64>)
      outs(%e1 : tensor<4x8x256xf16>) {axis = 1 : i64} : tensor<4x8x256xf16>
  return %y : tensor<4x8x256xf16>
}

// A rank-1 vector broadcast along the leading axis, i32 indices, a negative
// axis: the vector is the Gather index as it is, and the axis is normalized.
// CHECK-LABEL: func.func @rank1_vector_last_axis
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<4x32xf32>, %[[IDX:[^:, ]+]]: tensor<8xi32>, %{{[^:, ]+}}: tensor<2xi64>)
// CHECK-NOT: hip.gather_elements
// CHECK-NOT: tensor.collapse_shape
// CHECK: hip.gather(%[[CTX]]) ins(%[[X]], %[[IDX]] : tensor<4x32xf32>, tensor<8xi32>) outs(%{{.*}} : tensor<4x8xf32>) {axis = 1 : i64} : tensor<4x8xf32>
func.func @rank1_vector_last_axis(%ctx: !hip.context, %x: tensor<4x32xf32>,
    %idx: tensor<8xi32>, %shape: tensor<2xi64>) -> tensor<4x8xf32> {
  %e0 = tensor.empty() : tensor<4x8xi32>
  %i = hip.expand(%ctx) ins(%idx, %shape : tensor<8xi32>, tensor<2xi64>)
      outs(%e0 : tensor<4x8xi32>) : tensor<4x8xi32>
  %e1 = tensor.empty() : tensor<4x8xf32>
  %y = hip.gather_elements(%ctx) ins(%x, %i : tensor<4x32xf32>, tensor<4x8xi32>)
      outs(%e1 : tensor<4x8xf32>) {axis = -1 : i64} : tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// The broadcast indices have another reader: the hip.expand stays for it, and
// the gather no longer reads it.
// CHECK-LABEL: func.func @indices_have_another_reader
// CHECK: %[[I:.*]] = hip.expand
// CHECK-NOT: hip.gather_elements
// CHECK: %[[Y:.*]] = hip.gather(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<16x4xf32>, tensor<5xi64>) outs(%{{.*}} : tensor<5x4xf32>) : tensor<5x4xf32>
// CHECK: return %[[Y]], %[[I]]
func.func @indices_have_another_reader(%ctx: !hip.context, %x: tensor<16x4xf32>,
    %idx: tensor<5x1xi64>, %shape: tensor<2xi64>)
    -> (tensor<5x4xf32>, tensor<5x4xi64>) {
  %e0 = tensor.empty() : tensor<5x4xi64>
  %i = hip.expand(%ctx) ins(%idx, %shape : tensor<5x1xi64>, tensor<2xi64>)
      outs(%e0 : tensor<5x4xi64>) : tensor<5x4xi64>
  %e1 = tensor.empty() : tensor<5x4xf32>
  %y = hip.gather_elements(%ctx) ins(%x, %i : tensor<16x4xf32>, tensor<5x4xi64>)
      outs(%e1 : tensor<5x4xf32>) : tensor<5x4xf32>
  return %y, %i : tensor<5x4xf32>, tensor<5x4xi64>
}

// KEEP: the indices differ from row to row of axis 0, which is not the gather
// axis.
// CHECK-LABEL: func.func @indices_vary_along_another_axis
// CHECK: hip.expand
// CHECK: hip.gather_elements
func.func @indices_vary_along_another_axis(%ctx: !hip.context,
    %x: tensor<4x32x256xf16>, %idx: tensor<4x8x1xi64>, %shape: tensor<3xi64>)
    -> tensor<4x8x256xf16> {
  %e0 = tensor.empty() : tensor<4x8x256xi64>
  %i = hip.expand(%ctx) ins(%idx, %shape : tensor<4x8x1xi64>, tensor<3xi64>)
      outs(%e0 : tensor<4x8x256xi64>) : tensor<4x8x256xi64>
  %e1 = tensor.empty() : tensor<4x8x256xf16>
  %y = hip.gather_elements(%ctx) ins(%x, %i : tensor<4x32x256xf16>, tensor<4x8x256xi64>)
      outs(%e1 : tensor<4x8x256xf16>) {axis = 1 : i64} : tensor<4x8x256xf16>
  return %y : tensor<4x8x256xf16>
}

// KEEP: the vector lies along axis 2, and the gather is along axis 1.
// CHECK-LABEL: func.func @vector_along_another_axis
// CHECK: hip.expand
// CHECK: hip.gather_elements
func.func @vector_along_another_axis(%ctx: !hip.context,
    %x: tensor<4x32x256xf16>, %idx: tensor<1x1x256xi64>, %shape: tensor<3xi64>)
    -> tensor<4x8x256xf16> {
  %e0 = tensor.empty() : tensor<4x8x256xi64>
  %i = hip.expand(%ctx) ins(%idx, %shape : tensor<1x1x256xi64>, tensor<3xi64>)
      outs(%e0 : tensor<4x8x256xi64>) : tensor<4x8x256xi64>
  %e1 = tensor.empty() : tensor<4x8x256xf16>
  %y = hip.gather_elements(%ctx) ins(%x, %i : tensor<4x32x256xf16>, tensor<4x8x256xi64>)
      outs(%e1 : tensor<4x8x256xf16>) {axis = 1 : i64} : tensor<4x8x256xf16>
  return %y : tensor<4x8x256xf16>
}

// KEEP: one index is broadcast along the gather axis as well, so there is no
// vector of 8 indices to hand to a Gather.
// CHECK-LABEL: func.func @single_index_broadcast_along_axis
// CHECK: hip.expand
// CHECK: hip.gather_elements
func.func @single_index_broadcast_along_axis(%ctx: !hip.context,
    %x: tensor<4x32x256xf16>, %idx: tensor<1x1x1xi64>, %shape: tensor<3xi64>)
    -> tensor<4x8x256xf16> {
  %e0 = tensor.empty() : tensor<4x8x256xi64>
  %i = hip.expand(%ctx) ins(%idx, %shape : tensor<1x1x1xi64>, tensor<3xi64>)
      outs(%e0 : tensor<4x8x256xi64>) : tensor<4x8x256xi64>
  %e1 = tensor.empty() : tensor<4x8x256xf16>
  %y = hip.gather_elements(%ctx) ins(%x, %i : tensor<4x32x256xf16>, tensor<4x8x256xi64>)
      outs(%e1 : tensor<4x8x256xf16>) {axis = 1 : i64} : tensor<4x8x256xf16>
  return %y : tensor<4x8x256xf16>
}

// KEEP: the indices cover 128 of the 256 columns of the data. GatherElements
// reads those; a Gather would return all 256.
// CHECK-LABEL: func.func @indices_do_not_span_data
// CHECK: hip.expand
// CHECK: hip.gather_elements
func.func @indices_do_not_span_data(%ctx: !hip.context,
    %x: tensor<4x32x256xf16>, %idx: tensor<1x8x1xi64>, %shape: tensor<3xi64>)
    -> tensor<4x8x128xf16> {
  %e0 = tensor.empty() : tensor<4x8x128xi64>
  %i = hip.expand(%ctx) ins(%idx, %shape : tensor<1x8x1xi64>, tensor<3xi64>)
      outs(%e0 : tensor<4x8x128xi64>) : tensor<4x8x128xi64>
  %e1 = tensor.empty() : tensor<4x8x128xf16>
  %y = hip.gather_elements(%ctx) ins(%x, %i : tensor<4x32x256xf16>, tensor<4x8x128xi64>)
      outs(%e1 : tensor<4x8x128xf16>) {axis = 1 : i64} : tensor<4x8x128xf16>
  return %y : tensor<4x8x128xf16>
}

// KEEP: the batch extent is known only at run time.
// CHECK-LABEL: func.func @dynamic_extent
// CHECK: hip.expand
// CHECK: hip.gather_elements
func.func @dynamic_extent(%ctx: !hip.context, %x: tensor<?x32x256xf16>,
    %idx: tensor<1x8x1xi64>, %shape: tensor<3xi64>, %n: index)
    -> tensor<?x8x256xf16> {
  %e0 = tensor.empty(%n) : tensor<?x8x256xi64>
  %i = hip.expand(%ctx) ins(%idx, %shape : tensor<1x8x1xi64>, tensor<3xi64>)
      outs(%e0 : tensor<?x8x256xi64>) : tensor<?x8x256xi64>
  %e1 = tensor.empty(%n) : tensor<?x8x256xf16>
  %y = hip.gather_elements(%ctx) ins(%x, %i : tensor<?x32x256xf16>, tensor<?x8x256xi64>)
      outs(%e1 : tensor<?x8x256xf16>) {axis = 1 : i64} : tensor<?x8x256xf16>
  return %y : tensor<?x8x256xf16>
}

// KEEP: the indices are not a broadcast.
// CHECK-LABEL: func.func @indices_from_argument
// CHECK: hip.gather_elements
func.func @indices_from_argument(%ctx: !hip.context, %x: tensor<4x32x256xf16>,
    %i: tensor<4x8x256xi64>) -> tensor<4x8x256xf16> {
  %e1 = tensor.empty() : tensor<4x8x256xf16>
  %y = hip.gather_elements(%ctx) ins(%x, %i : tensor<4x32x256xf16>, tensor<4x8x256xi64>)
      outs(%e1 : tensor<4x8x256xf16>) {axis = 1 : i64} : tensor<4x8x256xf16>
  return %y : tensor<4x8x256xf16>
}
