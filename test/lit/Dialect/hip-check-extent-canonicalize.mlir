// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --canonicalize %s | FileCheck %s

// hip.check_extent is removed only when it cannot fail.

// An extent that is still read at run time keeps its check, and the check
// keeps the tensor.dim it reads.
// CHECK-LABEL: func.func @runtime_extent(
// CHECK-SAME: %[[X:.*]]: tensor<?x4xf32>
// CHECK: %[[C3:.*]] = arith.constant 3 : index
// CHECK: %[[N:.*]] = tensor.dim %[[X]], %{{.*}} : tensor<?x4xf32>
// CHECK: hip.check_extent(%[[N]], %[[C3]])
func.func @runtime_extent(%x: tensor<?x4xf32>) {
  %c0 = arith.constant 0 : index
  %c3 = arith.constant 3 : index
  %n = tensor.dim %x, %c0 : tensor<?x4xf32>
  hip.check_extent(%n, %c3)
  return
}

// Once the type states the extent, tensor.dim folds to it and the check goes.
// CHECK-LABEL: func.func @extent_proven_by_type(
// CHECK-NOT: hip.check_extent
// CHECK: return
func.func @extent_proven_by_type(%x: tensor<3x4xf32>) {
  %c0 = arith.constant 0 : index
  %c3 = arith.constant 3 : index
  %n = tensor.dim %x, %c0 : tensor<3x4xf32>
  hip.check_extent(%n, %c3)
  return
}

// One value on both sides.
// CHECK-LABEL: func.func @same_value(
// CHECK-NOT: hip.check_extent
// CHECK: return
func.func @same_value(%x: tensor<?x4xf32>) {
  %c0 = arith.constant 0 : index
  %n = tensor.dim %x, %c0 : tensor<?x4xf32>
  hip.check_extent(%n, %n)
  return
}

// Constants that differ stay: the failure belongs to the run that reaches it.
// CHECK-LABEL: func.func @constants_differ(
// CHECK: hip.check_extent(%{{.*}}, %{{.*}})
func.func @constants_differ() {
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  hip.check_extent(%c1, %c3)
  return
}
