// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A matrix times a vector is one product between views.
// CHECK-LABEL: func.func @mat_vec
// CHECK: tensor.expand_shape
// CHECK: hip.matmul
// CHECK: tensor.collapse_shape
// CHECK-NOT: torch.aten
func.func @mat_vec(%a: !torch.vtensor<[5,10],f32>, %b: !torch.vtensor<[10],f32>) -> !torch.vtensor<[5],f32> {
  %r = torch.aten.matmul %a, %b : !torch.vtensor<[5,10],f32>, !torch.vtensor<[10],f32> -> !torch.vtensor<[5],f32>
  return %r : !torch.vtensor<[5],f32>
}

// -----

// CHECK-LABEL: func.func @vec_mat
// CHECK: hip.matmul
// CHECK-NOT: torch.aten
func.func @vec_mat(%a: !torch.vtensor<[10],f32>, %b: !torch.vtensor<[10,5],f32>) -> !torch.vtensor<[5],f32> {
  %r = torch.aten.matmul %a, %b : !torch.vtensor<[10],f32>, !torch.vtensor<[10,5],f32> -> !torch.vtensor<[5],f32>
  return %r : !torch.vtensor<[5],f32>
}

// -----

// A dot product is the sum of the product: a rank-0 graph output cannot be a
// view of a matrix product.
// CHECK-LABEL: func.func @dot
// CHECK: hip.mul
// CHECK: hip.reduce_sum
// CHECK-NOT: hip.matmul
func.func @dot(%a: !torch.vtensor<[20],f32>, %b: !torch.vtensor<[20],f32>) -> !torch.vtensor<[],f32> {
  %r = torch.aten.matmul %a, %b : !torch.vtensor<[20],f32>, !torch.vtensor<[20],f32> -> !torch.vtensor<[],f32>
  return %r : !torch.vtensor<[],f32>
}

// -----

// A batch of matrices times one matrix folds the batch into the rows.
// CHECK-LABEL: func.func @batch_mat
// CHECK: tensor.collapse_shape {{.*}} into tensor<6x8xf32>
// CHECK: hip.matmul
// CHECK: tensor.expand_shape
// CHECK-NOT: torch.aten
func.func @batch_mat(%a: !torch.vtensor<[2,3,8],f32>, %b: !torch.vtensor<[8,4],f32>) -> !torch.vtensor<[2,3,4],f32> {
  %r = torch.aten.matmul %a, %b : !torch.vtensor<[2,3,8],f32>, !torch.vtensor<[8,4],f32> -> !torch.vtensor<[2,3,4],f32>
  return %r : !torch.vtensor<[2,3,4],f32>
}
