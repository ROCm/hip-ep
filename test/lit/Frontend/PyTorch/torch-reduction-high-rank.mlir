// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Rank is an implementation limit of the HIP kernels, not of the Torch
// semantics, so the frontend lowers rank-five reductions and vector-to-scalar
// results.

// CHECK-LABEL: func.func @argmax_rank5
// CHECK: hip.arg_max
// CHECK-NOT: torch.
func.func @argmax_rank5(%x: !torch.vtensor<[1,2,3,4,5],f32>) -> !torch.vtensor<[1,2,3,4],si64> {
  %axis = torch.constant.int 4
  %keep = torch.constant.bool false
  %r = torch.aten.argmax %x, %axis, %keep : !torch.vtensor<[1,2,3,4,5],f32>, !torch.int, !torch.bool -> !torch.vtensor<[1,2,3,4],si64>
  return %r : !torch.vtensor<[1,2,3,4],si64>
}

// CHECK-LABEL: func.func @argmax_vector_to_scalar
// CHECK: hip.arg_max
// CHECK-NOT: torch.
func.func @argmax_vector_to_scalar(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[],si64> {
  %axis = torch.constant.int 0
  %keep = torch.constant.bool false
  %r = torch.aten.argmax %x, %axis, %keep : !torch.vtensor<[4],f32>, !torch.int, !torch.bool -> !torch.vtensor<[],si64>
  return %r : !torch.vtensor<[],si64>
}

// CHECK-LABEL: func.func @max_dim_vector
// CHECK: hip.arg_max
// CHECK: hip.gather_elements
// CHECK-NOT: torch.
func.func @max_dim_vector(%x: !torch.vtensor<[4],f32>) -> (!torch.vtensor<[],f32>, !torch.vtensor<[],si64>) {
  %axis = torch.constant.int 0
  %keep = torch.constant.bool false
  %v, %i = torch.aten.max.dim %x, %axis, %keep : !torch.vtensor<[4],f32>, !torch.int, !torch.bool -> !torch.vtensor<[],f32>, !torch.vtensor<[],si64>
  return %v, %i : !torch.vtensor<[],f32>, !torch.vtensor<[],si64>
}

// CHECK-LABEL: func.func @l2norm_rank5
// CHECK: hip.reduce_l2
// CHECK-NOT: torch.
func.func @l2norm_rank5(%x: !torch.vtensor<[1,2,3,4,5],f32>) -> !torch.vtensor<[1,2,3,4],f32> {
  %ord = torch.constant.int 2
  %m1 = torch.constant.int -1
  %dims = torch.prim.ListConstruct %m1 : (!torch.int) -> !torch.list<int>
  %keep = torch.constant.bool false
  %none = torch.constant.none
  %r = torch.aten.linalg_vector_norm %x, %ord, %dims, %keep, %none : !torch.vtensor<[1,2,3,4,5],f32>, !torch.int, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[1,2,3,4],f32>
  return %r : !torch.vtensor<[1,2,3,4],f32>
}

// Without ord and dim, linalg.norm is the 2-norm of the flattened input.
// CHECK-LABEL: func.func @linalg_norm_rank5_flat
// CHECK: hip.reduce_l2
// CHECK-SAME: reduced_axes = array<i64: 0, 1, 2, 3, 4>
// CHECK-NOT: torch.
func.func @linalg_norm_rank5_flat(%x: !torch.vtensor<[1,2,3,4,5],f32>) -> !torch.vtensor<[],f32> {
  %none = torch.constant.none
  %false = torch.constant.bool false
  %r = torch.aten.linalg_norm %x, %none, %none, %false, %none : !torch.vtensor<[1,2,3,4,5],f32>, !torch.none, !torch.none, !torch.bool, !torch.none -> !torch.vtensor<[],f32>
  return %r : !torch.vtensor<[],f32>
}

// CHECK-LABEL: func.func @all_rank5
// CHECK: hip.reduce_sum
// CHECK-NOT: torch.
func.func @all_rank5(%x: !torch.vtensor<[1,2,3,4,5],i1>) -> !torch.vtensor<[],i1> {
  %r = torch.aten.all %x : !torch.vtensor<[1,2,3,4,5],i1> -> !torch.vtensor<[],i1>
  return %r : !torch.vtensor<[],i1>
}

// The rank-five count of false elements compares flat, since the comparison
// kernel broadcasts only up to rank four.
// CHECK-LABEL: func.func @all_dim_rank5_keepdim
// CHECK: [[SUM:%.+]] = hip.reduce_sum
// CHECK-SAME: outs({{.*}} : tensor<1x1x3x4x5xi64>)
// CHECK: [[FLAT:%.+]] = tensor.collapse_shape [[SUM]] {{\[}}[0, 1, 2, 3, 4]] : tensor<1x1x3x4x5xi64> into tensor<60xi64>
// CHECK: [[EQ:%.+]] = hip.equal({{.*}}) ins([[FLAT]], {{.*}} : tensor<60xi64>, tensor<i64>) outs({{.*}} : tensor<60xi1>)
// CHECK: tensor.expand_shape [[EQ]] {{\[}}[0, 1, 2, 3, 4]] output_shape [1, 1, 3, 4, 5] : tensor<60xi1> into tensor<1x1x3x4x5xi1>
// CHECK-NOT: torch.
func.func @all_dim_rank5_keepdim(%x: !torch.vtensor<[1,2,3,4,5],i1>) -> !torch.vtensor<[1,1,3,4,5],i1> {
  %dim = torch.constant.int 1
  %keep = torch.constant.bool true
  %r = torch.aten.all.dim %x, %dim, %keep : !torch.vtensor<[1,2,3,4,5],i1>, !torch.int, !torch.bool -> !torch.vtensor<[1,1,3,4,5],i1>
  return %r : !torch.vtensor<[1,1,3,4,5],i1>
}

// CHECK-LABEL: func.func @cumsum_rank5
// CHECK: hip.cumsum
// CHECK-NOT: torch.
func.func @cumsum_rank5(%x: !torch.vtensor<[1,2,3,4,5],f32>) -> !torch.vtensor<[1,2,3,4,5],f32> {
  %dim = torch.constant.int 4
  %none = torch.constant.none
  %r = torch.aten.cumsum %x, %dim, %none : !torch.vtensor<[1,2,3,4,5],f32>, !torch.int, !torch.none -> !torch.vtensor<[1,2,3,4,5],f32>
  return %r : !torch.vtensor<[1,2,3,4,5],f32>
}

// CHECK-LABEL: func.func @softmax_bf16
// CHECK: hip.miopen.softmax
// CHECK-NOT: torch.
func.func @softmax_bf16(%x: !torch.vtensor<[2,3],bf16>) -> !torch.vtensor<[2,3],bf16> {
  %dim = torch.constant.int 1
  %half = torch.constant.bool false
  %r = torch.aten._softmax %x, %dim, %half : !torch.vtensor<[2,3],bf16>, !torch.int, !torch.bool -> !torch.vtensor<[2,3],bf16>
  return %r : !torch.vtensor<[2,3],bf16>
}
