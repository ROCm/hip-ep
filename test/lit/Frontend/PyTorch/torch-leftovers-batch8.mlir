// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// CHECK-LABEL: func.func @asin
// CHECK: hip.mul
// CHECK: hip.sub
// CHECK: hip.sqrt
// CHECK: hip.div
// CHECK: hip.atan
// CHECK-NOT: torch.aten
func.func @asin(%x: !torch.vtensor<[4,8],f32>) -> !torch.vtensor<[4,8],f32> {
  %r = torch.aten.asin %x : !torch.vtensor<[4,8],f32> -> !torch.vtensor<[4,8],f32>
  return %r : !torch.vtensor<[4,8],f32>
}

// -----

// CHECK-LABEL: func.func @acos
// CHECK: hip.atan
// CHECK: hip.sub
// CHECK-NOT: torch.aten
func.func @acos(%x: !torch.vtensor<[4,8],f32>) -> !torch.vtensor<[4,8],f32> {
  %r = torch.aten.acos %x : !torch.vtensor<[4,8],f32> -> !torch.vtensor<[4,8],f32>
  return %r : !torch.vtensor<[4,8],f32>
}

// -----

// CHECK-LABEL: func.func @trunc
// CHECK: hip.less
// CHECK: hip.ceil
// CHECK: hip.floor
// CHECK: hip.where
// CHECK-NOT: torch.aten
func.func @trunc(%x: !torch.vtensor<[4,8],f32>) -> !torch.vtensor<[4,8],f32> {
  %r = torch.aten.trunc %x : !torch.vtensor<[4,8],f32> -> !torch.vtensor<[4,8],f32>
  return %r : !torch.vtensor<[4,8],f32>
}

// -----

// CHECK-LABEL: func.func @frac
// CHECK: hip.where
// CHECK: hip.sub
// CHECK-NOT: torch.aten
func.func @frac(%x: !torch.vtensor<[4,8],f32>) -> !torch.vtensor<[4,8],f32> {
  %r = torch.aten.frac %x : !torch.vtensor<[4,8],f32> -> !torch.vtensor<[4,8],f32>
  return %r : !torch.vtensor<[4,8],f32>
}

// -----

// CHECK-LABEL: func.func @remainder
// CHECK: hip.div
// CHECK: hip.floor
// CHECK: hip.mul
// CHECK: hip.sub
// CHECK-NOT: torch.aten
func.func @remainder(%x: !torch.vtensor<[4,8],f32>, %y: !torch.vtensor<[4,8],f32>) -> !torch.vtensor<[4,8],f32> {
  %r = torch.aten.remainder.Tensor %x, %y : !torch.vtensor<[4,8],f32>, !torch.vtensor<[4,8],f32> -> !torch.vtensor<[4,8],f32>
  return %r : !torch.vtensor<[4,8],f32>
}

// -----

// CHECK-LABEL: func.func @cosine_similarity
// CHECK: hip.mul
// CHECK: hip.reduce_sum
// CHECK: hip.reduce_l2
// CHECK: hip.reduce_l2
// CHECK: hip.div
// CHECK-NOT: torch.aten
func.func @cosine_similarity(%x: !torch.vtensor<[4,8],f32>, %y: !torch.vtensor<[4,8],f32>) -> !torch.vtensor<[4],f32> {
  %d = torch.constant.int 1
  %eps = torch.constant.float 1.000000e-08
  %r = torch.aten.cosine_similarity %x, %y, %d, %eps : !torch.vtensor<[4,8],f32>, !torch.vtensor<[4,8],f32>, !torch.int, !torch.float -> !torch.vtensor<[4],f32>
  return %r : !torch.vtensor<[4],f32>
}

// -----

// CHECK-LABEL: func.func @log_softmax_not_last
// CHECK: hip.reduce_max
// CHECK: hip.sub
// CHECK: hip.exp
// CHECK: hip.reduce_sum
// CHECK: hip.log
// CHECK: hip.sub
// CHECK-NOT: torch.aten
func.func @log_softmax_not_last(%x: !torch.vtensor<[2,5,6],f32>) -> !torch.vtensor<[2,5,6],f32> {
  %d = torch.constant.int 1
  %n = torch.constant.none
  %r = torch.aten.log_softmax.int %x, %d, %n : !torch.vtensor<[2,5,6],f32>, !torch.int, !torch.none -> !torch.vtensor<[2,5,6],f32>
  return %r : !torch.vtensor<[2,5,6],f32>
}

// -----

// CHECK-LABEL: func.func @take_along_dim
// CHECK: hip.gather_elements
// CHECK-NOT: torch.operator
func.func @take_along_dim(%x: !torch.vtensor<[4,8],f32>, %i: !torch.vtensor<[4,3],si64>) -> !torch.vtensor<[4,3],f32> {
  %d = torch.constant.int 1
  %r = torch.operator "torch.aten.take_along_dim"(%x, %i, %d) : (!torch.vtensor<[4,8],f32>, !torch.vtensor<[4,3],si64>, !torch.int) -> !torch.vtensor<[4,3],f32>
  return %r : !torch.vtensor<[4,3],f32>
}

// -----

// CHECK-LABEL: func.func @index_put_vector
// CHECK: hip.scatter_elements
// CHECK-NOT: torch.aten
func.func @index_put_vector(%x: !torch.vtensor<[8,4],f32>, %i: !torch.vtensor<[3],si64>, %v: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[8,4],f32> {
  %f = torch.constant.bool false
  %l = torch.prim.ListConstruct %i : (!torch.vtensor<[3],si64>) -> !torch.list<optional<vtensor>>
  %r = torch.aten.index_put %x, %l, %v, %f : !torch.vtensor<[8,4],f32>, !torch.list<optional<vtensor>>, !torch.vtensor<[3,4],f32>, !torch.bool -> !torch.vtensor<[8,4],f32>
  return %r : !torch.vtensor<[8,4],f32>
}

// -----

// CHECK-LABEL: func.func @diagonal
// CHECK: tensor.collapse_shape
// CHECK: tensor.extract_slice
// CHECK-SAME: [1] [4] [6]
// CHECK-NOT: torch.aten
func.func @diagonal(%x: !torch.vtensor<[5,5],f32>) -> !torch.vtensor<[4],f32> {
  %o = torch.constant.int 1
  %d0 = torch.constant.int 0
  %d1 = torch.constant.int 1
  %r = torch.aten.diagonal %x, %o, %d0, %d1 : !torch.vtensor<[5,5],f32>, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[4],f32>
  return %r : !torch.vtensor<[4],f32>
}
