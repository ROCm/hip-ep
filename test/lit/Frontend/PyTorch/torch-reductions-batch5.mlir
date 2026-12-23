// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// CHECK-LABEL: func.func @var_dim
// CHECK: hip.reduce_mean
// CHECK: hip.sub
// CHECK: hip.mul
// CHECK: hip.reduce_sum
// CHECK: hip.div
// CHECK-NOT: torch.aten
func.func @var_dim(%x: !torch.vtensor<[4,8,6],f32>) -> !torch.vtensor<[4,8],f32> {
  %i0 = torch.constant.int -1
  %d = torch.prim.ListConstruct %i0 : (!torch.int) -> !torch.list<int>
  %t = torch.constant.bool true
  %f = torch.constant.bool false
  %n = torch.constant.none
  %r = torch.aten.var.dim %x, %d, %t, %f : !torch.vtensor<[4,8,6],f32>, !torch.list<int>, !torch.bool, !torch.bool -> !torch.vtensor<[4,8],f32>
  return %r : !torch.vtensor<[4,8],f32>
}

// -----

// CHECK-LABEL: func.func @std_dim
// CHECK: hip.reduce_sum
// CHECK: hip.div
// CHECK: hip.sqrt
// CHECK-NOT: torch.aten
func.func @std_dim(%x: !torch.vtensor<[4,8,6],f32>) -> !torch.vtensor<[4,8],f32> {
  %i0 = torch.constant.int -1
  %d = torch.prim.ListConstruct %i0 : (!torch.int) -> !torch.list<int>
  %t = torch.constant.bool true
  %f = torch.constant.bool false
  %n = torch.constant.none
  %r = torch.aten.std.dim %x, %d, %t, %f : !torch.vtensor<[4,8,6],f32>, !torch.list<int>, !torch.bool, !torch.bool -> !torch.vtensor<[4,8],f32>
  return %r : !torch.vtensor<[4,8],f32>
}

// -----

// CHECK-LABEL: func.func @var_mean_nonadjacent_axes
// CHECK: hip.reduce_sum
// CHECK: hip.div
// CHECK: hip.sub
// CHECK: hip.reduce_sum
// CHECK-NOT: torch.aten
func.func @var_mean_nonadjacent_axes(%x: !torch.vtensor<[4,8,6],f32>) -> (!torch.vtensor<[1,8,1],f32>, !torch.vtensor<[1,8,1],f32>) {
  %i0 = torch.constant.int 0
  %i1 = torch.constant.int 2
  %d = torch.prim.ListConstruct %i0, %i1 : (!torch.int, !torch.int) -> !torch.list<int>
  %t = torch.constant.bool true
  %f = torch.constant.bool false
  %n = torch.constant.none
  %v, %m = torch.aten.var_mean.dim %x, %d, %f, %t : !torch.vtensor<[4,8,6],f32>, !torch.list<int>, !torch.bool, !torch.bool -> !torch.vtensor<[1,8,1],f32>, !torch.vtensor<[1,8,1],f32>
  return %v, %m : !torch.vtensor<[1,8,1],f32>, !torch.vtensor<[1,8,1],f32>
}

// -----

// CHECK-LABEL: func.func @logsumexp
// CHECK: hip.reduce_max
// CHECK: hip.abs
// CHECK: hip.equal
// CHECK: hip.where
// CHECK: hip.sub
// CHECK: hip.exp
// CHECK: hip.reduce_sum
// CHECK: hip.log
// CHECK: hip.add
// CHECK-NOT: torch.aten
func.func @logsumexp(%x: !torch.vtensor<[4,8,6],f32>) -> !torch.vtensor<[4,8],f32> {
  %i0 = torch.constant.int -1
  %d = torch.prim.ListConstruct %i0 : (!torch.int) -> !torch.list<int>
  %t = torch.constant.bool true
  %f = torch.constant.bool false
  %n = torch.constant.none
  %r = torch.aten.logsumexp %x, %d, %f : !torch.vtensor<[4,8,6],f32>, !torch.list<int>, !torch.bool -> !torch.vtensor<[4,8],f32>
  return %r : !torch.vtensor<[4,8],f32>
}

// -----

// CHECK-LABEL: func.func @argmin_dim
// CHECK: hip.neg
// CHECK: hip.arg_max
// CHECK-NOT: torch.aten
func.func @argmin_dim(%x: !torch.vtensor<[4,8,6],f32>) -> !torch.vtensor<[4,6],si64> {
  %i0 = torch.constant.int 1
  %t = torch.constant.bool true
  %f = torch.constant.bool false
  %n = torch.constant.none
  %r = torch.aten.argmin %x, %i0, %f : !torch.vtensor<[4,8,6],f32>, !torch.int, !torch.bool -> !torch.vtensor<[4,6],si64>
  return %r : !torch.vtensor<[4,6],si64>
}

// -----

// CHECK-LABEL: func.func @argmin_flattened
// CHECK: tensor.collapse_shape
// CHECK: hip.neg
// CHECK: hip.arg_max
// CHECK-NOT: torch.aten
func.func @argmin_flattened(%x: !torch.vtensor<[4,8,6],f32>) -> !torch.vtensor<[],si64> {
  %t = torch.constant.bool true
  %f = torch.constant.bool false
  %n = torch.constant.none
  %r = torch.aten.argmin %x, %n, %f : !torch.vtensor<[4,8,6],f32>, !torch.none, !torch.bool -> !torch.vtensor<[],si64>
  return %r : !torch.vtensor<[],si64>
}

// -----

// CHECK-LABEL: func.func @any_dim
// CHECK: hip.not
// CHECK: hip.not
// CHECK-NOT: torch.aten
func.func @any_dim(%x: !torch.vtensor<[4,8],i1>) -> !torch.vtensor<[4],i1> {
  %i0 = torch.constant.int 1
  %t = torch.constant.bool true
  %f = torch.constant.bool false
  %n = torch.constant.none
  %r = torch.aten.any.dim %x, %i0, %f : !torch.vtensor<[4,8],i1>, !torch.int, !torch.bool -> !torch.vtensor<[4],i1>
  return %r : !torch.vtensor<[4],i1>
}

// -----

// CHECK-LABEL: func.func @any_of_float
// CHECK: hip.equal
// CHECK: hip.not
// CHECK-NOT: torch.aten
func.func @any_of_float(%x: !torch.vtensor<[4,8],f32>) -> !torch.vtensor<[],i1> {
  %t = torch.constant.bool true
  %f = torch.constant.bool false
  %n = torch.constant.none
  %r = torch.aten.any %x : !torch.vtensor<[4,8],f32> -> !torch.vtensor<[],i1>
  return %r : !torch.vtensor<[],i1>
}
