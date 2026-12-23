// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// CHECK-LABEL: func.func @baddbmm
// CHECK: hip.matmul
// CHECK: hip.mul
// CHECK: hip.mul
// CHECK: hip.add
// CHECK-NOT: torch.aten
func.func @baddbmm(%s: !torch.vtensor<[3,4,6],f32>, %a: !torch.vtensor<[3,4,5],f32>, %b: !torch.vtensor<[3,5,6],f32>) -> !torch.vtensor<[3,4,6],f32> {
  %beta = torch.constant.float 5.000000e-01
  %alpha = torch.constant.float 2.000000e+00
  %r = torch.aten.baddbmm %s, %a, %b, %beta, %alpha : !torch.vtensor<[3,4,6],f32>, !torch.vtensor<[3,4,5],f32>, !torch.vtensor<[3,5,6],f32>, !torch.float, !torch.float -> !torch.vtensor<[3,4,6],f32>
  return %r : !torch.vtensor<[3,4,6],f32>
}

// -----

// CHECK-LABEL: func.func @baddbmm_zero_beta
// CHECK: hip.matmul
// CHECK-NOT: hip.add
// CHECK-NOT: torch.aten
func.func @baddbmm_zero_beta(%s: !torch.vtensor<[3,4,6],f32>, %a: !torch.vtensor<[3,4,5],f32>, %b: !torch.vtensor<[3,5,6],f32>) -> !torch.vtensor<[3,4,6],f32> {
  %beta = torch.constant.int 0
  %alpha = torch.constant.int 1
  %r = torch.aten.baddbmm %s, %a, %b, %beta, %alpha : !torch.vtensor<[3,4,6],f32>, !torch.vtensor<[3,4,5],f32>, !torch.vtensor<[3,5,6],f32>, !torch.int, !torch.int -> !torch.vtensor<[3,4,6],f32>
  return %r : !torch.vtensor<[3,4,6],f32>
}

// -----

// CHECK-LABEL: func.func @einsum_attention_scores
// CHECK: hip.matmul
// CHECK-NOT: torch.aten
func.func @einsum_attention_scores(%q: !torch.vtensor<[2,3,4,5],f32>, %k: !torch.vtensor<[2,3,6,5],f32>) -> !torch.vtensor<[2,3,4,6],f32> {
  %eq = torch.constant.str "bhqd,bhkd->bhqk"
  %l = torch.prim.ListConstruct %q, %k : (!torch.vtensor<[2,3,4,5],f32>, !torch.vtensor<[2,3,6,5],f32>) -> !torch.list<vtensor>
  %n = torch.constant.none
  %r = torch.aten.einsum %eq, %l, %n : !torch.str, !torch.list<vtensor>, !torch.none -> !torch.vtensor<[2,3,4,6],f32>
  return %r : !torch.vtensor<[2,3,4,6],f32>
}

// -----

// CHECK-LABEL: func.func @einsum_outer
// CHECK: hip.matmul
// CHECK-NOT: torch.aten
func.func @einsum_outer(%a: !torch.vtensor<[4],f32>, %b: !torch.vtensor<[5],f32>) -> !torch.vtensor<[4,5],f32> {
  %eq = torch.constant.str "i,j->ij"
  %l = torch.prim.ListConstruct %a, %b : (!torch.vtensor<[4],f32>, !torch.vtensor<[5],f32>) -> !torch.list<vtensor>
  %n = torch.constant.none
  %r = torch.aten.einsum %eq, %l, %n : !torch.str, !torch.list<vtensor>, !torch.none -> !torch.vtensor<[4,5],f32>
  return %r : !torch.vtensor<[4,5],f32>
}

// -----

// CHECK-LABEL: func.func @einsum_sum_axis
// CHECK: hip.reduce_sum
// CHECK-NOT: torch.aten
func.func @einsum_sum_axis(%a: !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,5],f32> {
  %eq = torch.constant.str "bij->bj"
  %l = torch.prim.ListConstruct %a : (!torch.vtensor<[3,4,5],f32>) -> !torch.list<vtensor>
  %n = torch.constant.none
  %r = torch.aten.einsum %eq, %l, %n : !torch.str, !torch.list<vtensor>, !torch.none -> !torch.vtensor<[3,5],f32>
  return %r : !torch.vtensor<[3,5],f32>
}

// -----

// CHECK-LABEL: func.func @tensordot
// CHECK: hip.matmul
// CHECK-NOT: torch.operator
func.func @tensordot(%a: !torch.vtensor<[3,4,5],f32>, %b: !torch.vtensor<[3,5,6],f32>) -> !torch.vtensor<[4,6],f32> {
  %c0 = torch.constant.int 0
  %c2 = torch.constant.int 2
  %c1 = torch.constant.int 1
  %da = torch.prim.ListConstruct %c0, %c2 : (!torch.int, !torch.int) -> !torch.list<int>
  %db = torch.prim.ListConstruct %c0, %c1 : (!torch.int, !torch.int) -> !torch.list<int>
  %r = torch.operator "torch.aten.tensordot"(%a, %b, %da, %db) : (!torch.vtensor<[3,4,5],f32>, !torch.vtensor<[3,5,6],f32>, !torch.list<int>, !torch.list<int>) -> !torch.vtensor<[4,6],f32>
  return %r : !torch.vtensor<[4,6],f32>
}

// -----

// CHECK-LABEL: func.func @instance_norm
// CHECK: hip.group_norm
// CHECK-SAME: groups = 8 : i64
// CHECK-NOT: torch.aten
func.func @instance_norm(%x: !torch.vtensor<[2,8,16,16],f32>) -> !torch.vtensor<[2,8,16,16],f32> {
  %n = torch.constant.none
  %t = torch.constant.bool true
  %f = torch.constant.bool false
  %eps = torch.constant.float 1.000000e-05
  %mom = torch.constant.float 1.000000e-01
  %r = torch.aten.instance_norm %x, %n, %n, %n, %n, %t, %mom, %eps, %f : !torch.vtensor<[2,8,16,16],f32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.bool, !torch.float, !torch.float, !torch.bool -> !torch.vtensor<[2,8,16,16],f32>
  return %r : !torch.vtensor<[2,8,16,16],f32>
}

// -----

// CHECK-LABEL: func.func @rms_norm_defaults
// CHECK: hip.constant
// CHECK: hip.rms_norm
// CHECK-NOT: torch.aten
func.func @rms_norm_defaults(%x: !torch.vtensor<[2,8,16],f32>) -> !torch.vtensor<[2,8,16],f32> {
  %n = torch.constant.none
  %c16 = torch.constant.int 16
  %shape = torch.prim.ListConstruct %c16 : (!torch.int) -> !torch.list<int>
  %r = torch.aten.rms_norm %x, %shape, %n, %n : !torch.vtensor<[2,8,16],f32>, !torch.list<int>, !torch.none, !torch.none -> !torch.vtensor<[2,8,16],f32>
  return %r : !torch.vtensor<[2,8,16],f32>
}

// -----

// CHECK-LABEL: func.func @group_norm_without_affine
// CHECK: hip.constant
// CHECK: hip.constant
// CHECK: hip.group_norm
// CHECK-NOT: torch.aten
func.func @group_norm_without_affine(%x: !torch.vtensor<[2,8,16,16],f32>) -> !torch.vtensor<[2,8,16,16],f32> {
  %n = torch.constant.none
  %g = torch.constant.int 4
  %f = torch.constant.bool false
  %eps = torch.constant.float 1.000000e-05
  %r = torch.aten.group_norm %x, %g, %n, %n, %eps, %f : !torch.vtensor<[2,8,16,16],f32>, !torch.int, !torch.none, !torch.none, !torch.float, !torch.bool -> !torch.vtensor<[2,8,16,16],f32>
  return %r : !torch.vtensor<[2,8,16,16],f32>
}
