// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// addmm is one GEMM whose C operand is `self`.
// CHECK-LABEL: func.func @addmm
// CHECK: hip.gemm
// CHECK-SAME: alpha = 2.000000e+00
// CHECK-SAME: beta = 5.000000e-01
// CHECK-NOT: torch.aten
func.func @addmm(%c: !torch.vtensor<[3],f32>, %a: !torch.vtensor<[2,4],f32>, %b: !torch.vtensor<[4,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %beta = torch.constant.float 5.000000e-01
  %alpha = torch.constant.float 2.000000e+00
  %r = torch.aten.addmm %c, %a, %b, %beta, %alpha : !torch.vtensor<[3],f32>, !torch.vtensor<[2,4],f32>, !torch.vtensor<[4,3],f32>, !torch.float, !torch.float -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}

// -----

// CHECK-LABEL: func.func @dot
// CHECK: hip.mul
// CHECK: hip.reduce_sum
// CHECK-NOT: torch.aten
func.func @dot(%a: !torch.vtensor<[6],f32>, %b: !torch.vtensor<[6],f32>) -> !torch.vtensor<[],f32> {
  %r = torch.aten.dot %a, %b : !torch.vtensor<[6],f32>, !torch.vtensor<[6],f32> -> !torch.vtensor<[],f32>
  return %r : !torch.vtensor<[],f32>
}

// -----

// CHECK-LABEL: func.func @mv
// CHECK: hip.matmul
// CHECK-NOT: torch.aten
func.func @mv(%a: !torch.vtensor<[4,6],f32>, %b: !torch.vtensor<[6],f32>) -> !torch.vtensor<[4],f32> {
  %r = torch.aten.mv %a, %b : !torch.vtensor<[4,6],f32>, !torch.vtensor<[6],f32> -> !torch.vtensor<[4],f32>
  return %r : !torch.vtensor<[4],f32>
}

// -----

// CHECK-LABEL: func.func @isnan
// CHECK: hip.isnan
// CHECK-NOT: torch.aten
func.func @isnan(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],i1> {
  %r = torch.aten.isnan %x : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],i1>
  return %r : !torch.vtensor<[2,3],i1>
}

// -----

// CHECK-LABEL: func.func @isposinf
// CHECK: hip.constant {value = dense<0x7F800000>
// CHECK: hip.equal
func.func @isposinf(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],i1> {
  %r = torch.aten.isposinf %x : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],i1>
  return %r : !torch.vtensor<[2,3],i1>
}

// -----

// CHECK-LABEL: func.func @isneginf
// CHECK: hip.constant {value = dense<0xFF800000>
// CHECK: hip.equal
func.func @isneginf(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],i1> {
  %r = torch.aten.isneginf %x : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],i1>
  return %r : !torch.vtensor<[2,3],i1>
}

// -----

// CHECK-LABEL: func.func @fliplr
// CHECK: hip.reverse
// CHECK-SAME: axes = [1]
func.func @fliplr(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %r = torch.aten.fliplr %x : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}

// -----

// CHECK-LABEL: func.func @flipud
// CHECK: hip.reverse
// CHECK-SAME: axes = [0]
func.func @flipud(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %r = torch.aten.flipud %x : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}

// -----

// CHECK-LABEL: func.func @expand_copy
// CHECK: hip.expand
// CHECK-NOT: torch.aten
func.func @expand_copy(%x: !torch.vtensor<[1,3],f32>) -> !torch.vtensor<[4,3],f32> {
  %c4 = torch.constant.int 4
  %c3 = torch.constant.int 3
  %false = torch.constant.bool false
  %size = torch.prim.ListConstruct %c4, %c3 : (!torch.int, !torch.int) -> !torch.list<int>
  %r = torch.aten.expand_copy %x, %size, %false : !torch.vtensor<[1,3],f32>, !torch.list<int>, !torch.bool -> !torch.vtensor<[4,3],f32>
  return %r : !torch.vtensor<[4,3],f32>
}

// -----

// CHECK-LABEL: func.func @fmod
// CHECK: hip.mod
// CHECK-SAME: fmod = 1
func.func @fmod(%a: !torch.vtensor<[4,3],f32>, %b: !torch.vtensor<[3],f32>) -> !torch.vtensor<[4,3],f32> {
  %r = torch.aten.fmod.Tensor %a, %b : !torch.vtensor<[4,3],f32>, !torch.vtensor<[3],f32> -> !torch.vtensor<[4,3],f32>
  return %r : !torch.vtensor<[4,3],f32>
}

// -----

// The default mode (0) is integer modulo, so it is not printed.
// CHECK-LABEL: func.func @remainder_int
// CHECK: hip.mod
func.func @remainder_int(%a: !torch.vtensor<[4],si64>, %b: !torch.vtensor<[4],si64>) -> !torch.vtensor<[4],si64> {
  %r = torch.aten.remainder.Tensor %a, %b : !torch.vtensor<[4],si64>, !torch.vtensor<[4],si64> -> !torch.vtensor<[4],si64>
  return %r : !torch.vtensor<[4],si64>
}
