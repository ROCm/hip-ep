// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// An explicit dtype that names the result type changes nothing.
// CHECK-LABEL: func.func @sum_dtype
// CHECK: hip.reduce_sum
// CHECK-NOT: hip.cast
// CHECK-NOT: torch.aten
func.func @sum_dtype(%x: !torch.vtensor<[5,5,5],f32>) -> !torch.vtensor<[5,5],f32> {
  %c1 = torch.constant.int 1
  %dims = torch.prim.ListConstruct %c1 : (!torch.int) -> !torch.list<int>
  %false = torch.constant.bool false
  %dtype = torch.constant.int 6
  %r = torch.aten.sum.dim_IntList %x, %dims, %false, %dtype : !torch.vtensor<[5,5,5],f32>, !torch.list<int>, !torch.bool, !torch.int -> !torch.vtensor<[5,5],f32>
  return %r : !torch.vtensor<[5,5],f32>
}

// -----

// A sum of INT32 accumulates in INT64: one cast, one reduction.
// CHECK-LABEL: func.func @sum_i32
// CHECK: hip.cast
// CHECK: hip.reduce_sum
// CHECK-NOT: torch.aten
func.func @sum_i32(%x: !torch.vtensor<[3,4],si32>) -> !torch.vtensor<[3],si64> {
  %c1 = torch.constant.int 1
  %dims = torch.prim.ListConstruct %c1 : (!torch.int) -> !torch.list<int>
  %false = torch.constant.bool false
  %none = torch.constant.none
  %r = torch.aten.sum.dim_IntList %x, %dims, %false, %none : !torch.vtensor<[3,4],si32>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[3],si64>
  return %r : !torch.vtensor<[3],si64>
}
