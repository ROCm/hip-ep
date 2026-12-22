// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// CHECK-LABEL: func.func @zeros
// CHECK: hip.constant {value = dense<0.000000e+00> : tensor<2x3xf32>}
// CHECK-NOT: torch.aten
func.func @zeros() -> !torch.vtensor<[2,3],f32> {
  %c2 = torch.constant.int 2
  %c3 = torch.constant.int 3
  %size = torch.prim.ListConstruct %c2, %c3 : (!torch.int, !torch.int) -> !torch.list<int>
  %dtype = torch.constant.int 6
  %none = torch.constant.none
  %false = torch.constant.bool false
  %r = torch.aten.zeros %size, %dtype, %none, %none, %false : !torch.list<int>, !torch.int, !torch.none, !torch.none, !torch.bool -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}

// -----

// CHECK-LABEL: func.func @ones_like
// CHECK: hip.constant {value = dense<1.000000e+00> : tensor<4xf32>}
func.func @ones_like(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
  %none = torch.constant.none
  %false = torch.constant.bool false
  %r = torch.aten.ones_like %x, %none, %none, %none, %false, %none : !torch.vtensor<[4],f32>, !torch.none, !torch.none, !torch.none, !torch.bool, !torch.none -> !torch.vtensor<[4],f32>
  return %r : !torch.vtensor<[4],f32>
}

// -----

// CHECK-LABEL: func.func @full
// CHECK: hip.constant {value = dense<2.500000e+00> : tensor<3xf32>}
func.func @full() -> !torch.vtensor<[3],f32> {
  %c3 = torch.constant.int 3
  %size = torch.prim.ListConstruct %c3 : (!torch.int) -> !torch.list<int>
  %v = torch.constant.float 2.500000e+00
  %none = torch.constant.none
  %false = torch.constant.bool false
  %r = torch.aten.full %size, %v, %none, %none, %none, %false : !torch.list<int>, !torch.float, !torch.none, !torch.none, !torch.none, !torch.bool -> !torch.vtensor<[3],f32>
  return %r : !torch.vtensor<[3],f32>
}
