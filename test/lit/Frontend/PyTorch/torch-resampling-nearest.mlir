// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Nearest sampling is a constant-index gather per spatial axis.

// CHECK-LABEL: func.func @nearest_scale_factor
// CHECK: hip.gather
// CHECK: hip.gather
// CHECK-NOT: torch.aten
func.func @nearest_scale_factor(%x: !torch.vtensor<[2,4,8,8],f32>) -> !torch.vtensor<[2,4,10,10],f32> {
  %n = torch.constant.none
  %s = torch.constant.float 1.300000e+00
  %l = torch.prim.ListConstruct %s, %s : (!torch.float, !torch.float) -> !torch.list<float>
  %r = torch.aten.upsample_nearest2d.vec %x, %n, %l : !torch.vtensor<[2,4,8,8],f32>, !torch.none, !torch.list<float> -> !torch.vtensor<[2,4,10,10],f32>
  return %r : !torch.vtensor<[2,4,10,10],f32>
}

// -----

// CHECK-LABEL: func.func @nearest_1d
// CHECK: hip.gather
// CHECK-NOT: hip.gather
// CHECK-NOT: torch.aten
func.func @nearest_1d(%x: !torch.vtensor<[2,4,16],f32>) -> !torch.vtensor<[2,4,32],f32> {
  %n = torch.constant.none
  %s = torch.constant.float 2.000000e+00
  %l = torch.prim.ListConstruct %s : (!torch.float) -> !torch.list<float>
  %r = torch.aten.upsample_nearest1d.vec %x, %n, %l : !torch.vtensor<[2,4,16],f32>, !torch.none, !torch.list<float> -> !torch.vtensor<[2,4,32],f32>
  return %r : !torch.vtensor<[2,4,32],f32>
}

// -----

// CHECK-LABEL: func.func @nearest_exact
// CHECK: hip.gather
// CHECK: hip.gather
// CHECK-NOT: torch.operator
func.func @nearest_exact(%x: !torch.vtensor<[2,4,8,8],f32>) -> !torch.vtensor<[2,4,12,12],f32> {
  %c12 = torch.constant.int 12
  %size = torch.prim.ListConstruct %c12, %c12 : (!torch.int, !torch.int) -> !torch.list<int>
  %n = torch.constant.none
  %r = torch.operator "torch.aten._upsample_nearest_exact2d.vec"(%x, %size, %n) : (!torch.vtensor<[2,4,8,8],f32>, !torch.list<int>, !torch.none) -> !torch.vtensor<[2,4,12,12],f32>
  return %r : !torch.vtensor<[2,4,12,12],f32>
}
