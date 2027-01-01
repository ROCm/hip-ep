// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// The mean and inverse standard deviation are outputs of the same kernel.
// CHECK-LABEL: func.func @layer_norm_stats
// CHECK: hip.layer_norm
// CHECK-SAME: tensor<2x3x4xf32>, tensor<2x3x1xf32>, tensor<2x3x1xf32>
// CHECK-NOT: torch.aten
func.func @layer_norm_stats(%x: !torch.vtensor<[2,3,4],f32>, %w: !torch.vtensor<[4],f32>, %b: !torch.vtensor<[4],f32>) -> (!torch.vtensor<[2,3,4],f32>, !torch.vtensor<[2,3,1],f32>, !torch.vtensor<[2,3,1],f32>) {
  %c4 = torch.constant.int 4
  %shape = torch.prim.ListConstruct %c4 : (!torch.int) -> !torch.list<int>
  %eps = torch.constant.float 1.000000e-05
  %r:3 = torch.aten.native_layer_norm %x, %shape, %w, %b, %eps : !torch.vtensor<[2,3,4],f32>, !torch.list<int>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>, !torch.float -> !torch.vtensor<[2,3,4],f32>, !torch.vtensor<[2,3,1],f32>, !torch.vtensor<[2,3,1],f32>
  return %r#0, %r#1, %r#2 : !torch.vtensor<[2,3,4],f32>, !torch.vtensor<[2,3,1],f32>, !torch.vtensor<[2,3,1],f32>
}

// -----

// CHECK-LABEL: func.func @conv_transpose2d
// CHECK: hip.conv_transpose
// CHECK-NOT: torch.aten
func.func @conv_transpose2d(%x: !torch.vtensor<[1,4,5,5],f32>, %w: !torch.vtensor<[4,2,3,3],f32>) -> !torch.vtensor<[1,2,7,7],f32> {
  %c1 = torch.constant.int 1
  %c0 = torch.constant.int 0
  %none = torch.constant.none
  %one = torch.prim.ListConstruct %c1, %c1 : (!torch.int, !torch.int) -> !torch.list<int>
  %zero = torch.prim.ListConstruct %c0, %c0 : (!torch.int, !torch.int) -> !torch.list<int>
  %r = torch.aten.conv_transpose2d.input %x, %w, %none, %one, %zero, %zero, %c1, %one : !torch.vtensor<[1,4,5,5],f32>, !torch.vtensor<[4,2,3,3],f32>, !torch.none, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.int, !torch.list<int> -> !torch.vtensor<[1,2,7,7],f32>
  return %r : !torch.vtensor<[1,2,7,7],f32>
}
