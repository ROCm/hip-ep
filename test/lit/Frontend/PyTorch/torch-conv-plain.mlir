// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// CHECK-LABEL: func.func @conv2d
// CHECK: hip.conv
// CHECK-SAME: group = 1
// CHECK-NOT: torch.aten
func.func @conv2d(%x: !torch.vtensor<[1,3,8,8],f32>, %w: !torch.vtensor<[4,3,3,3],f32>, %b: !torch.vtensor<[4],f32>) -> !torch.vtensor<[1,4,8,8],f32> {
  %c1 = torch.constant.int 1
  %s = torch.prim.ListConstruct %c1, %c1 : (!torch.int, !torch.int) -> !torch.list<int>
  %r = torch.aten.conv2d %x, %w, %b, %s, %s, %s, %c1 : !torch.vtensor<[1,3,8,8],f32>, !torch.vtensor<[4,3,3,3],f32>, !torch.vtensor<[4],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.int -> !torch.vtensor<[1,4,8,8],f32>
  return %r : !torch.vtensor<[1,4,8,8],f32>
}

// -----

// CHECK-LABEL: func.func @conv1d_no_bias
// CHECK: hip.conv
// CHECK-NOT: torch.aten
func.func @conv1d_no_bias(%x: !torch.vtensor<[1,3,8],f32>, %w: !torch.vtensor<[4,3,3],f32>) -> !torch.vtensor<[1,4,8],f32> {
  %c1 = torch.constant.int 1
  %none = torch.constant.none
  %s = torch.prim.ListConstruct %c1 : (!torch.int) -> !torch.list<int>
  %r = torch.aten.conv1d %x, %w, %none, %s, %s, %s, %c1 : !torch.vtensor<[1,3,8],f32>, !torch.vtensor<[4,3,3],f32>, !torch.none, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.int -> !torch.vtensor<[1,4,8],f32>
  return %r : !torch.vtensor<[1,4,8],f32>
}
