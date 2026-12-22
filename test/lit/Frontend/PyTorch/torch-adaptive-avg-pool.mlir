// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// CHECK-LABEL: func.func @global
// CHECK: hip.global_pool
// CHECK-SAME: mode = 0
// CHECK-NOT: torch.aten
func.func @global(%x: !torch.vtensor<[2,8,7,7],f32>) -> !torch.vtensor<[2,8,1,1],f32> {
  %c1 = torch.constant.int 1
  %s = torch.prim.ListConstruct %c1, %c1 : (!torch.int, !torch.int) -> !torch.list<int>
  %r = torch.aten.adaptive_avg_pool2d %x, %s : !torch.vtensor<[2,8,7,7],f32>, !torch.list<int> -> !torch.vtensor<[2,8,1,1],f32>
  return %r : !torch.vtensor<[2,8,1,1],f32>
}

// -----

// CHECK-LABEL: func.func @bins
// CHECK: hip.pool
// CHECK-SAME: kernel_shape = [2, 2]
// CHECK-SAME: pool_mode = 0
func.func @bins(%x: !torch.vtensor<[1,3,8,8],f32>) -> !torch.vtensor<[1,3,4,4],f32> {
  %c4 = torch.constant.int 4
  %s = torch.prim.ListConstruct %c4, %c4 : (!torch.int, !torch.int) -> !torch.list<int>
  %r = torch.aten.adaptive_avg_pool2d %x, %s : !torch.vtensor<[1,3,8,8],f32>, !torch.list<int> -> !torch.vtensor<[1,3,4,4],f32>
  return %r : !torch.vtensor<[1,3,4,4],f32>
}
