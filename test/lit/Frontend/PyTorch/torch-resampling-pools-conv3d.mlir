// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// CHECK-LABEL: func.func @conv3d
// CHECK: hip.conv
// CHECK-SAME: kernel_shape = [3, 3, 3]
// CHECK-SAME: pads = [1, 1, 1, 1, 1, 1]
// CHECK-NOT: torch.aten
func.func @conv3d(%x: !torch.vtensor<[1,2,4,6,6],f32>, %w: !torch.vtensor<[3,2,3,3,3],f32>) -> !torch.vtensor<[1,3,4,6,6],f32> {
  %n = torch.constant.none
  %g = torch.constant.int 1
  %sc0 = torch.constant.int 1
  %sc1 = torch.constant.int 1
  %sc2 = torch.constant.int 1
  %s = torch.prim.ListConstruct %sc0, %sc1, %sc2 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %pc0 = torch.constant.int 1
  %pc1 = torch.constant.int 1
  %pc2 = torch.constant.int 1
  %p = torch.prim.ListConstruct %pc0, %pc1, %pc2 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %dc0 = torch.constant.int 1
  %dc1 = torch.constant.int 1
  %dc2 = torch.constant.int 1
  %d = torch.prim.ListConstruct %dc0, %dc1, %dc2 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %r = torch.aten.conv3d %x, %w, %n, %s, %p, %d, %g : !torch.vtensor<[1,2,4,6,6],f32>, !torch.vtensor<[3,2,3,3,3],f32>, !torch.none, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.int -> !torch.vtensor<[1,3,4,6,6],f32>
  return %r : !torch.vtensor<[1,3,4,6,6],f32>
}

// -----

// CHECK-LABEL: func.func @avg_pool3d
// CHECK: hip.pool
// CHECK-SAME: kernel_shape = [2, 2, 2]
// CHECK-NOT: torch.aten
func.func @avg_pool3d(%x: !torch.vtensor<[1,2,4,6,6],f32>) -> !torch.vtensor<[1,2,2,3,3],f32> {
  %n = torch.constant.none
  %f = torch.constant.bool false
  %t = torch.constant.bool true
  %kc0 = torch.constant.int 2
  %kc1 = torch.constant.int 2
  %kc2 = torch.constant.int 2
  %k = torch.prim.ListConstruct %kc0, %kc1, %kc2 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %pc0 = torch.constant.int 0
  %pc1 = torch.constant.int 0
  %pc2 = torch.constant.int 0
  %p = torch.prim.ListConstruct %pc0, %pc1, %pc2 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %r = torch.aten.avg_pool3d %x, %k, %k, %p, %f, %t, %n : !torch.vtensor<[1,2,4,6,6],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,2,2,3,3],f32>
  return %r : !torch.vtensor<[1,2,2,3,3],f32>
}

// -----

// CHECK-LABEL: func.func @adaptive_avg_pool1d
// CHECK: hip.pool
// CHECK-SAME: kernel_shape = [4]
// CHECK-NOT: torch.aten
func.func @adaptive_avg_pool1d(%x: !torch.vtensor<[2,4,16],f32>) -> !torch.vtensor<[2,4,4],f32> {
  %oc0 = torch.constant.int 4
  %o = torch.prim.ListConstruct %oc0 : (!torch.int) -> !torch.list<int>
  %r = torch.aten.adaptive_avg_pool1d %x, %o : !torch.vtensor<[2,4,16],f32>, !torch.list<int> -> !torch.vtensor<[2,4,4],f32>
  return %r : !torch.vtensor<[2,4,4],f32>
}

// -----

// CHECK-LABEL: func.func @adaptive_max_pool2d_fp32
// CHECK: hip.pool
// CHECK-SAME: kernel_shape = [2, 2]
// CHECK-NOT: torch.aten
func.func @adaptive_max_pool2d_fp32(%x: !torch.vtensor<[2,4,8,8],f32>) -> !torch.vtensor<[2,4,4,4],f32> {
  %oc0 = torch.constant.int 4
  %oc1 = torch.constant.int 4
  %o = torch.prim.ListConstruct %oc0, %oc1 : (!torch.int, !torch.int) -> !torch.list<int>
  %r, %i = torch.aten.adaptive_max_pool2d %x, %o : !torch.vtensor<[2,4,8,8],f32>, !torch.list<int> -> !torch.vtensor<[2,4,4,4],f32>, !torch.vtensor<[2,4,4,4],si64>
  return %r : !torch.vtensor<[2,4,4,4],f32>
}

// -----

// CHECK-LABEL: func.func @pixel_unshuffle
// CHECK: tensor.expand_shape
// CHECK: hip.transpose
// CHECK: tensor.collapse_shape
// CHECK-NOT: torch.aten
func.func @pixel_unshuffle(%x: !torch.vtensor<[1,2,8,8],f32>) -> !torch.vtensor<[1,8,4,4],f32> {
  %r2 = torch.constant.int 2
  %r = torch.aten.pixel_unshuffle %x, %r2 : !torch.vtensor<[1,2,8,8],f32>, !torch.int -> !torch.vtensor<[1,8,4,4],f32>
  return %r : !torch.vtensor<[1,8,4,4],f32>
}
