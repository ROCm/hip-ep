// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// CHECK-LABEL: func.func @relu6
// CHECK: hip.where
// CHECK-NOT: torch.aten
func.func @relu6(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %r = torch.aten.relu6 %x : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}

// -----

// CHECK-LABEL: func.func @square
// CHECK: hip.mul
// CHECK-NOT: torch.aten
func.func @square(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %r = torch.aten.square %x : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}

// -----

// CHECK-LABEL: func.func @rad2deg
// CHECK: hip.constant
// CHECK: hip.mul
// CHECK-NOT: torch.aten
func.func @rad2deg(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %r = torch.aten.rad2deg %x : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}

// -----

// CHECK-LABEL: func.func @round_decimals0
// CHECK: hip.round
// CHECK-NOT: torch.aten
func.func @round_decimals0(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %d = torch.constant.int 0
  %r = torch.aten.round.decimals %x, %d : !torch.vtensor<[2,3],f32>, !torch.int -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}

// -----

// CHECK-LABEL: func.func @clamp_min
// CHECK: hip.where
// CHECK-NOT: torch.aten
func.func @clamp_min(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %lo = torch.constant.float -5.000000e-01
  %r = torch.aten.clamp_min %x, %lo : !torch.vtensor<[2,3],f32>, !torch.float -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}

// -----

// CHECK-LABEL: func.func @prelu_channel
// CHECK: tensor.expand_shape
// CHECK: hip.prelu
// CHECK-NOT: torch.aten
func.func @prelu_channel(%x: !torch.vtensor<[2,4,3],f32>, %w: !torch.vtensor<[4],f32>) -> !torch.vtensor<[2,4,3],f32> {
  %r = torch.aten.prelu %x, %w : !torch.vtensor<[2,4,3],f32>, !torch.vtensor<[4],f32> -> !torch.vtensor<[2,4,3],f32>
  return %r : !torch.vtensor<[2,4,3],f32>
}

// -----

// CHECK-LABEL: func.func @new_zeros
// CHECK: hip.constant {value = dense<0.000000e+00> : tensor<2x3xf32>}
// CHECK-NOT: torch.aten
func.func @new_zeros(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[2,3],f32> {
  %c2 = torch.constant.int 2
  %c3 = torch.constant.int 3
  %size = torch.prim.ListConstruct %c2, %c3 : (!torch.int, !torch.int) -> !torch.list<int>
  %none = torch.constant.none
  %false = torch.constant.bool false
  %r = torch.aten.new_zeros %x, %size, %none, %none, %none, %false : !torch.vtensor<[4],f32>, !torch.list<int>, !torch.none, !torch.none, !torch.none, !torch.bool -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}

// -----

// CHECK-LABEL: func.func @new_full
// CHECK: hip.constant {value = dense<7.000000e+00> : tensor<3xf32>}
func.func @new_full(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[3],f32> {
  %c3 = torch.constant.int 3
  %size = torch.prim.ListConstruct %c3 : (!torch.int) -> !torch.list<int>
  %v = torch.constant.float 7.000000e+00
  %none = torch.constant.none
  %false = torch.constant.bool false
  %r = torch.aten.new_full %x, %size, %v, %none, %none, %none, %false : !torch.vtensor<[4],f32>, !torch.list<int>, !torch.float, !torch.none, !torch.none, !torch.none, !torch.bool -> !torch.vtensor<[3],f32>
  return %r : !torch.vtensor<[3],f32>
}
