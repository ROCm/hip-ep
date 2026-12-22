// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// aten._to_copy is the cast of aten.to.dtype, and aten.pad is hip.pad in the
// mode its string names: constant, reflect, replicate (edge) or circular (wrap).

func.func @to_copy(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f16> {
  %none = torch.constant.none
  %false = torch.constant.bool false
  %dtype = torch.constant.int 5
  %r = torch.aten._to_copy %x, %dtype, %none, %none, %none, %false, %none : !torch.vtensor<[2,3],f32>, !torch.int, !torch.none, !torch.none, !torch.none, !torch.bool, !torch.none -> !torch.vtensor<[2,3],f16>
  return %r : !torch.vtensor<[2,3],f16>
}

// CHECK-LABEL: func.func @to_copy(
// CHECK: hip.cast({{.*}}) ins({{.*}} : tensor<2x3xf32>) outs({{.*}} : tensor<2x3xf16>) {to = 10 : i64} : tensor<2x3xf16>
// CHECK-NOT: torch.

// -----

func.func @pad_constant(%x: !torch.vtensor<[1,3,4],f32>) -> !torch.vtensor<[1,3,6],f32> {
  %m = torch.constant.str "constant"
  %v = torch.constant.float 1.500000e+00
  %i1 = torch.constant.int 1
  %p = torch.prim.ListConstruct %i1, %i1 : (!torch.int, !torch.int) -> !torch.list<int>
  %r = torch.aten.pad %x, %p, %m, %v : !torch.vtensor<[1,3,4],f32>, !torch.list<int>, !torch.str, !torch.float -> !torch.vtensor<[1,3,6],f32>
  return %r : !torch.vtensor<[1,3,6],f32>
}

// CHECK-LABEL: func.func @pad_constant(
// CHECK: hip.pad({{.*}}) ins({{.*}} : tensor<1x3x4xf32>, tensor<6xi64>) outs({{.*}} : tensor<1x3x6xf32>) {static_constant_value = 1.500000e+00 : f32, static_lower_pads = array<i64: 0, 0, 1>} : tensor<1x3x6xf32>
// CHECK-NOT: torch.

// -----

func.func @pad_reflect(%x: !torch.vtensor<[1,3,4],f32>) -> !torch.vtensor<[1,3,6],f32> {
  %m = torch.constant.str "reflect"
  %v = torch.constant.none
  %i1 = torch.constant.int 1
  %p = torch.prim.ListConstruct %i1, %i1 : (!torch.int, !torch.int) -> !torch.list<int>
  %r = torch.aten.pad %x, %p, %m, %v : !torch.vtensor<[1,3,4],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[1,3,6],f32>
  return %r : !torch.vtensor<[1,3,6],f32>
}

// CHECK-LABEL: func.func @pad_reflect(
// CHECK: hip.pad({{.*}}) ins({{.*}} : tensor<1x3x4xf32>, tensor<6xi64>) outs({{.*}} : tensor<1x3x6xf32>) {mode = "reflect", static_lower_pads = array<i64: 0, 0, 1>} : tensor<1x3x6xf32>
// CHECK-NOT: torch.

// -----

func.func @pad_replicate(%x: !torch.vtensor<[1,3,4],f32>) -> !torch.vtensor<[1,3,6],f32> {
  %m = torch.constant.str "replicate"
  %v = torch.constant.none
  %i1 = torch.constant.int 1
  %p = torch.prim.ListConstruct %i1, %i1 : (!torch.int, !torch.int) -> !torch.list<int>
  %r = torch.aten.pad %x, %p, %m, %v : !torch.vtensor<[1,3,4],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[1,3,6],f32>
  return %r : !torch.vtensor<[1,3,6],f32>
}

// CHECK-LABEL: func.func @pad_replicate(
// CHECK: hip.pad({{.*}}) ins({{.*}} : tensor<1x3x4xf32>, tensor<6xi64>) outs({{.*}} : tensor<1x3x6xf32>) {mode = "edge", static_lower_pads = array<i64: 0, 0, 1>} : tensor<1x3x6xf32>
// CHECK-NOT: torch.

// -----

func.func @pad_circular(%x: !torch.vtensor<[1,3,4],f32>) -> !torch.vtensor<[1,3,6],f32> {
  %m = torch.constant.str "circular"
  %v = torch.constant.none
  %i1 = torch.constant.int 1
  %p = torch.prim.ListConstruct %i1, %i1 : (!torch.int, !torch.int) -> !torch.list<int>
  %r = torch.aten.pad %x, %p, %m, %v : !torch.vtensor<[1,3,4],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[1,3,6],f32>
  return %r : !torch.vtensor<[1,3,6],f32>
}

// CHECK-LABEL: func.func @pad_circular(
// CHECK: hip.pad({{.*}}) ins({{.*}} : tensor<1x3x4xf32>, tensor<6xi64>) outs({{.*}} : tensor<1x3x6xf32>) {mode = "wrap", static_lower_pads = array<i64: 0, 0, 1>} : tensor<1x3x6xf32>
// CHECK-NOT: torch.
