// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

module {
  // CHECK-LABEL: func.func @main(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x3x4xf32>) -> tensor<2x3xf32>
  // CHECK: [[OUT:%.*]] = hip.reduce_mean([[CTX]]) ins([[IN]], {{.*}} : tensor<2x3x4xf32>, tensor<1xi64>) outs({{.*}} : tensor<2x3xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 2>} : tensor<2x3xf32>
  // CHECK: return [[OUT]] : tensor<2x3xf32>
  // CHECK-NOT: torch.
  func.func @main(%input: !torch.vtensor<[2,3,4],f32>) -> !torch.vtensor<[2,3],f32> {
    %axis = torch.constant.int 2
    %false = torch.constant.bool false
    %none = torch.constant.none
    %axes = torch.prim.ListConstruct %axis : (!torch.int) -> !torch.list<int>
    %out = torch.aten.mean.dim %input, %axes, %false, %none : !torch.vtensor<[2,3,4],f32>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[2,3],f32>
    return %out : !torch.vtensor<[2,3],f32>
  }
  // An empty dim list reduces every axis.
  // CHECK-LABEL: func.func @mean_all(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x3xf32>) -> tensor<f32>
  // CHECK: [[OUT:%.*]] = hip.reduce_mean([[CTX]]) ins([[IN]], {{.*}} : tensor<2x3xf32>, tensor<2xi64>) outs({{.*}} : tensor<f32>) {keepdims = 0 : i64, reduced_axes = array<i64: 0, 1>} : tensor<f32>
  // CHECK: return [[OUT]] : tensor<f32>
  // CHECK-NOT: torch.
  func.func @mean_all(%input: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[],f32> {
    %false = torch.constant.bool false
    %none = torch.constant.none
    %axes = torch.prim.ListConstruct : () -> !torch.list<int>
    %mean = torch.aten.mean.dim %input, %axes, %false, %none : !torch.vtensor<[2,3],f32>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[],f32>
    return %mean : !torch.vtensor<[],f32>
  }
}
