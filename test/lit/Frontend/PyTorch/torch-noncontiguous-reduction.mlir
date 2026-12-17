// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

module {
  // Axes 0 and 2 are not one run, so each run reduces separately with the
  // reduced axes kept as size one, and a collapse drops them at the end.
  // CHECK-LABEL: func.func @main(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x3x4xf32>) -> tensor<3xf32>
  // CHECK: [[R0:%.*]] = hip.reduce_sum([[CTX]]) ins([[IN]], {{.*}} : tensor<2x3x4xf32>, tensor<1xi64>) outs({{.*}} : tensor<1x3x4xf32>) {reduced_axes = array<i64: 0>} : tensor<1x3x4xf32>
  // CHECK: [[R2:%.*]] = hip.reduce_sum([[CTX]]) ins([[R0]], {{.*}} : tensor<1x3x4xf32>, tensor<1xi64>) outs({{.*}} : tensor<1x3x1xf32>) {reduced_axes = array<i64: 2>} : tensor<1x3x1xf32>
  // CHECK: [[OUT:%.*]] = tensor.collapse_shape [[R2]] {{\[\[}}0, 1, 2{{\]\]}} : tensor<1x3x1xf32> into tensor<3xf32>
  // CHECK: return [[OUT]] : tensor<3xf32>
  // CHECK-NOT: torch.
  func.func @main(%input: !torch.vtensor<[2,3,4],f32>) -> !torch.vtensor<[3],f32> {
    %zero = torch.constant.int 0
    %two = torch.constant.int 2
    %false = torch.constant.bool false
    %none = torch.constant.none
    %axes = torch.prim.ListConstruct %zero, %two : (!torch.int, !torch.int) -> !torch.list<int>
    %sum = torch.aten.sum.dim_IntList %input, %axes, %false, %none : !torch.vtensor<[2,3,4],f32>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[3],f32>
    return %sum : !torch.vtensor<[3],f32>
  }
  // An integer sum keeps its i64 element type.
  // CHECK-LABEL: func.func @sum_all(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<4xi64>) -> tensor<i64>
  // CHECK: [[OUT:%.*]] = hip.reduce_sum([[CTX]]) ins([[IN]], {{.*}} : tensor<4xi64>, tensor<1xi64>) outs({{.*}} : tensor<i64>) {keepdims = 0 : i64, reduced_axes = array<i64: 0>} : tensor<i64>
  // CHECK: return [[OUT]] : tensor<i64>
  // CHECK-NOT: torch.
  func.func @sum_all(%input: !torch.vtensor<[4],si64>) -> !torch.vtensor<[],si64> {
    %false = torch.constant.bool false
    %none = torch.constant.none
    %axes = torch.prim.ListConstruct : () -> !torch.list<int>
    %sum = torch.aten.sum.dim_IntList %input, %axes, %false, %none : !torch.vtensor<[4],si64>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[],si64>
    return %sum : !torch.vtensor<[],si64>
  }
}
