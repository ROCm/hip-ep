// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// min over the whole tensor is one reduction over every axis.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x3xf32>) -> tensor<f32>
// CHECK: [[OUT:%.*]] = hip.reduce_min([[CTX]]) ins([[IN]], {{.*}} : tensor<2x3xf32>, tensor<2xi64>) outs({{.*}} : tensor<f32>) {keepdims = 0 : i64, reduced_axes = array<i64: 0, 1>} : tensor<f32>
// CHECK: return [[OUT]] : tensor<f32>
// CHECK-NOT: torch.

module {
  func.func @main(%input: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[],f32> {
    %result = torch.aten.min %input : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[],f32>
    return %result : !torch.vtensor<[],f32>
  }
}
