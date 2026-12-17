// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// amax and amin become one reduction over the listed axis.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x3xf32>) -> (tensor<2xf32>, tensor<2xf32>)
// CHECK: [[MAX:%.*]] = hip.reduce_max([[CTX]]) ins([[IN]], {{.*}} : tensor<2x3xf32>, tensor<1xi64>) outs({{.*}} : tensor<2xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<2xf32>
// CHECK: [[MIN:%.*]] = hip.reduce_min([[CTX]]) ins([[IN]], {{.*}} : tensor<2x3xf32>, tensor<1xi64>) outs({{.*}} : tensor<2xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<2xf32>
// CHECK: return [[MAX]], [[MIN]] : tensor<2xf32>, tensor<2xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%input: !torch.vtensor<[2,3],f32>) -> (!torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>) {
    %one = torch.constant.int 1
    %false = torch.constant.bool false
    %axes = torch.prim.ListConstruct %one : (!torch.int) -> !torch.list<int>
    %max = torch.aten.amax %input, %axes, %false : !torch.vtensor<[2,3],f32>, !torch.list<int>, !torch.bool -> !torch.vtensor<[2],f32>
    %min = torch.aten.amin %input, %axes, %false : !torch.vtensor<[2,3],f32>, !torch.list<int>, !torch.bool -> !torch.vtensor<[2],f32>
    return %max, %min : !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>
  }
}
