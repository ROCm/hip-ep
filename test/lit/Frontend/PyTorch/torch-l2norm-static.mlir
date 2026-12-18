// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// linalg_vector_norm with ord 2 reduces the normalized last axis.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x3xf32>) -> tensor<2xf32>
// CHECK: [[OUT:%.*]] = hip.reduce_l2([[CTX]]) ins([[IN]], {{.*}} : tensor<2x3xf32>, tensor<1xi64>) outs({{.*}} : tensor<2xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<2xf32>
// CHECK: return [[OUT]] : tensor<2xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%input: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2],f32> {
    %ord = torch.constant.int 2
    %axis = torch.constant.int -1
    %dims = torch.prim.ListConstruct %axis : (!torch.int) -> !torch.list<int>
    %keep = torch.constant.bool false
    %none = torch.constant.none
    %out = torch.aten.linalg_vector_norm %input, %ord, %dims, %keep, %none : !torch.vtensor<[2,3],f32>, !torch.int, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[2],f32>
    return %out : !torch.vtensor<[2],f32>
  }
}
