// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: group norm.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.group_norm([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<1x4x2x2xf32>, tensor<4xf32>, tensor<4xf32>) outs({{.*}} : tensor<1x4x2x2xf32>) {channels_last = 0 : i64, groups = 2 : i64} : tensor<1x4x2x2xf32>
// CHECK: return {{.*}} : tensor<1x4x2x2xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%input: !torch.vtensor<[1,4,2,2],f32>, %weight: !torch.vtensor<[4],f32>, %bias: !torch.vtensor<[4],f32>) -> !torch.vtensor<[1,4,2,2],f32> {
    %groups = torch.constant.int 2
    %eps = torch.constant.float 1.000000e-05
    %true = torch.constant.bool true
    %out = torch.aten.group_norm %input, %groups, %weight, %bias, %eps, %true : !torch.vtensor<[1,4,2,2],f32>, !torch.int, !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>, !torch.float, !torch.bool -> !torch.vtensor<[1,4,2,2],f32>
    return %out : !torch.vtensor<[1,4,2,2],f32>
  }
}
