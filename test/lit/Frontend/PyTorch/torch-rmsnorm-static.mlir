// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: rmsnorm static.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.rms_norm([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x3xf32>, tensor<3xf32>) outs({{.*}} : tensor<2x3xf32>) {axis = 1 : i64, epsilon = 9.99999974E-6 : f32, stash_type = 1 : i64} : tensor<2x3xf32>
// CHECK: return {{.*}} : tensor<2x3xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%input: !torch.vtensor<[2,3],f32>, %weight: !torch.vtensor<[3],f32>) -> !torch.vtensor<[2,3],f32> {
    %three = torch.constant.int 3
    %shape = torch.prim.ListConstruct %three : (!torch.int) -> !torch.list<int>
    %eps = torch.constant.float 1.000000e-05
    %out = torch.aten.rms_norm %input, %shape, %weight, %eps : !torch.vtensor<[2,3],f32>, !torch.list<int>, !torch.vtensor<[3],f32>, !torch.float -> !torch.vtensor<[2,3],f32>
    return %out : !torch.vtensor<[2,3],f32>
  }
}
