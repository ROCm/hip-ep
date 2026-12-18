// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: diff.
// CHECK-LABEL: func.func @last(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.sub([[CTX]]) ins({{.*}}, {{.*}} : tensor<4x4xf32>, tensor<4x4xf32>) outs({{.*}} : tensor<4x4xf32>) : tensor<4x4xf32>
// CHECK: return {{.*}} : tensor<4x4xf32>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @padded(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.concat([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<1xf32>, tensor<6xf32>, tensor<2xf32>) outs({{.*}} : tensor<9xf32>) {axis = 0 : i64} : tensor<9xf32>
// CHECK: hip.sub([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
// CHECK: hip.sub([[CTX]]) ins({{.*}}, {{.*}} : tensor<7xf32>, tensor<7xf32>) outs({{.*}} : tensor<7xf32>) : tensor<7xf32>
// CHECK: return {{.*}} : tensor<7xf32>
// CHECK-NOT: torch.

module {
  func.func @last(%x: !torch.vtensor<[4,5],f32>) -> !torch.vtensor<[4,4],f32> {
    %none = torch.constant.none
    %n = torch.constant.int 1
    %dim = torch.constant.int -1
    %out = torch.operator "torch.aten.diff"(%x, %n, %dim, %none, %none) : (!torch.vtensor<[4,5],f32>, !torch.int, !torch.int, !torch.none, !torch.none) -> !torch.vtensor<[4,4],f32>
    return %out : !torch.vtensor<[4,4],f32>
  }
  func.func @padded(%x: !torch.vtensor<[6],f32>, %pre: !torch.vtensor<[1],f32>, %post: !torch.vtensor<[2],f32>) -> !torch.vtensor<[7],f32> {
    %n = torch.constant.int 2
    %dim = torch.constant.int 0
    %out = torch.operator "torch.aten.diff"(%x, %n, %dim, %pre, %post) : (!torch.vtensor<[6],f32>, !torch.int, !torch.int, !torch.vtensor<[1],f32>, !torch.vtensor<[2],f32>) -> !torch.vtensor<[7],f32>
    return %out : !torch.vtensor<[7],f32>
  }
}
