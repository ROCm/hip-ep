// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: concat.
// CHECK-LABEL: func.func @neg_dim(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.concat([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x3xf32>, tensor<2x3xf32>) outs({{.*}} : tensor<2x6xf32>) {axis = 1 : i64} : tensor<2x6xf32>
// CHECK: return {{.*}} : tensor<2x6xf32>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @unprefixed(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.concat([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x3xf32>, tensor<2x3xf32>) outs({{.*}} : tensor<4x3xf32>) {axis = 0 : i64} : tensor<4x3xf32>
// CHECK: return {{.*}} : tensor<4x3xf32>
// CHECK-NOT: torch.

module {
  func.func @neg_dim(%a: !torch.vtensor<[2,3],f32>, %b: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,6],f32> {
    %dim = torch.constant.int -1
    %list = torch.prim.ListConstruct %a, %b : (!torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>) -> !torch.list<vtensor>
    %out = torch.operator "torch.aten.concat"(%list, %dim) : (!torch.list<vtensor>, !torch.int) -> !torch.vtensor<[2,6],f32>
    return %out : !torch.vtensor<[2,6],f32>
  }
  func.func @unprefixed(%a: !torch.vtensor<[2,3],f32>, %b: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[4,3],f32> {
    %dim = torch.constant.int 0
    %list = torch.prim.ListConstruct %a, %b : (!torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>) -> !torch.list<vtensor>
    %out = torch.operator "aten.concat"(%list, %dim) : (!torch.list<vtensor>, !torch.int) -> !torch.vtensor<[4,3],f32>
    return %out : !torch.vtensor<[4,3],f32>
  }
}
