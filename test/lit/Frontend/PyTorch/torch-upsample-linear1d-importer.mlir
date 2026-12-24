// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: upsample linear1d importer.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.resize([[CTX]]) ins({{.*}} : tensor<1x1x4xf32>) outs({{.*}} : tensor<1x1x2xf32>) {coord_transform = 0 : i64, mode = 1 : i64, nearest_mode = 0 : i64} : tensor<1x1x2xf32>
// CHECK: return {{.*}} : tensor<1x1x2xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%y: !torch.vtensor<[1,1,4],f32>) -> !torch.vtensor<[1,1,2],f32> {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %two = torch.constant.int 2
    %size = torch.prim.ListConstruct %two : (!torch.int) -> !torch.list<int>
    %linear = torch.operator "torch.aten.upsample_linear1d.vec"(%y, %size, %false, %none) : (!torch.vtensor<[1,1,4],f32>, !torch.list<int>, !torch.bool, !torch.none) -> !torch.vtensor<[1,1,2],f32>
    return %linear : !torch.vtensor<[1,1,2],f32>
  }
}
