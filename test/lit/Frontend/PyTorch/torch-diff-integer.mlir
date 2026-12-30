// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: diff integer.
// CHECK-LABEL: func.func @positions(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.concat([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x1xi64>, tensor<1x6xi64>) outs({{.*}} : tensor<1x7xi64>) {axis = 1 : i64} : tensor<1x7xi64>
// CHECK: hip.sub([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x6xi64>, tensor<1x6xi64>) outs({{.*}} : tensor<1x6xi64>) : tensor<1x6xi64>
// CHECK: return {{.*}} : tensor<1x6xi64>
// CHECK-NOT: torch.

module {
  func.func @positions(%x: !torch.vtensor<[1,6],si64>, %pre: !torch.vtensor<[1,1],si64>) -> !torch.vtensor<[1,6],si64> {
    %none = torch.constant.none
    %n = torch.constant.int 1
    %dim = torch.constant.int -1
    %out = torch.operator "torch.aten.diff"(%x, %n, %dim, %pre, %none) : (!torch.vtensor<[1,6],si64>, !torch.int, !torch.int, !torch.vtensor<[1,1],si64>, !torch.none) -> !torch.vtensor<[1,6],si64>
    return %out : !torch.vtensor<[1,6],si64>
  }
}
