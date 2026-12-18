// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: topk full static.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.constant {value = dense<257> : tensor<i64>} : tensor<i64>
// CHECK: hip.top_k([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x257xf32>, tensor<i64>) outs({{.*}}, {{.*}} : tensor<2x257xf32>, tensor<2x257xi64>) {axis = 1 : i64, k_value = 257 : i64, largest = false} : tensor<2x257xf32>, tensor<2x257xi64>
// CHECK: hip.reverse([[CTX]]) ins({{.*}} : tensor<2x257xf32>) outs({{.*}} : tensor<2x257xf32>) {axes = [1]} : tensor<2x257xf32>
// CHECK: hip.reverse([[CTX]]) ins({{.*}} : tensor<2x257xi64>) outs({{.*}} : tensor<2x257xi64>) {axes = [1]} : tensor<2x257xi64>
// CHECK: return {{.*}}, {{.*}} : tensor<2x257xf32>, tensor<2x257xi64>
// CHECK-NOT: torch.

module {
  func.func @main(%input: !torch.vtensor<[2,257],f32>) -> (!torch.vtensor<[2,257],f32>, !torch.vtensor<[2,257],si64>) {
    %k = torch.constant.int 257
    %axis = torch.constant.int -1
    %largest = torch.constant.bool true
    %sorted = torch.constant.bool true
    %values, %indices = torch.aten.topk %input, %k, %axis, %largest, %sorted : !torch.vtensor<[2,257],f32>, !torch.int, !torch.int, !torch.bool, !torch.bool -> !torch.vtensor<[2,257],f32>, !torch.vtensor<[2,257],si64>
    return %values, %indices : !torch.vtensor<[2,257],f32>, !torch.vtensor<[2,257],si64>
  }
}
