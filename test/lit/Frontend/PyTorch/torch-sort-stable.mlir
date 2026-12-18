// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: sort stable.
// CHECK-LABEL: func.func @sort_stable_false(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.constant {value = dense<257> : tensor<i64>} : tensor<i64>
// CHECK: hip.top_k([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x257xf32>, tensor<i64>) outs({{.*}}, {{.*}} : tensor<2x257xf32>, tensor<2x257xi64>) {axis = 1 : i64, k_value = 257 : i64, largest = false} : tensor<2x257xf32>, tensor<2x257xi64>
// CHECK: return {{.*}}, {{.*}} : tensor<2x257xf32>, tensor<2x257xi64>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @sort_stable_none(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.constant {value = dense<300> : tensor<i64>} : tensor<i64>
// CHECK: hip.top_k([[CTX]]) ins({{.*}}, {{.*}} : tensor<3x300xf16>, tensor<i64>) outs({{.*}}, {{.*}} : tensor<3x300xf16>, tensor<3x300xi64>) {axis = 1 : i64, k_value = 300 : i64, largest = false} : tensor<3x300xf16>, tensor<3x300xi64>
// CHECK: hip.reverse([[CTX]]) ins({{.*}} : tensor<3x300xf16>) outs({{.*}} : tensor<3x300xf16>) {axes = [1]} : tensor<3x300xf16>
// CHECK: hip.reverse([[CTX]]) ins({{.*}} : tensor<3x300xi64>) outs({{.*}} : tensor<3x300xi64>) {axes = [1]} : tensor<3x300xi64>
// CHECK: return {{.*}}, {{.*}} : tensor<3x300xf16>, tensor<3x300xi64>
// CHECK-NOT: torch.

module {
  func.func @sort_stable_false(%x: !torch.vtensor<[2,257],f32>) -> (!torch.vtensor<[2,257],f32>, !torch.vtensor<[2,257],si64>) {
    %stable = torch.constant.bool false
    %dim = torch.constant.int -1
    %desc = torch.constant.bool false
    %values, %indices = torch.operator "torch.aten.sort.stable"(%x, %stable, %dim, %desc) : (!torch.vtensor<[2,257],f32>, !torch.bool, !torch.int, !torch.bool) -> (!torch.vtensor<[2,257],f32>, !torch.vtensor<[2,257],si64>)
    return %values, %indices : !torch.vtensor<[2,257],f32>, !torch.vtensor<[2,257],si64>
  }
  func.func @sort_stable_none(%x: !torch.vtensor<[3,300],f16>) -> (!torch.vtensor<[3,300],f16>, !torch.vtensor<[3,300],si64>) {
    %stable = torch.constant.none
    %dim = torch.constant.int -1
    %desc = torch.constant.bool true
    %values, %indices = torch.operator "torch.aten.sort.stable"(%x, %stable, %dim, %desc) : (!torch.vtensor<[3,300],f16>, !torch.none, !torch.int, !torch.bool) -> (!torch.vtensor<[3,300],f16>, !torch.vtensor<[3,300],si64>)
    return %values, %indices : !torch.vtensor<[3,300],f16>, !torch.vtensor<[3,300],si64>
  }
}
