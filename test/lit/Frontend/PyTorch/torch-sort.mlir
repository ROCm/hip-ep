// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: sort.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.constant {value = dense<17821> : tensor<i64>} : tensor<i64>
// CHECK: hip.top_k([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x17821xf32>, tensor<i64>) outs({{.*}}, {{.*}} : tensor<1x17821xf32>, tensor<1x17821xi64>) {axis = 1 : i64, k_value = 17821 : i64, largest = false} : tensor<1x17821xf32>, tensor<1x17821xi64>
// CHECK: hip.reverse([[CTX]]) ins({{.*}} : tensor<1x17821xf32>) outs({{.*}} : tensor<1x17821xf32>) {axes = [1]} : tensor<1x17821xf32>
// CHECK: hip.reverse([[CTX]]) ins({{.*}} : tensor<1x17821xi64>) outs({{.*}} : tensor<1x17821xi64>) {axes = [1]} : tensor<1x17821xi64>
// CHECK: return {{.*}}, {{.*}} : tensor<1x17821xf32>, tensor<1x17821xi64>
// CHECK-NOT: torch.

module {
  func.func @main(%scores: !torch.vtensor<[1,17821],f32>) -> (!torch.vtensor<[1,17821],f32>, !torch.vtensor<[1,17821],si64>) {
    %lastAxis = torch.constant.int -1
    %descending = torch.constant.bool true
    %values, %indices = torch.aten.sort %scores, %lastAxis, %descending : !torch.vtensor<[1,17821],f32>, !torch.int, !torch.bool -> !torch.vtensor<[1,17821],f32>, !torch.vtensor<[1,17821],si64>
    return %values, %indices : !torch.vtensor<[1,17821],f32>, !torch.vtensor<[1,17821],si64>
  }
}
