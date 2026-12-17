// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: linear.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.gemm([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<2x3xf32>, tensor<4x3xf32>, tensor<4xf32>) outs({{.*}} : tensor<2x4xf32>) {transB = 1 : i64} : tensor<2x4xf32>
// CHECK: return {{.*}} : tensor<2x4xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%input: !torch.vtensor<[2,3],f32>, %weight: !torch.vtensor<[4,3],f32>, %bias: !torch.vtensor<[4],f32>) -> !torch.vtensor<[2,4],f32> {
    %result = torch.aten.linear %input, %weight, %bias : !torch.vtensor<[2,3],f32>, !torch.vtensor<[4,3],f32>, !torch.vtensor<[4],f32> -> !torch.vtensor<[2,4],f32>
    return %result : !torch.vtensor<[2,4],f32>
  }
}
