// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: copy compare.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.constant {value = dense<[2, 3]> : tensor<2xi64>} : tensor<2xi64>
// CHECK: hip.expand([[CTX]]) ins({{.*}}, {{.*}} : tensor<3xf32>, tensor<2xi64>) outs({{.*}} : tensor<2x3xf32>) : tensor<2x3xf32>
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<3xi64>) outs({{.*}} : tensor<3xf32>) {to = 1 : i64} : tensor<3xf32>
// CHECK: hip.constant {value = dense<1.500000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<3xf32>, tensor<f32>) outs({{.*}} : tensor<3xi1>) : tensor<3xi1>
// CHECK: return {{.*}}, {{.*}} : tensor<2x3xf32>, tensor<3xi1>
// CHECK-NOT: torch.

module {
  func.func @main(%dst: !torch.vtensor<[2,3],f32>, %src: !torch.vtensor<[3],f32>, %ints: !torch.vtensor<[3],si64>) -> (!torch.vtensor<[2,3],f32>, !torch.vtensor<[3],i1>) {
    %false = torch.constant.bool false
    %threshold = torch.constant.float 1.500000e+00
    %copy = torch.aten.copy %dst, %src, %false : !torch.vtensor<[2,3],f32>, !torch.vtensor<[3],f32>, !torch.bool -> !torch.vtensor<[2,3],f32>
    %less = torch.aten.lt.Scalar %ints, %threshold : !torch.vtensor<[3],si64>, !torch.float -> !torch.vtensor<[3],i1>
    return %copy, %less : !torch.vtensor<[2,3],f32>, !torch.vtensor<[3],i1>
  }
}
