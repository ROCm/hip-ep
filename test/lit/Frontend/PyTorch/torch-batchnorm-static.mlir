// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: batchnorm static.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.batch_norm([[CTX]]) ins({{.*}}, {{.*}}, {{.*}}, {{.*}}, {{.*}} : tensor<2x3x4x4xf32>, tensor<3xf32>, tensor<3xf32>, tensor<3xf32>, tensor<3xf32>) outs({{.*}} : tensor<2x3x4x4xf32>) : tensor<2x3x4x4xf32>
// CHECK: return {{.*}} : tensor<2x3x4x4xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%input: !torch.vtensor<[2,3,4,4],f32>, %weight: !torch.vtensor<[3],f32>, %bias: !torch.vtensor<[3],f32>, %mean: !torch.vtensor<[3],f32>, %variance: !torch.vtensor<[3],f32>) -> !torch.vtensor<[2,3,4,4],f32> {
    %training = torch.constant.bool false
    %momentum = torch.constant.float 1.000000e-01
    %eps = torch.constant.float 1.000000e-05
    %out, %save_mean, %save_invstd = torch.aten.native_batch_norm %input, %weight, %bias, %mean, %variance, %training, %momentum, %eps : !torch.vtensor<[2,3,4,4],f32>, !torch.vtensor<[3],f32>, !torch.vtensor<[3],f32>, !torch.vtensor<[3],f32>, !torch.vtensor<[3],f32>, !torch.bool, !torch.float, !torch.float -> !torch.vtensor<[2,3,4,4],f32>, !torch.vtensor<[0],f32>, !torch.vtensor<[0],f32>
    return %out : !torch.vtensor<[2,3,4,4],f32>
  }
}
