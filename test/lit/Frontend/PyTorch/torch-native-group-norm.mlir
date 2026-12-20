// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// aten.native_group_norm, the form an exported program keeps when the op is not
// decomposed, lowers like aten.group_norm when its mean and inverse std are
// unused.

// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.group_norm([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<1x512x40xf32>, tensor<512xf32>, tensor<512xf32>) outs({{.*}} : tensor<1x512x40xf32>) {channels_last = 0 : i64, groups = 512 : i64} : tensor<1x512x40xf32>
// CHECK: return {{.*}} : tensor<1x512x40xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%input: !torch.vtensor<[1,512,40],f32>, %weight: !torch.vtensor<[512],f32>, %bias: !torch.vtensor<[512],f32>) -> !torch.vtensor<[1,512,40],f32> {
    %n = torch.constant.int 1
    %c = torch.constant.int 512
    %hxw = torch.constant.int 40
    %groups = torch.constant.int 512
    %eps = torch.constant.float 1.000000e-05
    %out, %mean, %rstd = torch.aten.native_group_norm %input, %weight, %bias, %n, %c, %hxw, %groups, %eps : !torch.vtensor<[1,512,40],f32>, !torch.vtensor<[512],f32>, !torch.vtensor<[512],f32>, !torch.int, !torch.int, !torch.int, !torch.int, !torch.float -> !torch.vtensor<[1,512,40],f32>, !torch.vtensor<[1,512],f32>, !torch.vtensor<[1,512],f32>
    return %out : !torch.vtensor<[1,512,40],f32>
  }
}
