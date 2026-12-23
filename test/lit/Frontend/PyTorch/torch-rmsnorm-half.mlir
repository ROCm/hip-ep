// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// FP16 RMSNorm with an FP16 weight lowers like FP32: the kernel accumulates the
// mean square in FP32 as PyTorch does for half inputs.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.rms_norm([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x3xf16>, tensor<3xf16>) outs({{.*}} : tensor<2x3xf16>) {axis = 1 : i64, epsilon = 9.99999974E-6 : f32, stash_type = 1 : i64} : tensor<2x3xf16>
// CHECK: return {{.*}} : tensor<2x3xf16>
// CHECK-NOT: torch.

module {
  func.func @main(%input: !torch.vtensor<[2,3],f16>, %weight: !torch.vtensor<[3],f16>) -> !torch.vtensor<[2,3],f16> {
    %three = torch.constant.int 3
    %shape = torch.prim.ListConstruct %three : (!torch.int) -> !torch.list<int>
    %eps = torch.constant.float 1.000000e-05
    %out = torch.aten.rms_norm %input, %shape, %weight, %eps : !torch.vtensor<[2,3],f16>, !torch.list<int>, !torch.vtensor<[3],f16>, !torch.float -> !torch.vtensor<[2,3],f16>
    return %out : !torch.vtensor<[2,3],f16>
  }
}
