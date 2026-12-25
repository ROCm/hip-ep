// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// eps=None means the machine epsilon of PyTorch's computation type, which is
// FP32 for FP16 inputs as well.
// CHECK-LABEL: func.func @float(
// CHECK: hip.rms_norm({{.*}}) ins({{.*}}, {{.*}} : tensor<2x3xf32>, tensor<3xf32>) outs({{.*}} : tensor<2x3xf32>) {axis = 1 : i64, epsilon = 1.1920929E-7 : f32, stash_type = 1 : i64} : tensor<2x3xf32>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @half(
// CHECK: hip.rms_norm({{.*}}) ins({{.*}}, {{.*}} : tensor<2x3xf16>, tensor<3xf16>) outs({{.*}} : tensor<2x3xf16>) {axis = 1 : i64, epsilon = 1.1920929E-7 : f32, stash_type = 1 : i64} : tensor<2x3xf16>
// CHECK-NOT: torch.

module {
  func.func @float(%input: !torch.vtensor<[2,3],f32>, %weight: !torch.vtensor<[3],f32>) -> !torch.vtensor<[2,3],f32> {
    %three = torch.constant.int 3
    %shape = torch.prim.ListConstruct %three : (!torch.int) -> !torch.list<int>
    %none = torch.constant.none
    %out = torch.aten.rms_norm %input, %shape, %weight, %none : !torch.vtensor<[2,3],f32>, !torch.list<int>, !torch.vtensor<[3],f32>, !torch.none -> !torch.vtensor<[2,3],f32>
    return %out : !torch.vtensor<[2,3],f32>
  }

  func.func @half(%input: !torch.vtensor<[2,3],f16>, %weight: !torch.vtensor<[3],f16>) -> !torch.vtensor<[2,3],f16> {
    %three = torch.constant.int 3
    %shape = torch.prim.ListConstruct %three : (!torch.int) -> !torch.list<int>
    %none = torch.constant.none
    %out = torch.aten.rms_norm %input, %shape, %weight, %none : !torch.vtensor<[2,3],f16>, !torch.list<int>, !torch.vtensor<[3],f16>, !torch.none -> !torch.vtensor<[2,3],f16>
    return %out : !torch.vtensor<[2,3],f16>
  }
}
