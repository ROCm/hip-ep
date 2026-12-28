// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A layer norm without elementwise affine parameters has neither weight nor
// bias. Its scale is one, so it lowers with a constant weight of ones.

// CHECK-LABEL: func.func @no_affine(
// CHECK: [[ONES:%.+]] = hip.constant {value = dense<1.000000e+00> : tensor<8xf32>} : tensor<8xf32>
// CHECK: hip.layer_norm({{.*}}) ins({{.*}}, [[ONES]] : tensor<2x4x8xf32>, tensor<8xf32>) outs({{.*}} : tensor<2x4x8xf32>) {axis = 2 : i64} : tensor<2x4x8xf32>
// CHECK-NOT: torch.
module {
  func.func @no_affine(%input: !torch.vtensor<[2,4,8],f32>) -> !torch.vtensor<[2,4,8],f32> {
    %eight = torch.constant.int 8
    %shape = torch.prim.ListConstruct %eight : (!torch.int) -> !torch.list<int>
    %none = torch.constant.none
    %eps = torch.constant.float 1.000000e-05
    %out, %mean, %rstd = torch.aten.native_layer_norm %input, %shape, %none, %none, %eps : !torch.vtensor<[2,4,8],f32>, !torch.list<int>, !torch.none, !torch.none, !torch.float -> !torch.vtensor<[2,4,8],f32>, !torch.vtensor<[2,4,1],f32>, !torch.vtensor<[2,4,1],f32>
    return %out : !torch.vtensor<[2,4,8],f32>
  }
}
