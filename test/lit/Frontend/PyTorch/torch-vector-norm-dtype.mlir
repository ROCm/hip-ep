// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Weight normalization passes the input's own dtype to linalg_vector_norm. A
// dtype equal to the input's changes nothing, so the norm still lowers.

// CHECK-LABEL: func.func @explicit_input_dtype(
// CHECK: hip.reduce_l2({{.*}}) ins({{.*}}, {{.*}} : tensor<8x4x6xf32>, tensor<2xi64>) outs({{.*}} : tensor<1x1x6xf32>) {reduced_axes = array<i64: 0, 1>} : tensor<1x1x6xf32>
// CHECK-NOT: torch.
module {
  func.func @explicit_input_dtype(%input: !torch.vtensor<[8,4,6],f32>) -> !torch.vtensor<[1,1,6],f32> {
    %ord = torch.constant.int 2
    %float32 = torch.constant.int 6
    %zero = torch.constant.int 0
    %one = torch.constant.int 1
    %dims = torch.prim.ListConstruct %zero, %one : (!torch.int, !torch.int) -> !torch.list<int>
    %keep = torch.constant.bool true
    %out = torch.aten.linalg_vector_norm %input, %ord, %dims, %keep, %float32 : !torch.vtensor<[8,4,6],f32>, !torch.int, !torch.list<int>, !torch.bool, !torch.int -> !torch.vtensor<[1,1,6],f32>
    return %out : !torch.vtensor<[1,1,6],f32>
  }
}
