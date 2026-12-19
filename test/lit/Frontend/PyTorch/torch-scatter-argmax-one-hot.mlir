// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A one-hot encoding scatters ones at the argmax of each row. The argmax of a
// row is in bounds of an axis as long as the one it reduced, and a single index
// per row cannot write the same element twice, so the scatter lowers without a
// literal index.

// CHECK-LABEL: func.func @one_hot(
// CHECK: hip.scatter_elements({{.*}}) ins({{.*}}, {{.*}}, {{.*}} : tensor<6x8xf32>, tensor<6x1xi64>, tensor<6x1xf32>) outs({{.*}} : tensor<6x8xf32>) {axis = 1 : i64} : tensor<6x8xf32>
// CHECK-NOT: torch.
module {
  func.func @one_hot(%scores: !torch.vtensor<[6,8],f32>, %zeros: !torch.vtensor<[6,8],f32>, %ones: !torch.vtensor<[6,1],f32>) -> !torch.vtensor<[6,8],f32> {
    %minus_one = torch.constant.int -1
    %one = torch.constant.int 1
    %false = torch.constant.bool false
    %values, %indices = torch.aten.max.dim %scores, %minus_one, %false : !torch.vtensor<[6,8],f32>, !torch.int, !torch.bool -> !torch.vtensor<[6],f32>, !torch.vtensor<[6],si64>
    %shape = torch.prim.ListConstruct %minus_one, %one : (!torch.int, !torch.int) -> !torch.list<int>
    %column = torch.aten.view %indices, %shape : !torch.vtensor<[6],si64>, !torch.list<int> -> !torch.vtensor<[6,1],si64>
    %r = torch.aten.scatter.src %zeros, %minus_one, %column, %ones : !torch.vtensor<[6,8],f32>, !torch.int, !torch.vtensor<[6,1],si64>, !torch.vtensor<[6,1],f32> -> !torch.vtensor<[6,8],f32>
    return %r : !torch.vtensor<[6,8],f32>
  }
}
