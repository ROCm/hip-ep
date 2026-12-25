// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// The position of the largest token id, which is where a text encoder pools its
// sequence: an INT64 maximum takes the argmax kernel and reads its values back
// from the indices.

// CHECK-LABEL: func.func @pooled_position(
// CHECK: [[IDX:%.+]] = hip.arg_max({{.*}}) ins({{.*}} : tensor<1x77xi64>) outs({{.*}} : tensor<1x1xi64>) {axis = 1 : i64
// CHECK: hip.gather_elements({{.*}}) ins({{.*}}, [[IDX]] : tensor<1x77xi64>, tensor<1x1xi64>) outs({{.*}} : tensor<1x1xi64>)
// CHECK: return {{.*}} : tensor<1xi64>
// CHECK-NOT: torch.
module {
  func.func @pooled_position(%ids: !torch.vtensor<[1,77],si64>) -> !torch.vtensor<[1],si64> {
    %minus_one = torch.constant.int -1
    %false = torch.constant.bool false
    %values, %indices = torch.aten.max.dim %ids, %minus_one, %false : !torch.vtensor<[1,77],si64>, !torch.int, !torch.bool -> !torch.vtensor<[1],si64>, !torch.vtensor<[1],si64>
    return %indices : !torch.vtensor<[1],si64>
  }
}
