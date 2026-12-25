// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// An INT64 tensor minus an integer constant stays INT64 and lowers to the
// subtraction kernel with the scalar as given.

// CHECK-LABEL: func.func @sub_scalar(
// CHECK: [[C:%.+]] = hip.constant {value = dense<7> : tensor<i64>} : tensor<i64>
// CHECK: hip.sub({{.*}}) ins({{.*}}, [[C]] : tensor<1x1xi64>, tensor<i64>) outs({{.*}} : tensor<1x1xi64>) : tensor<1x1xi64>
// CHECK-NOT: torch.
module {
  func.func @sub_scalar(%x: !torch.vtensor<[1,1],si64>) -> !torch.vtensor<[1,1],si64> {
    %seven = torch.constant.int 7
    %one = torch.constant.int 1
    %r = torch.aten.sub.Scalar %x, %seven, %one : !torch.vtensor<[1,1],si64>, !torch.int, !torch.int -> !torch.vtensor<[1,1],si64>
    return %r : !torch.vtensor<[1,1],si64>
  }
}
