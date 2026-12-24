// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// An INT64 tensor times an integer constant stays INT64: it lowers to the
// multiplication kernel with the scalar as given, not to FP32.

// CHECK-LABEL: func.func @mul_scalar(
// CHECK: [[C:%.+]] = hip.constant {value = dense<3> : tensor<i64>} : tensor<i64>
// CHECK: hip.mul({{.*}}) ins({{.*}}, [[C]] : tensor<49x49xi64>, tensor<i64>) outs({{.*}} : tensor<49x49xi64>) -> tensor<49x49xi64>
// CHECK-NOT: torch.
module {
  func.func @mul_scalar(%x: !torch.vtensor<[49,49],si64>) -> !torch.vtensor<[49,49],si64> {
    %three = torch.constant.int 3
    %r = torch.aten.mul.Scalar %x, %three : !torch.vtensor<[49,49],si64>, !torch.int -> !torch.vtensor<[49,49],si64>
    return %r : !torch.vtensor<[49,49],si64>
  }
}
