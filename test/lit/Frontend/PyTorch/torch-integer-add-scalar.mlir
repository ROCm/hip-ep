// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// INT64 has a subtraction kernel but no addition one, so x + c lowers to
// x - (-c): the same integer result, with the scalar negated at compile time.

// CHECK-LABEL: func.func @add_scalar(
// CHECK: [[C:%.+]] = hip.constant {value = dense<-3> : tensor<i64>} : tensor<i64>
// CHECK: hip.sub({{.*}}) ins({{.*}}, [[C]] : tensor<49xi64>, tensor<i64>) outs({{.*}} : tensor<49xi64>) : tensor<49xi64>
// CHECK-NOT: hip.add
// CHECK-NOT: torch.
module {
  func.func @add_scalar(%x: !torch.vtensor<[49],si64>) -> !torch.vtensor<[49],si64> {
    %three = torch.constant.int 3
    %one = torch.constant.int 1
    %r = torch.aten.add.Scalar %x, %three, %one : !torch.vtensor<[49],si64>, !torch.int, !torch.int -> !torch.vtensor<[49],si64>
    return %r : !torch.vtensor<[49],si64>
  }
}

// -----

// A negative scalar becomes a positive subtrahend.

// CHECK-LABEL: func.func @add_negative_scalar(
// CHECK: [[C:%.+]] = hip.constant {value = dense<5> : tensor<i64>} : tensor<i64>
// CHECK: hip.sub({{.*}}) ins({{.*}}, [[C]] : tensor<4xi64>, tensor<i64>)
// CHECK-NOT: torch.
module {
  func.func @add_negative_scalar(%x: !torch.vtensor<[4],si64>) -> !torch.vtensor<[4],si64> {
    %minus_five = torch.constant.int -5
    %one = torch.constant.int 1
    %r = torch.aten.add.Scalar %x, %minus_five, %one : !torch.vtensor<[4],si64>, !torch.int, !torch.int -> !torch.vtensor<[4],si64>
    return %r : !torch.vtensor<[4],si64>
  }
}
