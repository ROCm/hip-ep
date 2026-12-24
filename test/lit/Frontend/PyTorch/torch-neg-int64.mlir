// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// There is no INT64 negation kernel, so -x multiplies by -1, which is exact in
// two's complement.

// CHECK-LABEL: func.func @negate(
// CHECK: [[MINUS:%.+]] = hip.constant {value = dense<-1> : tensor<i64>} : tensor<i64>
// CHECK: hip.mul({{.*}}) ins({{.*}}, [[MINUS]] : tensor<4x4xi64>, tensor<i64>) outs({{.*}} : tensor<4x4xi64>)
// CHECK-NOT: torch.
module {
  func.func @negate(%x: !torch.vtensor<[4,4],si64>) -> !torch.vtensor<[4,4],si64> {
    %r = torch.aten.neg %x : !torch.vtensor<[4,4],si64> -> !torch.vtensor<[4,4],si64>
    return %r : !torch.vtensor<[4,4],si64>
  }
}
