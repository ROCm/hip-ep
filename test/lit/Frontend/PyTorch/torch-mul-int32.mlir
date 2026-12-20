// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// There is no INT32 multiplication kernel. The product wraps modulo 2^32, the
// low half of the INT64 one, so it widens, multiplies and narrows again.

// CHECK-LABEL: func.func @masked_positions(
// CHECK: [[A:%.+]] = hip.cast({{.*}}) ins({{.*}} : tensor<1x32xi32>) outs({{.*}} : tensor<1x32xi64>)
// CHECK: [[B:%.+]] = hip.cast({{.*}}) ins({{.*}} : tensor<1x32xi32>) outs({{.*}} : tensor<1x32xi64>)
// CHECK: [[P:%.+]] = hip.mul({{.*}}) ins([[A]], [[B]] : tensor<1x32xi64>, tensor<1x32xi64>) outs({{.*}} : tensor<1x32xi64>)
// CHECK: hip.cast({{.*}}) ins([[P]] : tensor<1x32xi64>) outs({{.*}} : tensor<1x32xi32>)
// CHECK-NOT: torch.
module {
  func.func @masked_positions(%a: !torch.vtensor<[1,32],si32>, %b: !torch.vtensor<[1,32],si32>) -> !torch.vtensor<[1,32],si32> {
    %r = torch.aten.mul.Tensor %a, %b : !torch.vtensor<[1,32],si32>, !torch.vtensor<[1,32],si32> -> !torch.vtensor<[1,32],si32>
    return %r : !torch.vtensor<[1,32],si32>
  }
}
