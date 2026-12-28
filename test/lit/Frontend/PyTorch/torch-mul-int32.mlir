// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// An INT32 multiplication lowers directly to hip.mul, without widening.

// CHECK-LABEL: func.func @masked_positions(
// CHECK-NOT: hip.cast
// CHECK: hip.mul({{.*}}) ins({{.*}} : tensor<1x32xi32>, tensor<1x32xi32>) outs({{.*}} : tensor<1x32xi32>) -> tensor<1x32xi32>
// CHECK-NOT: hip.cast
// CHECK-NOT: torch.
module {
  func.func @masked_positions(%a: !torch.vtensor<[1,32],si32>, %b: !torch.vtensor<[1,32],si32>) -> !torch.vtensor<[1,32],si32> {
    %r = torch.aten.mul.Tensor %a, %b : !torch.vtensor<[1,32],si32>, !torch.vtensor<[1,32],si32> -> !torch.vtensor<[1,32],si32>
    return %r : !torch.vtensor<[1,32],si32>
  }
}

// -----

// A broadcasting INT32 multiplication lowers the same way.

// CHECK-LABEL: func.func @broadcast_mask(
// CHECK-NOT: hip.cast
// CHECK: hip.mul({{.*}}) ins({{.*}} : tensor<4x32xi32>, tensor<1x32xi32>) outs({{.*}} : tensor<4x32xi32>) -> tensor<4x32xi32>
// CHECK-NOT: torch.
module {
  func.func @broadcast_mask(%a: !torch.vtensor<[4,32],si32>, %b: !torch.vtensor<[1,32],si32>) -> !torch.vtensor<[4,32],si32> {
    %r = torch.aten.mul.Tensor %a, %b : !torch.vtensor<[4,32],si32>, !torch.vtensor<[1,32],si32> -> !torch.vtensor<[4,32],si32>
    return %r : !torch.vtensor<[4,32],si32>
  }
}
