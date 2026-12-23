// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// The gather kernel copies elements by size, so INT64 and INT32 data, like
// the position-id buffer of a RoBERTa-style model, gather without a round
// trip through FP32.

// CHECK-LABEL: func.func @position_lookup(
// CHECK: [[G:%.+]] = hip.gather_elements({{.*}}) ins({{.*}} : tensor<1x4xi64>, tensor<1x2xi64>) outs({{.*}} : tensor<1x2xi64>)
// CHECK-NOT: hip.cast
// CHECK-NOT: torch.
module {
  func.func @position_lookup(%index: !torch.vtensor<[1,2],si64>) -> !torch.vtensor<[1,2],si64> {
    %table = torch.vtensor.literal(dense<[[0, 1, 2, 33554433]]> : tensor<1x4xsi64>) : !torch.vtensor<[1,4],si64>
    %dim = torch.constant.int 1
    %false = torch.constant.bool false
    %r = torch.aten.gather %table, %dim, %index, %false : !torch.vtensor<[1,4],si64>, !torch.int, !torch.vtensor<[1,2],si64>, !torch.bool -> !torch.vtensor<[1,2],si64>
    return %r : !torch.vtensor<[1,2],si64>
  }

  // CHECK-LABEL: func.func @runtime_int32(
  // CHECK: hip.gather_elements({{.*}}) ins({{.*}} : tensor<2x3xi32>, tensor<2x2xi64>) outs({{.*}} : tensor<2x2xi32>) {axis = 1 : i64}
  // CHECK-NOT: hip.cast
  // CHECK-NOT: torch.
  func.func @runtime_int32(%data: !torch.vtensor<[2,3],si32>, %index: !torch.vtensor<[2,2],si64>) -> !torch.vtensor<[2,2],si32> {
    %dim = torch.constant.int 1
    %false = torch.constant.bool false
    %r = torch.aten.gather %data, %dim, %index, %false : !torch.vtensor<[2,3],si32>, !torch.int, !torch.vtensor<[2,2],si64>, !torch.bool -> !torch.vtensor<[2,2],si32>
    return %r : !torch.vtensor<[2,2],si32>
  }
}
