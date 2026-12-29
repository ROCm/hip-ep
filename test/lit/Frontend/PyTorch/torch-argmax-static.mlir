// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A negative axis is normalized and keepdim=false is passed through.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x3xf32>) -> tensor<2xi64>
// CHECK: [[OUT:%.*]] = hip.arg_max([[CTX]]) ins([[IN]] : tensor<2x3xf32>) outs({{.*}} : tensor<2xi64>) {axis = 1 : i64, keepdims = 0 : i64} : tensor<2xi64>
// CHECK: return [[OUT]] : tensor<2xi64>
// CHECK-NOT: torch.

module {
  func.func @main(%input: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2],si64> {
    %axis = torch.constant.int -1
    %keep = torch.constant.bool false
    %out = torch.aten.argmax %input, %axis, %keep : !torch.vtensor<[2,3],f32>, !torch.int, !torch.bool -> !torch.vtensor<[2],si64>
    return %out : !torch.vtensor<[2],si64>
  }

  // Integer data, such as token ids, uses the same kernel.
  // CHECK-LABEL: func.func @integer(
  // CHECK: hip.arg_max({{.*}}) ins({{.*}} : tensor<2x3xi32>) outs({{.*}} : tensor<2x1xi64>) {axis = 1 : i64} : tensor<2x1xi64>
  // CHECK-NOT: torch.
  func.func @integer(%input: !torch.vtensor<[2,3],si32>) -> !torch.vtensor<[2,1],si64> {
    %axis = torch.constant.int 1
    %keep = torch.constant.bool true
    %out = torch.aten.argmax %input, %axis, %keep : !torch.vtensor<[2,3],si32>, !torch.int, !torch.bool -> !torch.vtensor<[2,1],si64>
    return %out : !torch.vtensor<[2,1],si64>
  }
}
