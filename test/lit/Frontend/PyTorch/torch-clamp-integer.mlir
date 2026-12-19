// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Clamping an INT64 index tensor, as relative-position arithmetic does, uses
// the INT64 comparison and select kernels with integer bounds.

// CHECK-LABEL: func.func @clamp_positions(
// CHECK: hip.constant {value = dense<0> : tensor<i64>} : tensor<i64>
// CHECK: hip.less({{.*}}) ins({{.*}}, {{.*}} : tensor<18x1xi64>, tensor<i64>) outs({{.*}} : tensor<18x1xi1>)
// CHECK: hip.where({{.*}}) ins({{.*}}, {{.*}}, {{.*}} : tensor<18x1xi1>, tensor<i64>, tensor<18x1xi64>) outs({{.*}} : tensor<18x1xi64>)
// CHECK: hip.constant {value = dense<6> : tensor<i64>} : tensor<i64>
// CHECK: hip.less({{.*}}) ins({{.*}}, {{.*}} : tensor<i64>, tensor<18x1xi64>) outs({{.*}} : tensor<18x1xi1>)
// CHECK: hip.where({{.*}}) ins({{.*}}, {{.*}}, {{.*}} : tensor<18x1xi1>, tensor<i64>, tensor<18x1xi64>) outs({{.*}} : tensor<18x1xi64>)
// CHECK-NOT: torch.
module {
  func.func @clamp_positions(%x: !torch.vtensor<[18,1],si64>) -> !torch.vtensor<[18,1],si64> {
    %zero = torch.constant.int 0
    %six = torch.constant.int 6
    %r = torch.aten.clamp %x, %zero, %six : !torch.vtensor<[18,1],si64>, !torch.int, !torch.int -> !torch.vtensor<[18,1],si64>
    return %r : !torch.vtensor<[18,1],si64>
  }
}
