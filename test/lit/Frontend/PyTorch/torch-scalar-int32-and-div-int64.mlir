// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// There are no INT32 arithmetic kernels, so a constant add runs widened to
// INT64 and narrows again.

// CHECK-LABEL: func.func @add_int32(
// CHECK: [[WIDE:%.+]] = hip.cast({{.*}}) ins({{.*}} : tensor<1x32xi32>) outs({{.*}} : tensor<1x32xi64>)
// CHECK: [[SUM:%.+]] = hip.sub({{.*}}) ins([[WIDE]], {{.*}} : tensor<1x32xi64>, tensor<i64>) outs({{.*}} : tensor<1x32xi64>)
// CHECK: hip.cast({{.*}}) ins([[SUM]] : tensor<1x32xi64>) outs({{.*}} : tensor<1x32xi32>)
// CHECK-NOT: torch.
module {
  func.func @add_int32(%x: !torch.vtensor<[1,32],si32>) -> !torch.vtensor<[1,32],si32> {
    %c = torch.constant.int 1
    %r = torch.aten.add.Scalar %x, %c, %c : !torch.vtensor<[1,32],si32>, !torch.int, !torch.int -> !torch.vtensor<[1,32],si32>
    return %r : !torch.vtensor<[1,32],si32>
  }
}

// -----

// Dividing an INT64 tensor by a scalar gives FP32: convert, then divide.

// CHECK-LABEL: func.func @div_int64(
// CHECK: [[F:%.+]] = hip.cast({{.*}}) ins({{.*}} : tensor<4x4xi64>) outs({{.*}} : tensor<4x4xf32>)
// CHECK: hip.div({{.*}}) ins([[F]], {{.*}} : tensor<4x4xf32>, tensor<f32>) outs({{.*}} : tensor<4x4xf32>)
// CHECK-NOT: torch.
module {
  func.func @div_int64(%x: !torch.vtensor<[4,4],si64>) -> !torch.vtensor<[4,4],f32> {
    %c = torch.constant.int 8
    %r = torch.aten.div.Scalar %x, %c : !torch.vtensor<[4,4],si64>, !torch.int -> !torch.vtensor<[4,4],f32>
    return %r : !torch.vtensor<[4,4],f32>
  }
}
