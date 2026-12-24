// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// arange(0.5, 4) is the pixel centers of a 4-wide grid. hip.range takes float
// bounds, so a range over exactly representable FP32 constants lowers like the
// integer one.

// CHECK-LABEL: func.func @pixel_centers(
// CHECK-DAG: hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
// CHECK-DAG: hip.constant {value = dense<4.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK-DAG: hip.constant {value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.range({{.*}}) ins({{.*}}, {{.*}}, {{.*}} : tensor<f32>, tensor<f32>, tensor<f32>) outs({{.*}} : tensor<4xf32>) : tensor<4xf32>
// CHECK-NOT: torch.
module {
  func.func @pixel_centers() -> !torch.vtensor<[4],f32> {
    %start = torch.constant.float 5.000000e-01
    %int0 = torch.constant.int 0
    %int1 = torch.constant.int 1
    %int4 = torch.constant.int 4
    %float32 = torch.constant.int 6
    %false = torch.constant.bool false
    %device = torch.constant.device "cuda:0"
    %r = torch.aten.arange.start_step %start, %int4, %int1, %float32, %int0, %device, %false : !torch.float, !torch.int, !torch.int, !torch.int, !torch.int, !torch.Device, !torch.bool -> !torch.vtensor<[4],f32>
    return %r : !torch.vtensor<[4],f32>
  }
}
