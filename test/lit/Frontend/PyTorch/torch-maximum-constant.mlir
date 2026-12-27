// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A ReLU6 is exported as the maximum with a zero constant and the minimum with
// a six constant. Each is the bound of a clamp, which keeps NaN as torch does:
// the bound replaces the input only where the ordered comparison holds.

// CHECK-LABEL: func.func @relu_lower(
// CHECK: hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.less({{.*}}) ins({{.*}}, {{.*}} : tensor<1x4x4x4xf32>, tensor<f32>) outs({{.*}} : tensor<1x4x4x4xi1>)
// CHECK: hip.where({{.*}}) ins({{.*}}, {{.*}}, {{.*}} : tensor<1x4x4x4xi1>, tensor<f32>, tensor<1x4x4x4xf32>) outs({{.*}} : tensor<1x4x4x4xf32>)
// CHECK-NOT: torch.
module {
  func.func @relu_lower(%x: !torch.vtensor<[1,4,4,4],f32>) -> !torch.vtensor<[1,4,4,4],f32> {
    %zero = torch.vtensor.literal(dense<0.000000e+00> : tensor<f32>) : !torch.vtensor<[],f32>
    %r = torch.aten.maximum %x, %zero : !torch.vtensor<[1,4,4,4],f32>, !torch.vtensor<[],f32> -> !torch.vtensor<[1,4,4,4],f32>
    return %r : !torch.vtensor<[1,4,4,4],f32>
  }
}

// -----

// CHECK-LABEL: func.func @relu_upper(
// CHECK: hip.constant {value = dense<6.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.less({{.*}}) ins({{.*}}, {{.*}} : tensor<f32>, tensor<1x4x4x4xf32>) outs({{.*}} : tensor<1x4x4x4xi1>)
// CHECK: hip.where({{.*}}) ins({{.*}}, {{.*}}, {{.*}} : tensor<1x4x4x4xi1>, tensor<f32>, tensor<1x4x4x4xf32>) outs({{.*}} : tensor<1x4x4x4xf32>)
// CHECK-NOT: torch.
module {
  func.func @relu_upper(%x: !torch.vtensor<[1,4,4,4],f32>) -> !torch.vtensor<[1,4,4,4],f32> {
    %six = torch.vtensor.literal(dense<6.000000e+00> : tensor<f32>) : !torch.vtensor<[],f32>
    %r = torch.aten.minimum %x, %six : !torch.vtensor<[1,4,4,4],f32>, !torch.vtensor<[],f32> -> !torch.vtensor<[1,4,4,4],f32>
    return %r : !torch.vtensor<[1,4,4,4],f32>
  }
}

// -----

// The constant may come first: maximum and minimum are symmetric.

// CHECK-LABEL: func.func @constant_first(
// CHECK: hip.constant {value = dense<6.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.less({{.*}}) ins({{.*}}, {{.*}} : tensor<f32>, tensor<1x4x4x4xf32>) outs({{.*}} : tensor<1x4x4x4xi1>)
// CHECK-NOT: torch.
module {
  func.func @constant_first(%x: !torch.vtensor<[1,4,4,4],f32>) -> !torch.vtensor<[1,4,4,4],f32> {
    %six = torch.vtensor.literal(dense<6.000000e+00> : tensor<f32>) : !torch.vtensor<[],f32>
    %r = torch.aten.minimum %six, %x : !torch.vtensor<[],f32>, !torch.vtensor<[1,4,4,4],f32> -> !torch.vtensor<[1,4,4,4],f32>
    return %r : !torch.vtensor<[1,4,4,4],f32>
  }
}
