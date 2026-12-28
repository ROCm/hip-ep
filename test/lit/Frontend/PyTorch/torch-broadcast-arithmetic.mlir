// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: broadcast arithmetic.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.add([[CTX]]) ins({{.*}}, {{.*}} : tensor<1131x3x2401xf32>, tensor<1131x1x2401xf32>) outs({{.*}} : tensor<1131x3x2401xf32>) -> tensor<1131x3x2401xf32>
// CHECK: return {{.*}} : tensor<1x1131x3x49x49xf32>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @leading_axes(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<6x4x2x2xf32>, tensor<1x4x1x2xf32>) outs({{.*}} : tensor<6x4x2x2xf32>) -> tensor<6x4x2x2xf32>
// CHECK: return {{.*}} : tensor<2x3x4x2x2xf32>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @rank_six(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.constant {value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.sub([[CTX]]) ins({{.*}}, {{.*}} : tensor<230400xf32>, tensor<f32>) outs({{.*}} : tensor<230400xf32>) : tensor<230400xf32>
// CHECK: return {{.*}} : tensor<1x900x8x4x4x2xf32>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @select_rank_five(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<1x1x3x1x5xi1>, tensor<1x2x3x4x5xf32>, tensor<2x1x4x1xf32>) outs({{.*}} : tensor<1x2x3x4x5xf32>) : tensor<1x2x3x4x5xf32>
// CHECK: return {{.*}} : tensor<1x2x3x4x5xf32>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @integer_arithmetic(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<1x11x1xi64>) outs({{.*}} : tensor<1x11x1xf32>) {to = 1 : i64} : tensor<1x11x1xf32>
// CHECK: hip.constant {value = dense<6.28318548> : tensor<f32>} : tensor<f32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x11x1xf32>, tensor<f32>) outs({{.*}} : tensor<1x11x1xf32>) -> tensor<1x11x1xf32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<4xi64>, tensor<4xi64>) outs({{.*}} : tensor<4xi64>) -> tensor<4xi64>
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<i64>) outs({{.*}} : tensor<f32>) {to = 1 : i64} : tensor<f32>
// CHECK: hip.sub([[CTX]]) ins({{.*}}, {{.*}} : tensor<f32>, tensor<1x11x1xf32>) outs({{.*}} : tensor<1x11x1xf32>) : tensor<1x11x1xf32>
// CHECK: return {{.*}}, {{.*}}, {{.*}} : tensor<1x11x1xf32>, tensor<4xi64>, tensor<1x11x1xf32>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @half_literals(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.constant {value = dense<0.000000e+00> : tensor<f64>} : tensor<f64>
// CHECK: hip.constant {value = dense<0xFFF0000000000000> : tensor<f64>} : tensor<f64>
// CHECK: hip.constant {value = dense<0.000000e+00> : tensor<f16>} : tensor<f16>
// CHECK: hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
// CHECK: return {{.*}}, {{.*}} : tensor<f16>, tensor<f16>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @half_div_integer(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<3xi64>) outs({{.*}} : tensor<3xf16>) {to = 10 : i64} : tensor<3xf16>
// CHECK: hip.div([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x3xf16>, tensor<3xf16>) outs({{.*}} : tensor<2x3xf16>) : tensor<2x3xf16>
// CHECK: return {{.*}} : tensor<2x3xf16>
// CHECK-NOT: torch.

module {
  func.func @main(%lhs: !torch.vtensor<[1,1131,3,49,49],f32>, %rhs: !torch.vtensor<[1,1131,1,49,49],f32>) -> !torch.vtensor<[1,1131,3,49,49],f32> {
    %one = torch.constant.int 1
    %result = torch.aten.add.Tensor %lhs, %rhs, %one : !torch.vtensor<[1,1131,3,49,49],f32>, !torch.vtensor<[1,1131,1,49,49],f32>, !torch.int -> !torch.vtensor<[1,1131,3,49,49],f32>
    return %result : !torch.vtensor<[1,1131,3,49,49],f32>
  }

  func.func @leading_axes(%lhs: !torch.vtensor<[2,3,4,2,2],f32>, %rhs: !torch.vtensor<[4,1,2],f32>) -> !torch.vtensor<[2,3,4,2,2],f32> {
    %result = torch.aten.mul.Tensor %lhs, %rhs : !torch.vtensor<[2,3,4,2,2],f32>, !torch.vtensor<[4,1,2],f32> -> !torch.vtensor<[2,3,4,2,2],f32>
    return %result : !torch.vtensor<[2,3,4,2,2],f32>
  }

  func.func @rank_six(%data: !torch.vtensor<[1,900,8,4,4,2],f32>) -> !torch.vtensor<[1,900,8,4,4,2],f32> {
    %one = torch.constant.int 1
    %result = torch.aten.sub.Scalar %data, %one, %one : !torch.vtensor<[1,900,8,4,4,2],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,900,8,4,4,2],f32>
    return %result : !torch.vtensor<[1,900,8,4,4,2],f32>
  }

  func.func @select_rank_five(%mask: !torch.vtensor<[1,1,3,1,5],i1>, %yes: !torch.vtensor<[1,2,3,4,5],f32>, %no: !torch.vtensor<[2,1,4,1],f32>) -> !torch.vtensor<[1,2,3,4,5],f32> {
    %result = torch.aten.where.self %mask, %yes, %no : !torch.vtensor<[1,1,3,1,5],i1>, !torch.vtensor<[1,2,3,4,5],f32>, !torch.vtensor<[2,1,4,1],f32> -> !torch.vtensor<[1,2,3,4,5],f32>
    return %result : !torch.vtensor<[1,2,3,4,5],f32>
  }

  func.func @integer_arithmetic(%indices: !torch.vtensor<[1,11,1],si64>, %size: !torch.vtensor<[4],si64>, %bias: !torch.vtensor<[],si64>, %data: !torch.vtensor<[1,11,1],f32>) -> (!torch.vtensor<[1,11,1],f32>, !torch.vtensor<[4],si64>, !torch.vtensor<[1,11,1],f32>) {
    %factor = torch.constant.float 6.283185307179586
    %one = torch.constant.int 1
    %periodic = torch.aten.mul.Scalar %indices, %factor : !torch.vtensor<[1,11,1],si64>, !torch.float -> !torch.vtensor<[1,11,1],f32>
    %squared = torch.aten.mul.Tensor %size, %size : !torch.vtensor<[4],si64>, !torch.vtensor<[4],si64> -> !torch.vtensor<[4],si64>
    %centered = torch.aten.sub.Tensor %bias, %data, %one : !torch.vtensor<[],si64>, !torch.vtensor<[1,11,1],f32>, !torch.int -> !torch.vtensor<[1,11,1],f32>
    return %periodic, %squared, %centered : !torch.vtensor<[1,11,1],f32>, !torch.vtensor<[4],si64>, !torch.vtensor<[1,11,1],f32>
  }

  func.func @half_literals(%unused: !torch.vtensor<[],f16>) -> (!torch.vtensor<[],f16>, !torch.vtensor<[],f16>) {
    %zero = torch.vtensor.literal(dense<0.0> : tensor<f64>) : !torch.vtensor<[],f64>
    %masked = torch.vtensor.literal(dense<0xFFF0000000000000> : tensor<f64>) : !torch.vtensor<[],f64>
    %device = torch.constant.device "cuda:0"
    %half = torch.constant.int 5
    %false = torch.constant.bool false
    %none = torch.constant.none
    %zero_half = torch.aten.to.device %zero, %device, %half, %false, %false, %none : !torch.vtensor<[],f64>, !torch.Device, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[],f16>
    %masked_half = torch.aten.to.device %masked, %device, %half, %false, %false, %none : !torch.vtensor<[],f64>, !torch.Device, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[],f16>
    return %zero_half, %masked_half : !torch.vtensor<[],f16>, !torch.vtensor<[],f16>
  }
  func.func @half_div_integer(%input: !torch.vtensor<[2,3],f16>, %denominator: !torch.vtensor<[3],si64>) -> !torch.vtensor<[2,3],f16> {
    %out = torch.aten.div.Tensor %input, %denominator : !torch.vtensor<[2,3],f16>, !torch.vtensor<[3],si64> -> !torch.vtensor<[2,3],f16>
    return %out : !torch.vtensor<[2,3],f16>
  }
}
