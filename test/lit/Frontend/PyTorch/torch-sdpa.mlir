// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: sdpa.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<1x12x11x64xf16>) outs({{.*}} : tensor<1x12x11x64xf32>) {to = 1 : i64} : tensor<1x12x11x64xf32>
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<1x12x11x64xf16>) outs({{.*}} : tensor<1x12x11x64xf32>) {to = 1 : i64} : tensor<1x12x11x64xf32>
// CHECK: hip.constant {value = dense<0.353553385> : tensor<f32>} : tensor<f32>
// CHECK: hip.constant {value = dense<0.353553385> : tensor<f32>} : tensor<f32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x12x11x64xf32>, tensor<f32>) outs({{.*}} : tensor<1x12x11x64xf32>) -> tensor<1x12x11x64xf32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x12x11x64xf32>, tensor<f32>) outs({{.*}} : tensor<1x12x11x64xf32>) -> tensor<1x12x11x64xf32>
// CHECK: hip.matmul([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x12x11x64xf32>, tensor<1x12x11x64xf32>) outs({{.*}} : tensor<1x12x11x11xf32>) {transB = 1 : i64} : tensor<1x12x11x11xf32>
// CHECK: hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.constant {value = dense<0xFF800000> : tensor<f32>} : tensor<f32>
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<1x1x11x11xf16>) outs({{.*}} : tensor<1x1x11x11xf32>) {to = 1 : i64} : tensor<1x1x11x11xf32>
// CHECK: hip.add([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x12x11x11xf32>, tensor<1x1x11x11xf32>) outs({{.*}} : tensor<1x12x11x11xf32>) -> tensor<1x12x11x11xf32>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x12x11x11xf32>, tensor<f32>) outs({{.*}} : tensor<1x12x11x11xi1>) : tensor<1x12x11x11xi1>
// CHECK: hip.constant {value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<1x12x11x11xi1>, tensor<f32>, tensor<f32>) outs({{.*}} : tensor<1x12x11x11xf32>) : tensor<1x12x11x11xf32>
// CHECK: hip.reduce_max([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x12x11x11xf32>, tensor<1xi64>) outs({{.*}} : tensor<1x12x11x1xf32>) {reduced_axes = array<i64: 3>} : tensor<1x12x11x1xf32>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x12x11x1xf32>, tensor<f32>) outs({{.*}} : tensor<1x12x11x1xi1>) : tensor<1x12x11x1xi1>
// CHECK: hip.miopen.softmax([[CTX]]) ins({{.*}} : tensor<1x12x11x11xf32>) outs({{.*}} : tensor<1x12x11x11xf32>) -> tensor<1x12x11x11xf32>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<1x12x11x1xi1>, tensor<f32>, tensor<1x12x11x11xf32>) outs({{.*}} : tensor<1x12x11x11xf32>) : tensor<1x12x11x11xf32>
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<1x12x11x64xf16>) outs({{.*}} : tensor<1x12x11x64xf32>) {to = 1 : i64} : tensor<1x12x11x64xf32>
// CHECK: hip.matmul([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x12x11x11xf32>, tensor<1x12x11x64xf32>) outs({{.*}} : tensor<1x12x11x64xf32>) : tensor<1x12x11x64xf32>
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<1x12x11x64xf32>) outs({{.*}} : tensor<1x12x11x64xf16>) {to = 10 : i64} : tensor<1x12x11x64xf16>
// CHECK: return {{.*}} : tensor<1x12x11x64xf16>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @boolean_mask(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.constant {value = dense<0.707106769> : tensor<f32>} : tensor<f32>
// CHECK: hip.constant {value = dense<0.707106769> : tensor<f32>} : tensor<f32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x3x4xf32>, tensor<f32>) outs({{.*}} : tensor<1x2x3x4xf32>) -> tensor<1x2x3x4xf32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x5x4xf32>, tensor<f32>) outs({{.*}} : tensor<1x2x5x4xf32>) -> tensor<1x2x5x4xf32>
// CHECK: hip.matmul([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x3x4xf32>, tensor<1x2x5x4xf32>) outs({{.*}} : tensor<1x2x3x5xf32>) {transB = 1 : i64} : tensor<1x2x3x5xf32>
// CHECK: hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.constant {value = dense<0xFF800000> : tensor<f32>} : tensor<f32>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<3x5xi1>, tensor<f32>, tensor<f32>) outs({{.*}} : tensor<3x5xf32>) : tensor<3x5xf32>
// CHECK: hip.add([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x3x5xf32>, tensor<3x5xf32>) outs({{.*}} : tensor<1x2x3x5xf32>) -> tensor<1x2x3x5xf32>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x3x5xf32>, tensor<f32>) outs({{.*}} : tensor<1x2x3x5xi1>) : tensor<1x2x3x5xi1>
// CHECK: hip.constant {value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<1x2x3x5xi1>, tensor<f32>, tensor<f32>) outs({{.*}} : tensor<1x2x3x5xf32>) : tensor<1x2x3x5xf32>
// CHECK: hip.reduce_max([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x3x5xf32>, tensor<1xi64>) outs({{.*}} : tensor<1x2x3x1xf32>) {reduced_axes = array<i64: 3>} : tensor<1x2x3x1xf32>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x3x1xf32>, tensor<f32>) outs({{.*}} : tensor<1x2x3x1xi1>) : tensor<1x2x3x1xi1>
// CHECK: hip.miopen.softmax([[CTX]]) ins({{.*}} : tensor<1x2x3x5xf32>) outs({{.*}} : tensor<1x2x3x5xf32>) -> tensor<1x2x3x5xf32>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<1x2x3x1xi1>, tensor<f32>, tensor<1x2x3x5xf32>) outs({{.*}} : tensor<1x2x3x5xf32>) : tensor<1x2x3x5xf32>
// CHECK: hip.matmul([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x3x5xf32>, tensor<1x2x5x6xf32>) outs({{.*}} : tensor<1x2x3x6xf32>) : tensor<1x2x3x6xf32>
// CHECK: return {{.*}} : tensor<1x2x3x6xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%q: !torch.vtensor<[1,12,11,64],f16>, %k: !torch.vtensor<[1,12,11,64],f16>, %v: !torch.vtensor<[1,12,11,64],f16>, %mask: !torch.vtensor<[1,1,11,11],f16>) -> !torch.vtensor<[1,12,11,64],f16> {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %dropout = torch.constant.float 0.0
    %out = torch.aten.scaled_dot_product_attention %q, %k, %v, %mask, %dropout, %false, %none, %false : !torch.vtensor<[1,12,11,64],f16>, !torch.vtensor<[1,12,11,64],f16>, !torch.vtensor<[1,12,11,64],f16>, !torch.vtensor<[1,1,11,11],f16>, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,12,11,64],f16>
    return %out : !torch.vtensor<[1,12,11,64],f16>
  }

  func.func @boolean_mask(%q: !torch.vtensor<[1,2,3,4],f32>, %k: !torch.vtensor<[1,2,5,4],f32>, %v: !torch.vtensor<[1,2,5,6],f32>, %mask: !torch.vtensor<[3,5],i1>) -> !torch.vtensor<[1,2,3,6],f32> {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %dropout = torch.constant.float 0.0
    %out = torch.aten.scaled_dot_product_attention %q, %k, %v, %mask, %dropout, %false, %none, %false : !torch.vtensor<[1,2,3,4],f32>, !torch.vtensor<[1,2,5,4],f32>, !torch.vtensor<[1,2,5,6],f32>, !torch.vtensor<[3,5],i1>, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,2,3,6],f32>
    return %out : !torch.vtensor<[1,2,3,6],f32>
  }
}
