// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: weight norm.
// CHECK-LABEL: func.func @dim0(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<4x3x2xf32>, tensor<4x3x2xf32>) outs({{.*}} : tensor<4x3x2xf32>) -> tensor<4x3x2xf32>
// CHECK: hip.reduce_sum([[CTX]]) ins({{.*}}, {{.*}} : tensor<4x3x2xf32>, tensor<2xi64>) outs({{.*}} : tensor<4x1x1xf32>) {reduced_axes = array<i64: 1, 2>} : tensor<4x1x1xf32>
// CHECK: hip.sqrt([[CTX]]) ins({{.*}} : tensor<4x1x1xf32>) outs({{.*}} : tensor<4x1x1xf32>) : tensor<4x1x1xf32>
// CHECK: hip.div([[CTX]]) ins({{.*}}, {{.*}} : tensor<4x1x1xf32>, tensor<4x1x1xf32>) outs({{.*}} : tensor<4x1x1xf32>) : tensor<4x1x1xf32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<4x3x2xf32>, tensor<4x1x1xf32>) outs({{.*}} : tensor<4x3x2xf32>) -> tensor<4x3x2xf32>
// CHECK: return {{.*}} : tensor<4x3x2xf32>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @middle(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x3x4xf32>, tensor<2x3x4xf32>) outs({{.*}} : tensor<2x3x4xf32>) -> tensor<2x3x4xf32>
// CHECK: hip.reduce_sum([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x3x4xf32>, tensor<1xi64>) outs({{.*}} : tensor<1x3x4xf32>) {reduced_axes = array<i64: 0>} : tensor<1x3x4xf32>
// CHECK: hip.reduce_sum([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x3x4xf32>, tensor<1xi64>) outs({{.*}} : tensor<1x3x1xf32>) {reduced_axes = array<i64: 2>} : tensor<1x3x1xf32>
// CHECK: hip.sqrt([[CTX]]) ins({{.*}} : tensor<1x3x1xf32>) outs({{.*}} : tensor<1x3x1xf32>) : tensor<1x3x1xf32>
// CHECK: hip.div([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x3x1xf32>, tensor<1x3x1xf32>) outs({{.*}} : tensor<1x3x1xf32>) : tensor<1x3x1xf32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x3x4xf32>, tensor<1x3x1xf32>) outs({{.*}} : tensor<2x3x4xf32>) -> tensor<2x3x4xf32>
// CHECK: return {{.*}} : tensor<2x3x4xf32>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @whole(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<3x4xf32>, tensor<3x4xf32>) outs({{.*}} : tensor<3x4xf32>) -> tensor<3x4xf32>
// CHECK: hip.reduce_sum([[CTX]]) ins({{.*}}, {{.*}} : tensor<3x4xf32>, tensor<2xi64>) outs({{.*}} : tensor<1x1xf32>) {reduced_axes = array<i64: 0, 1>} : tensor<1x1xf32>
// CHECK: hip.sqrt([[CTX]]) ins({{.*}} : tensor<1x1xf32>) outs({{.*}} : tensor<1x1xf32>) : tensor<1x1xf32>
// CHECK: hip.div([[CTX]]) ins({{.*}}, {{.*}} : tensor<f32>, tensor<1x1xf32>) outs({{.*}} : tensor<1x1xf32>) : tensor<1x1xf32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<3x4xf32>, tensor<1x1xf32>) outs({{.*}} : tensor<3x4xf32>) -> tensor<3x4xf32>
// CHECK: return {{.*}} : tensor<3x4xf32>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @vector(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<5xf32>, tensor<5xf32>) outs({{.*}} : tensor<5xf32>) -> tensor<5xf32>
// CHECK: hip.sqrt([[CTX]]) ins({{.*}} : tensor<5xf32>) outs({{.*}} : tensor<5xf32>) : tensor<5xf32>
// CHECK: hip.div([[CTX]]) ins({{.*}}, {{.*}} : tensor<5xf32>, tensor<5xf32>) outs({{.*}} : tensor<5xf32>) : tensor<5xf32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<5xf32>, tensor<5xf32>) outs({{.*}} : tensor<5xf32>) -> tensor<5xf32>
// CHECK: return {{.*}} : tensor<5xf32>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @half(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<1x2xf16>) outs({{.*}} : tensor<1x2xf32>) {to = 1 : i64} : tensor<1x2xf32>
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<1x1xf16>) outs({{.*}} : tensor<1x1xf32>) {to = 1 : i64} : tensor<1x1xf32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2xf32>, tensor<1x2xf32>) outs({{.*}} : tensor<1x2xf32>) -> tensor<1x2xf32>
// CHECK: hip.reduce_sum([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2xf32>, tensor<1xi64>) outs({{.*}} : tensor<1x1xf32>) {reduced_axes = array<i64: 1>} : tensor<1x1xf32>
// CHECK: hip.sqrt([[CTX]]) ins({{.*}} : tensor<1x1xf32>) outs({{.*}} : tensor<1x1xf32>) : tensor<1x1xf32>
// CHECK: hip.div([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x1xf32>, tensor<1x1xf32>) outs({{.*}} : tensor<1x1xf32>) : tensor<1x1xf32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2xf32>, tensor<1x1xf32>) outs({{.*}} : tensor<1x2xf32>) -> tensor<1x2xf32>
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<1x2xf32>) outs({{.*}} : tensor<1x2xf16>) {to = 10 : i64} : tensor<1x2xf16>
// CHECK: return {{.*}} : tensor<1x2xf16>
// CHECK-NOT: torch.

module {
  func.func @dim0(%v: !torch.vtensor<[4,3,2],f32>, %g: !torch.vtensor<[4,1,1],f32>) -> !torch.vtensor<[4,3,2],f32> {
    %dim = torch.constant.int 0
    %out = torch.operator "torch.aten._weight_norm"(%v, %g, %dim) : (!torch.vtensor<[4,3,2],f32>, !torch.vtensor<[4,1,1],f32>, !torch.int) -> !torch.vtensor<[4,3,2],f32>
    return %out : !torch.vtensor<[4,3,2],f32>
  }
  func.func @middle(%v: !torch.vtensor<[2,3,4],f32>, %g: !torch.vtensor<[1,3,1],f32>) -> !torch.vtensor<[2,3,4],f32> {
    %dim = torch.constant.int 1
    %out = torch.operator "torch.aten._weight_norm"(%v, %g, %dim) : (!torch.vtensor<[2,3,4],f32>, !torch.vtensor<[1,3,1],f32>, !torch.int) -> !torch.vtensor<[2,3,4],f32>
    return %out : !torch.vtensor<[2,3,4],f32>
  }
  func.func @whole(%v: !torch.vtensor<[3,4],f32>, %g: !torch.vtensor<[],f32>) -> !torch.vtensor<[3,4],f32> {
    %dim = torch.constant.int -1
    %out = torch.operator "torch.aten._weight_norm"(%v, %g, %dim) : (!torch.vtensor<[3,4],f32>, !torch.vtensor<[],f32>, !torch.int) -> !torch.vtensor<[3,4],f32>
    return %out : !torch.vtensor<[3,4],f32>
  }
  func.func @vector(%v: !torch.vtensor<[5],f32>, %g: !torch.vtensor<[5],f32>) -> !torch.vtensor<[5],f32> {
    %dim = torch.constant.int 0
    %out = torch.operator "torch.aten._weight_norm"(%v, %g, %dim) : (!torch.vtensor<[5],f32>, !torch.vtensor<[5],f32>, !torch.int) -> !torch.vtensor<[5],f32>
    return %out : !torch.vtensor<[5],f32>
  }
  // FP16 squares overflow at 256, so the norm is formed in FP32.
  func.func @half(%v: !torch.vtensor<[1,2],f16>, %g: !torch.vtensor<[1,1],f16>) -> !torch.vtensor<[1,2],f16> {
    %dim = torch.constant.int 0
    %out = torch.operator "torch.aten._weight_norm"(%v, %g, %dim) : (!torch.vtensor<[1,2],f16>, !torch.vtensor<[1,1],f16>, !torch.int) -> !torch.vtensor<[1,2],f16>
    return %out : !torch.vtensor<[1,2],f16>
  }
}
