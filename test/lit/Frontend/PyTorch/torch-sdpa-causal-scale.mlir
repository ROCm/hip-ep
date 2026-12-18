// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Causal masking is top-left aligned (query row i sees keys 0..i, even when
// the query and key lengths differ), a literal scale replaces 1/sqrt(head_dim),
// and BF16 inputs are computed in FP32 and cast back to BF16. The scale
// magnitude is split as a square root across Q and K before the product, so
// large unscaled logits cannot overflow FP32; a negative scale keeps its sign
// on Q.
// CHECK-LABEL: func.func @causal_unequal_lengths(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: [[ROWS:%.*]] = hip.range([[CTX]]) ins({{.*}} : tensor<i64>, tensor<i64>, tensor<i64>) outs({{.*}} : tensor<3xi64>) : tensor<3xi64>
// CHECK: [[ROW_COL:%.*]] = tensor.expand_shape [[ROWS]] {{.*}} : tensor<3xi64> into tensor<3x1xi64>
// CHECK: [[COLS:%.*]] = hip.range([[CTX]]) ins({{.*}} : tensor<i64>, tensor<i64>, tensor<i64>) outs({{.*}} : tensor<5xi64>) : tensor<5xi64>
// CHECK: [[COL_ROW:%.*]] = tensor.expand_shape [[COLS]] {{.*}} : tensor<5xi64> into tensor<1x5xi64>
// CHECK: hip.less([[CTX]]) ins([[ROW_COL]], [[COL_ROW]] : tensor<3x1xi64>, tensor<1x5xi64>) outs({{.*}} : tensor<3x5xi1>) : tensor<3x5xi1>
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
// CHECK-LABEL: func.func @explicit_scale(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
// CHECK: hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x3x4xf32>, tensor<f32>) outs({{.*}} : tensor<1x2x3x4xf32>) -> tensor<1x2x3x4xf32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x5x4xf32>, tensor<f32>) outs({{.*}} : tensor<1x2x5x4xf32>) -> tensor<1x2x5x4xf32>
// CHECK: hip.matmul([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x3x4xf32>, tensor<1x2x5x4xf32>) outs({{.*}} : tensor<1x2x3x5xf32>) {transB = 1 : i64} : tensor<1x2x3x5xf32>
// CHECK: hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.constant {value = dense<0xFF800000> : tensor<f32>} : tensor<f32>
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
// CHECK-LABEL: func.func @negative_scale(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.constant {value = dense<-5.000000e-01> : tensor<f32>} : tensor<f32>
// CHECK: hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x3x4xf32>, tensor<f32>) outs({{.*}} : tensor<1x2x3x4xf32>) -> tensor<1x2x3x4xf32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x5x4xf32>, tensor<f32>) outs({{.*}} : tensor<1x2x5x4xf32>) -> tensor<1x2x5x4xf32>
// CHECK: hip.matmul([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x3x4xf32>, tensor<1x2x5x4xf32>) outs({{.*}} : tensor<1x2x3x5xf32>) {transB = 1 : i64} : tensor<1x2x3x5xf32>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @bf16(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<1x2x3x4xbf16>) outs({{.*}} : tensor<1x2x3x4xf32>) {to = 1 : i64} : tensor<1x2x3x4xf32>
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<1x2x5x4xbf16>) outs({{.*}} : tensor<1x2x5x4xf32>) {to = 1 : i64} : tensor<1x2x5x4xf32>
// CHECK: hip.constant {value = dense<0.707106769> : tensor<f32>} : tensor<f32>
// CHECK: hip.constant {value = dense<0.707106769> : tensor<f32>} : tensor<f32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x3x4xf32>, tensor<f32>) outs({{.*}} : tensor<1x2x3x4xf32>) -> tensor<1x2x3x4xf32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x5x4xf32>, tensor<f32>) outs({{.*}} : tensor<1x2x5x4xf32>) -> tensor<1x2x5x4xf32>
// CHECK: hip.matmul([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x3x4xf32>, tensor<1x2x5x4xf32>) outs({{.*}} : tensor<1x2x3x5xf32>) {transB = 1 : i64} : tensor<1x2x3x5xf32>
// CHECK: hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.constant {value = dense<0xFF800000> : tensor<f32>} : tensor<f32>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x3x5xf32>, tensor<f32>) outs({{.*}} : tensor<1x2x3x5xi1>) : tensor<1x2x3x5xi1>
// CHECK: hip.constant {value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<1x2x3x5xi1>, tensor<f32>, tensor<f32>) outs({{.*}} : tensor<1x2x3x5xf32>) : tensor<1x2x3x5xf32>
// CHECK: hip.reduce_max([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x3x5xf32>, tensor<1xi64>) outs({{.*}} : tensor<1x2x3x1xf32>) {reduced_axes = array<i64: 3>} : tensor<1x2x3x1xf32>
// CHECK: hip.equal([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x3x1xf32>, tensor<f32>) outs({{.*}} : tensor<1x2x3x1xi1>) : tensor<1x2x3x1xi1>
// CHECK: hip.miopen.softmax([[CTX]]) ins({{.*}} : tensor<1x2x3x5xf32>) outs({{.*}} : tensor<1x2x3x5xf32>) -> tensor<1x2x3x5xf32>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<1x2x3x1xi1>, tensor<f32>, tensor<1x2x3x5xf32>) outs({{.*}} : tensor<1x2x3x5xf32>) : tensor<1x2x3x5xf32>
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<1x2x5x6xbf16>) outs({{.*}} : tensor<1x2x5x6xf32>) {to = 1 : i64} : tensor<1x2x5x6xf32>
// CHECK: hip.matmul([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x3x5xf32>, tensor<1x2x5x6xf32>) outs({{.*}} : tensor<1x2x3x6xf32>) : tensor<1x2x3x6xf32>
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<1x2x3x6xf32>) outs({{.*}} : tensor<1x2x3x6xbf16>) {to = 16 : i64} : tensor<1x2x3x6xbf16>
// CHECK: return {{.*}} : tensor<1x2x3x6xbf16>
// CHECK-NOT: torch.

module {
  func.func @causal_unequal_lengths(%q: !torch.vtensor<[1,2,3,4],f32>, %k: !torch.vtensor<[1,2,5,4],f32>, %v: !torch.vtensor<[1,2,5,6],f32>) -> !torch.vtensor<[1,2,3,6],f32> {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %true = torch.constant.bool true
    %dropout = torch.constant.float 0.0
    %out = torch.aten.scaled_dot_product_attention %q, %k, %v, %none, %dropout, %true, %none, %false : !torch.vtensor<[1,2,3,4],f32>, !torch.vtensor<[1,2,5,4],f32>, !torch.vtensor<[1,2,5,6],f32>, !torch.none, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,2,3,6],f32>
    return %out : !torch.vtensor<[1,2,3,6],f32>
  }

  func.func @explicit_scale(%q: !torch.vtensor<[1,2,3,4],f32>, %k: !torch.vtensor<[1,2,5,4],f32>, %v: !torch.vtensor<[1,2,5,6],f32>) -> !torch.vtensor<[1,2,3,6],f32> {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %dropout = torch.constant.float 0.0
    %scale = torch.constant.float 2.500000e-01
    %out = torch.aten.scaled_dot_product_attention %q, %k, %v, %none, %dropout, %false, %scale, %false : !torch.vtensor<[1,2,3,4],f32>, !torch.vtensor<[1,2,5,4],f32>, !torch.vtensor<[1,2,5,6],f32>, !torch.none, !torch.float, !torch.bool, !torch.float, !torch.bool -> !torch.vtensor<[1,2,3,6],f32>
    return %out : !torch.vtensor<[1,2,3,6],f32>
  }

  func.func @negative_scale(%q: !torch.vtensor<[1,2,3,4],f32>, %k: !torch.vtensor<[1,2,5,4],f32>, %v: !torch.vtensor<[1,2,5,6],f32>) -> !torch.vtensor<[1,2,3,6],f32> {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %dropout = torch.constant.float 0.0
    %scale = torch.constant.float -2.500000e-01
    %out = torch.aten.scaled_dot_product_attention %q, %k, %v, %none, %dropout, %false, %scale, %false : !torch.vtensor<[1,2,3,4],f32>, !torch.vtensor<[1,2,5,4],f32>, !torch.vtensor<[1,2,5,6],f32>, !torch.none, !torch.float, !torch.bool, !torch.float, !torch.bool -> !torch.vtensor<[1,2,3,6],f32>
    return %out : !torch.vtensor<[1,2,3,6],f32>
  }

  func.func @bf16(%q: !torch.vtensor<[1,2,3,4],bf16>, %k: !torch.vtensor<[1,2,5,4],bf16>, %v: !torch.vtensor<[1,2,5,6],bf16>) -> !torch.vtensor<[1,2,3,6],bf16> {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %dropout = torch.constant.float 0.0
    %out = torch.aten.scaled_dot_product_attention %q, %k, %v, %none, %dropout, %false, %none, %false : !torch.vtensor<[1,2,3,4],bf16>, !torch.vtensor<[1,2,5,4],bf16>, !torch.vtensor<[1,2,5,6],bf16>, !torch.none, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,2,3,6],bf16>
    return %out : !torch.vtensor<[1,2,3,6],bf16>
  }
}
