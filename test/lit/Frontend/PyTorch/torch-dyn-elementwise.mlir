// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Comparisons, Boolean logic and unary predicates keep a dynamic batch: each
// destination reads its dynamic extent from an operand.

// CHECK-LABEL: func.func @compare_logic(
// CHECK-SAME: tensor<?x4xf32>, %{{.*}}: tensor<?x4xf32>) -> tensor<?x4xi1>
// CHECK: hip.less([[CTX:%[a-z0-9_]+]]) ins({{.*}} : tensor<?x4xf32>, tensor<?x4xf32>) outs({{.*}} : tensor<?x4xi1>)
// CHECK: hip.less([[CTX]]) ins({{.*}} : tensor<f32>, tensor<?x4xf32>) outs({{.*}} : tensor<?x4xi1>)
// CHECK: hip.and([[CTX]]) ins({{.*}} : tensor<?x4xi1>, tensor<?x4xi1>) outs({{.*}} : tensor<?x4xi1>)
// CHECK: hip.not([[CTX]]) ins({{.*}} : tensor<?x4xi1>) outs({{.*}} : tensor<?x4xi1>)
// CHECK-NOT: torch.
module {
  func.func @compare_logic(%arg0: !torch.vtensor<[?,4],f32>, %arg1: !torch.vtensor<[?,4],f32>) -> !torch.vtensor<[?,4],i1> {
    %float0 = torch.constant.float 0.000000e+00
    %0 = torch.aten.lt.Tensor %arg0, %arg1 : !torch.vtensor<[?,4],f32>, !torch.vtensor<[?,4],f32> -> !torch.vtensor<[?,4],i1>
    %1 = torch.aten.gt.Scalar %arg0, %float0 : !torch.vtensor<[?,4],f32>, !torch.float -> !torch.vtensor<[?,4],i1>
    %2 = torch.aten.logical_and %0, %1 : !torch.vtensor<[?,4],i1>, !torch.vtensor<[?,4],i1> -> !torch.vtensor<[?,4],i1>
    %3 = torch.aten.logical_not %2 : !torch.vtensor<[?,4],i1> -> !torch.vtensor<[?,4],i1>
    return %3 : !torch.vtensor<[?,4],i1>
  }
}

// -----

// CHECK-LABEL: func.func @broadcast_compare(
// CHECK: hip.less({{.*}}) ins({{.*}} : tensor<?x4xf32>, tensor<4xf32>) outs({{.*}} : tensor<?x4xi1>)
// CHECK-NOT: torch.
module {
  func.func @broadcast_compare(%arg0: !torch.vtensor<[?,4],f32>, %arg1: !torch.vtensor<[4],f32>) -> !torch.vtensor<[?,4],i1> {
    %0 = torch.aten.lt.Tensor %arg0, %arg1 : !torch.vtensor<[?,4],f32>, !torch.vtensor<[4],f32> -> !torch.vtensor<[?,4],i1>
    return %0 : !torch.vtensor<[?,4],i1>
  }
}

// -----

// CHECK-LABEL: func.func @sign_finite(
// CHECK: hip.sign({{.*}}) ins({{.*}} : tensor<?x4xf32>) outs({{.*}} : tensor<?x4xf32>)
// CHECK: hip.abs({{.*}}) ins({{.*}} : tensor<?x4xf32>) outs({{.*}} : tensor<?x4xf32>)
// CHECK: hip.less({{.*}}) ins({{.*}} : tensor<?x4xf32>, tensor<f32>) outs({{.*}} : tensor<?x4xi1>)
// CHECK-NOT: torch.
module {
  func.func @sign_finite(%arg0: !torch.vtensor<[?,4],f32>) -> (!torch.vtensor<[?,4],f32>, !torch.vtensor<[?,4],i1>) {
    %0 = torch.aten.sign %arg0 : !torch.vtensor<[?,4],f32> -> !torch.vtensor<[?,4],f32>
    %1 = torch.aten.isfinite %arg0 : !torch.vtensor<[?,4],f32> -> !torch.vtensor<[?,4],i1>
    return %0, %1 : !torch.vtensor<[?,4],f32>, !torch.vtensor<[?,4],i1>
  }
}

// -----

// CHECK-LABEL: func.func @int_maximum(
// CHECK: hip.less({{.*}}) ins({{.*}} : tensor<?xi64>, tensor<?xi64>) outs({{.*}} : tensor<?xi1>)
// CHECK: hip.where({{.*}}) ins({{.*}} : tensor<?xi1>, tensor<?xi64>, tensor<?xi64>) outs({{.*}} : tensor<?xi64>)
// CHECK-NOT: torch.
module {
  func.func @int_maximum(%arg0: !torch.vtensor<[?],si64>, %arg1: !torch.vtensor<[?],si64>) -> !torch.vtensor<[?],si64> {
    %0 = torch.aten.maximum %arg0, %arg1 : !torch.vtensor<[?],si64>, !torch.vtensor<[?],si64> -> !torch.vtensor<[?],si64>
    return %0 : !torch.vtensor<[?],si64>
  }
}

// -----

// CHECK-LABEL: func.func @fill_like(
// CHECK: [[DIM:%.+]] = tensor.dim
// CHECK: hip.expand({{.*}}) ins({{.*}}, {{.*}} : tensor<f32>, tensor<2xi64>) outs({{.*}} : tensor<?x4xf32>)
// CHECK: tensor.empty
// CHECK-NOT: torch.
module {
  func.func @fill_like(%arg0: !torch.vtensor<[?,4],f32>) -> (!torch.vtensor<[?,4],f32>, !torch.vtensor<[?,4],f32>) {
    %float1 = torch.constant.float 1.000000e+00
    %none = torch.constant.none
    %0 = torch.aten.full_like %arg0, %float1, %none, %none, %none, %none, %none : !torch.vtensor<[?,4],f32>, !torch.float, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[?,4],f32>
    %1 = torch.aten.empty_like %arg0, %none, %none, %none, %none, %none : !torch.vtensor<[?,4],f32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[?,4],f32>
    return %0, %1 : !torch.vtensor<[?,4],f32>, !torch.vtensor<[?,4],f32>
  }
}

// -----

// CHECK-LABEL: func.func @copy_broadcast(
// CHECK: hip.expand({{.*}}) ins({{.*}}, {{.*}} : tensor<4xf32>, tensor<2xi64>) outs({{.*}} : tensor<?x4xf32>)
// CHECK-NOT: torch.
module {
  func.func @copy_broadcast(%arg0: !torch.vtensor<[?,4],f32>, %arg1: !torch.vtensor<[4],f32>) -> !torch.vtensor<[?,4],f32> {
    %false = torch.constant.bool false
    %0 = torch.aten.copy %arg0, %arg1, %false : !torch.vtensor<[?,4],f32>, !torch.vtensor<[4],f32>, !torch.bool -> !torch.vtensor<[?,4],f32>
    return %0 : !torch.vtensor<[?,4],f32>
  }
}

// -----

// log1p builds its destinations from the dynamic input.

// CHECK-LABEL: func.func @log1p_dynamic(
// CHECK: tensor.dim
// CHECK: hip.log
// CHECK-NOT: torch.
module {
  func.func @log1p_dynamic(%arg0: !torch.vtensor<[?,8],f32>) -> !torch.vtensor<[?,8],f32> {
    %0 = torch.aten.log1p %arg0 : !torch.vtensor<[?,8],f32> -> !torch.vtensor<[?,8],f32>
    return %0 : !torch.vtensor<[?,8],f32>
  }
}
