// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Scans, norms and Boolean/maximum reductions keep a dynamic batch dimension.

// CHECK-LABEL: func.func @cumsum(
// CHECK: tensor.dim
// CHECK: hip.cumsum
// CHECK-NOT: torch.
module {
  func.func @cumsum(%arg0: !torch.vtensor<[?,8],f32>) -> !torch.vtensor<[?,8],f32> {
    %int1 = torch.constant.int 1
    %none = torch.constant.none
    %0 = torch.aten.cumsum %arg0, %int1, %none : !torch.vtensor<[?,8],f32>, !torch.int, !torch.none -> !torch.vtensor<[?,8],f32>
    return %0 : !torch.vtensor<[?,8],f32>
  }
}

// -----

// CHECK-LABEL: func.func @l2_norm(
// CHECK: tensor.dim
// CHECK: hip.reduce_l2({{.*}}) ins({{.*}} : tensor<?x8xf32>, tensor<1xi64>) outs({{.*}} : tensor<?xf32>)
// CHECK-NOT: torch.
module {
  func.func @l2_norm(%arg0: !torch.vtensor<[?,8],f32>) -> !torch.vtensor<[?],f32> {
    %int1 = torch.constant.int 1
    %false = torch.constant.bool false
    %none = torch.constant.none
    %int2 = torch.constant.int 2
    %0 = torch.prim.ListConstruct %int1 : (!torch.int) -> !torch.list<int>
    %1 = torch.aten.linalg_vector_norm %arg0, %int2, %0, %false, %none : !torch.vtensor<[?,8],f32>, !torch.int, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[?],f32>
    return %1 : !torch.vtensor<[?],f32>
  }
}

// -----

// CHECK-LABEL: func.func @all_dim(
// CHECK: tensor.dim
// CHECK: hip.reduce_sum
// CHECK: hip.equal
// CHECK-NOT: torch.
module {
  func.func @all_dim(%arg0: !torch.vtensor<[?,8],i1>) -> !torch.vtensor<[?],i1> {
    %int1 = torch.constant.int 1
    %false = torch.constant.bool false
    %0 = torch.aten.all.dim %arg0, %int1, %false : !torch.vtensor<[?,8],i1>, !torch.int, !torch.bool -> !torch.vtensor<[?],i1>
    return %0 : !torch.vtensor<[?],i1>
  }
}

// -----

// CHECK-LABEL: func.func @max_all(
// CHECK: hip.reduce_max({{.*}}) ins({{.*}} : tensor<?x8xf32>, tensor<2xi64>) outs({{.*}} : tensor<f32>)
// CHECK-NOT: torch.
module {
  func.func @max_all(%arg0: !torch.vtensor<[?,8],f32>) -> !torch.vtensor<[],f32> {
    %0 = torch.aten.max %arg0 : !torch.vtensor<[?,8],f32> -> !torch.vtensor<[],f32>
    return %0 : !torch.vtensor<[],f32>
  }
}
