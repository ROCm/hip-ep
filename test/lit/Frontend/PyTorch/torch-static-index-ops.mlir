// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

module {
  // A literal in-range index_select becomes a gather on the dim axis.
  // CHECK-LABEL: func.func @main(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x3xf32>) -> tensor<2x2xf32>
  // CHECK: [[IDX:%.*]] = hip.constant {value = dense<[2, 0]> : tensor<2xi64>} : tensor<2xi64>
  // CHECK: [[OUT:%.*]] = hip.gather([[CTX]]) ins([[IN]], [[IDX]] : tensor<2x3xf32>, tensor<2xi64>) outs({{.*}} : tensor<2x2xf32>) {axis = 1 : i64} : tensor<2x2xf32>
  // CHECK: return [[OUT]] : tensor<2x2xf32>
  // CHECK-NOT: torch.
  func.func @main(%data: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,2],f32> {
    %dim = torch.constant.int 1
    %index = torch.vtensor.literal(dense<[2, 0]> : tensor<2xsi64>) : !torch.vtensor<[2],si64>
    %result = torch.aten.index_select %data, %dim, %index : !torch.vtensor<[2,3],f32>, !torch.int, !torch.vtensor<[2],si64> -> !torch.vtensor<[2,2],f32>
    return %result : !torch.vtensor<[2,2],f32>
  }
  // CHECK-LABEL: func.func @scatter(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x3xf32>, [[SRC:%[a-z0-9_]+]]: tensor<2x2xf32>) -> tensor<2x3xf32>
  // CHECK: [[IDX:%.*]] = hip.constant {value = dense<{{\[\[}}2, 0], [1, 2{{\]\]}}> : tensor<2x2xi64>} : tensor<2x2xi64>
  // CHECK: [[OUT:%.*]] = hip.scatter_elements([[CTX]]) ins([[IN]], [[IDX]], [[SRC]] : tensor<2x3xf32>, tensor<2x2xi64>, tensor<2x2xf32>) outs({{.*}} : tensor<2x3xf32>) {axis = 1 : i64} : tensor<2x3xf32>
  // CHECK: return [[OUT]] : tensor<2x3xf32>
  // CHECK-NOT: torch.
  func.func @scatter(%data: !torch.vtensor<[2,3],f32>, %src: !torch.vtensor<[2,2],f32>) -> !torch.vtensor<[2,3],f32> {
    %dim = torch.constant.int 1
    %index = torch.vtensor.literal(dense<[[2, 0], [1, 2]]> : tensor<2x2xsi64>) : !torch.vtensor<[2,2],si64>
    %result = torch.aten.scatter.src %data, %dim, %index, %src : !torch.vtensor<[2,3],f32>, !torch.int, !torch.vtensor<[2,2],si64>, !torch.vtensor<[2,2],f32> -> !torch.vtensor<[2,3],f32>
    return %result : !torch.vtensor<[2,3],f32>
  }
  // A literal one_hot with an inferred depth folds to a constant.
  // CHECK-LABEL: func.func @one_hot(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context) -> tensor<2x3xi64>
  // CHECK: [[OUT:%.*]] = hip.constant {value = dense<{{\[\[}}0, 0, 1], [1, 0, 0{{\]\]}}> : tensor<2x3xi64>} : tensor<2x3xi64>
  // CHECK: return [[OUT]] : tensor<2x3xi64>
  // CHECK-NOT: torch.
  func.func @one_hot() -> !torch.vtensor<[2,3],si64> {
    %depth = torch.constant.int -1
    %index = torch.vtensor.literal(dense<[2, 0]> : tensor<2xsi64>) : !torch.vtensor<[2],si64>
    %result = torch.aten.one_hot %index, %depth : !torch.vtensor<[2],si64>, !torch.int -> !torch.vtensor<[2,3],si64>
    return %result : !torch.vtensor<[2,3],si64>
  }
  // upsample_nearest2d.vec doubles each spatial axis with one gather per axis.
  // CHECK-LABEL: func.func @nearest(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<1x1x2x2xf32>) -> tensor<1x1x4x4xf32>
  // CHECK: [[H:%.*]] = hip.gather([[CTX]]) ins([[IN]], {{.*}} : tensor<1x1x2x2xf32>, tensor<4xi64>) outs({{.*}} : tensor<1x1x4x2xf32>) {axis = 2 : i64} : tensor<1x1x4x2xf32>
  // CHECK: [[W:%.*]] = hip.gather([[CTX]]) ins([[H]], {{.*}} : tensor<1x1x4x2xf32>, tensor<4xi64>) outs({{.*}} : tensor<1x1x4x4xf32>) {axis = 3 : i64} : tensor<1x1x4x4xf32>
  // CHECK: return [[W]] : tensor<1x1x4x4xf32>
  // CHECK-NOT: torch.
  func.func @nearest(%data: !torch.vtensor<[1,1,2,2],f32>) -> !torch.vtensor<[1,1,4,4],f32> {
    %four = torch.constant.int 4
    %size = torch.prim.ListConstruct %four, %four : (!torch.int, !torch.int) -> !torch.list<int>
    %none = torch.constant.none
    %result = torch.aten.upsample_nearest2d.vec %data, %size, %none : !torch.vtensor<[1,1,2,2],f32>, !torch.list<int>, !torch.none -> !torch.vtensor<[1,1,4,4],f32>
    return %result : !torch.vtensor<[1,1,4,4],f32>
  }
  // Constant coordinates are normalized: the row -1 of a two-row tensor becomes 1.
  // CHECK-LABEL: func.func @index_put(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x3xf32>, [[VAL:%[a-z0-9_]+]]: tensor<2xf32>) -> tensor<2x3xf32>
  // CHECK: [[COORD:%.*]] = hip.constant {value = dense<{{\[\[}}0, 2], [1, 0{{\]\]}}> : tensor<2x2xi64>} : tensor<2x2xi64>
  // CHECK: [[OUT:%.*]] = hip.scatter_nd([[CTX]]) ins([[IN]], [[COORD]], [[VAL]] : tensor<2x3xf32>, tensor<2x2xi64>, tensor<2xf32>) outs({{.*}} : tensor<2x3xf32>) : tensor<2x3xf32>
  // CHECK: return [[OUT]] : tensor<2x3xf32>
  // CHECK-NOT: torch.
  func.func @index_put(%data: !torch.vtensor<[2,3],f32>, %values: !torch.vtensor<[2],f32>) -> !torch.vtensor<[2,3],f32> {
    %rows = torch.vtensor.literal(dense<[0, -1]> : tensor<2xsi64>) : !torch.vtensor<[2],si64>
    %cols = torch.vtensor.literal(dense<[2, 0]> : tensor<2xsi64>) : !torch.vtensor<[2],si64>
    %indices = torch.prim.ListConstruct %rows, %cols : (!torch.vtensor<[2],si64>, !torch.vtensor<[2],si64>) -> !torch.list<vtensor>
    %false = torch.constant.bool false
    %result = torch.aten.index_put.hacked_twin %data, %indices, %values, %false : !torch.vtensor<[2,3],f32>, !torch.list<vtensor>, !torch.vtensor<[2],f32>, !torch.bool -> !torch.vtensor<[2,3],f32>
    return %result : !torch.vtensor<[2,3],f32>
  }
}
