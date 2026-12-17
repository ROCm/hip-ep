// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// all.dim and all lower to an integer count of false elements compared with
// zero, so a Boolean tensor needs no Boolean reduction.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x3xi1>
// CHECK-SAME: -> (tensor<2xi1>, tensor<i1>)
// CHECK: [[ZERO:%.*]] = hip.constant {value = dense<0> : tensor<i64>} : tensor<i64>
// CHECK: [[ONE:%.*]] = hip.constant {value = dense<1> : tensor<i64>} : tensor<i64>
// CHECK: [[MASK:%.*]] = hip.where([[CTX]]) ins([[IN]], [[ZERO]], [[ONE]] : tensor<2x3xi1>, tensor<i64>, tensor<i64>) outs({{.*}} : tensor<2x3xi64>) : tensor<2x3xi64>
// CHECK: [[SUM:%.*]] = hip.reduce_sum([[CTX]]) ins([[MASK]], {{.*}} : tensor<2x3xi64>, tensor<1xi64>) outs({{.*}} : tensor<2xi64>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<2xi64>
// CHECK: [[DIM:%.*]] = hip.equal([[CTX]]) ins([[SUM]], [[ZERO]] : tensor<2xi64>, tensor<i64>) outs({{.*}} : tensor<2xi1>) : tensor<2xi1>
// CHECK: hip.reduce_sum([[CTX]]) ins({{.*}} : tensor<2x3xi64>, tensor<2xi64>) outs({{.*}} : tensor<i64>) {keepdims = 0 : i64, reduced_axes = array<i64: 0, 1>} : tensor<i64>
// CHECK: [[ALL:%.*]] = hip.equal([[CTX]]) ins({{.*}} : tensor<i64>, tensor<i64>) outs({{.*}} : tensor<i1>) : tensor<i1>
// CHECK: return [[DIM]], [[ALL]] : tensor<2xi1>, tensor<i1>
// CHECK-NOT: torch.

module {
  func.func @main(%input: !torch.vtensor<[2,3],i1>) -> (!torch.vtensor<[2],i1>, !torch.vtensor<[],i1>) {
    %axis = torch.constant.int 1
    %keep = torch.constant.bool false
    %dim = torch.aten.all.dim %input, %axis, %keep : !torch.vtensor<[2,3],i1>, !torch.int, !torch.bool -> !torch.vtensor<[2],i1>
    %all = torch.aten.all %input : !torch.vtensor<[2,3],i1> -> !torch.vtensor<[],i1>
    return %dim, %all : !torch.vtensor<[2],i1>, !torch.vtensor<[],i1>
  }
}
