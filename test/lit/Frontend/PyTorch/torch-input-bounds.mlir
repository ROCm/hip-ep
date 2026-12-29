// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: input bounds.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.constant {value = dense<1> : tensor<i64>} : tensor<i64>
// CHECK: hip.constant {value = dense<0> : tensor<i64>} : tensor<i64>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<2x4xi1>, tensor<i64>, tensor<i64>) outs({{.*}} : tensor<2x4xi64>) : tensor<2x4xi64>
// CHECK: hip.reduce_sum([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x4xi64>, tensor<1xi64>) outs({{.*}} : tensor<2xi64>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<2xi64>
// CHECK: hip.reduce_max([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x4xf16>, tensor<2xi64>) outs({{.*}} : tensor<f16>) {keepdims = 0 : i64, reduced_axes = array<i64: 0, 1>} : tensor<f16>
// CHECK: hip.constant {value = dense<-4.998400e+04> : tensor<f16>} : tensor<f16>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x4xf16>, tensor<f16>) outs({{.*}} : tensor<2x4xi1>) : tensor<2x4xi1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<2x4xi1>, tensor<f16>, tensor<2x4xf16>) outs({{.*}} : tensor<2x4xf16>) : tensor<2x4xf16>
// CHECK: hip.constant {value = dense<4.998400e+04> : tensor<f16>} : tensor<f16>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<f16>, tensor<2x4xf16>) outs({{.*}} : tensor<2x4xi1>) : tensor<2x4xi1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<2x4xi1>, tensor<f16>, tensor<2x4xf16>) outs({{.*}} : tensor<2x4xf16>) : tensor<2x4xf16>
// CHECK: hip.floor([[CTX]]) ins({{.*}} : tensor<2x4xf32>) outs({{.*}} : tensor<2x4xf32>) : tensor<2x4xf32>
// CHECK: hip.log([[CTX]]) ins({{.*}} : tensor<2x4xf32>) outs({{.*}} : tensor<2x4xf32>) : tensor<2x4xf32>
// CHECK: return {{.*}}, {{.*}}, {{.*}}, {{.*}} : tensor<2xi64>, tensor<f16>, tensor<2x4xf16>, tensor<2x4xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%mask: !torch.vtensor<[2,4],i1>, %half: !torch.vtensor<[2,4],f16>, %full: !torch.vtensor<[2,4],f32>) -> (!torch.vtensor<[2],si64>, !torch.vtensor<[],f16>, !torch.vtensor<[2,4],f16>, !torch.vtensor<[2,4],f32>) {
    %false = torch.constant.bool false
    %none = torch.constant.none
    %minus_one = torch.constant.int -1
    %lower = torch.constant.int -50000
    %upper = torch.constant.int 50000
    %axes = torch.prim.ListConstruct %minus_one : (!torch.int) -> !torch.list<int>
    %count = torch.aten.sum.dim_IntList %mask, %axes, %false, %none : !torch.vtensor<[2,4],i1>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[2],si64>
    %maximum = torch.aten.max %half : !torch.vtensor<[2,4],f16> -> !torch.vtensor<[],f16>
    %clamped = torch.aten.clamp %half, %lower, %upper : !torch.vtensor<[2,4],f16>, !torch.int, !torch.int -> !torch.vtensor<[2,4],f16>
    %floor = torch.aten.floor %full : !torch.vtensor<[2,4],f32> -> !torch.vtensor<[2,4],f32>
    %log = torch.aten.log %floor : !torch.vtensor<[2,4],f32> -> !torch.vtensor<[2,4],f32>
    return %count, %maximum, %clamped, %log : !torch.vtensor<[2],si64>, !torch.vtensor<[],f16>, !torch.vtensor<[2,4],f16>, !torch.vtensor<[2,4],f32>
  }
}
