// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: elementwise math.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<1x4xf16>) outs({{.*}} : tensor<1x4xf32>) {to = 1 : i64} : tensor<1x4xf32>
// CHECK: hip.constant {value = dense<5.65685415> : tensor<f32>} : tensor<f32>
// CHECK: hip.div([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x4xf32>, tensor<f32>) outs({{.*}} : tensor<1x4xf32>) : tensor<1x4xf32>
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<1x4xf32>) outs({{.*}} : tensor<1x4xf16>) {to = 10 : i64} : tensor<1x4xf16>
// CHECK: hip.gelu([[CTX]]) ins({{.*}} : tensor<1x4xf16>) outs({{.*}} : tensor<1x4xf16>) : tensor<1x4xf16>
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<1x4xi1>) outs({{.*}} : tensor<1x4xf32>) {to = 1 : i64} : tensor<1x4xf32>
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<1x4xi64>) outs({{.*}} : tensor<1x4xf32>) {to = 1 : i64} : tensor<1x4xf32>
// CHECK: hip.add([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x4xf32>, tensor<1x4xf32>) outs({{.*}} : tensor<1x4xf32>) -> tensor<1x4xf32>
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<1x4xf32>) outs({{.*}} : tensor<1x4xi1>) {to = 9 : i64} : tensor<1x4xi1>
// CHECK: hip.sin([[CTX]]) ins({{.*}} : tensor<1x4xf32>) outs({{.*}} : tensor<1x4xf32>) : tensor<1x4xf32>
// CHECK: hip.cos([[CTX]]) ins({{.*}} : tensor<1x4xf32>) outs({{.*}} : tensor<1x4xf32>) : tensor<1x4xf32>
// CHECK: hip.exp([[CTX]]) ins({{.*}} : tensor<1x4xf32>) outs({{.*}} : tensor<1x4xf32>) : tensor<1x4xf32>
// CHECK: return {{.*}}, {{.*}}, {{.*}} : tensor<1x4xf16>, tensor<1x4xf32>, tensor<1x4xi1>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @mixed_add(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<1x4xf16>) outs({{.*}} : tensor<1x4xf32>) {to = 1 : i64} : tensor<1x4xf32>
// CHECK: hip.add([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x4xf32>, tensor<1x4xf32>) outs({{.*}} : tensor<1x4xf32>) -> tensor<1x4xf32>
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<1x4xf16>) outs({{.*}} : tensor<1x4xf32>) {to = 1 : i64} : tensor<1x4xf32>
// CHECK: hip.add([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x4xf32>, tensor<1x4xf32>) outs({{.*}} : tensor<1x4xf32>) -> tensor<1x4xf32>
// CHECK: return {{.*}} : tensor<1x4xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%x: !torch.vtensor<[1,4],f16>, %mask: !torch.vtensor<[1,4],i1>, %ids: !torch.vtensor<[1,4],si64>) -> (!torch.vtensor<[1,4],f16>, !torch.vtensor<[1,4],f32>, !torch.vtensor<[1,4],i1>) {
    %divisor = torch.constant.float 5.656854249492381
    %approx = torch.constant.str "none"
    %none = torch.constant.none
    %false = torch.constant.bool false
    %f32 = torch.constant.int 6
    %bool = torch.constant.int 11
    %alpha = torch.constant.int 1
    %scaled = torch.aten.div.Scalar %x, %divisor : !torch.vtensor<[1,4],f16>, !torch.float -> !torch.vtensor<[1,4],f16>
    %activation = torch.aten.gelu %scaled, %approx : !torch.vtensor<[1,4],f16>, !torch.str -> !torch.vtensor<[1,4],f16>
    %mask_float = torch.aten.to.dtype %mask, %f32, %false, %false, %none : !torch.vtensor<[1,4],i1>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,4],f32>
    %id_float = torch.aten.to.dtype %ids, %f32, %false, %false, %none : !torch.vtensor<[1,4],si64>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,4],f32>
    %sum = torch.aten.add.Tensor %mask_float, %id_float, %alpha : !torch.vtensor<[1,4],f32>, !torch.vtensor<[1,4],f32>, !torch.int -> !torch.vtensor<[1,4],f32>
    %as_bool = torch.aten.to.dtype %sum, %bool, %false, %false, %none : !torch.vtensor<[1,4],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,4],i1>
    %sine = torch.aten.sin %sum : !torch.vtensor<[1,4],f32> -> !torch.vtensor<[1,4],f32>
    %cosine = torch.aten.cos %sine : !torch.vtensor<[1,4],f32> -> !torch.vtensor<[1,4],f32>
    %exp = torch.aten.exp %cosine : !torch.vtensor<[1,4],f32> -> !torch.vtensor<[1,4],f32>
    return %activation, %exp, %as_bool : !torch.vtensor<[1,4],f16>, !torch.vtensor<[1,4],f32>, !torch.vtensor<[1,4],i1>
  }

  func.func @mixed_add(%half: !torch.vtensor<[1,4],f16>, %float: !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[1,4],f32> {
    %alpha = torch.constant.int 1
    %lhs_half = torch.aten.add.Tensor %half, %float, %alpha : !torch.vtensor<[1,4],f16>, !torch.vtensor<[1,4],f32>, !torch.int -> !torch.vtensor<[1,4],f32>
    %rhs_half = torch.aten.add.Tensor %lhs_half, %half, %alpha : !torch.vtensor<[1,4],f32>, !torch.vtensor<[1,4],f16>, !torch.int -> !torch.vtensor<[1,4],f32>
    return %rhs_half : !torch.vtensor<[1,4],f32>
  }
}
