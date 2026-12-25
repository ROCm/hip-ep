// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: embedding.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<1x11xi64>) outs({{.*}} : tensor<1x11xi1>) {to = 9 : i64} : tensor<1x11xi1>
// CHECK: hip.gather([[CTX]]) ins({{.*}}, {{.*}} : tensor<3x4xf32>, tensor<1x11xi64>) outs({{.*}} : tensor<1x11x4xf32>) : tensor<1x11x4xf32>
// CHECK: hip.gather([[CTX]]) ins({{.*}}, {{.*}} : tensor<3x4xf32>, tensor<1x11xi64>) outs({{.*}} : tensor<1x11x4xf32>) : tensor<1x11x4xf32>
// CHECK: return {{.*}}, {{.*}}, {{.*}} : tensor<1x11xi1>, tensor<1x11x4xf32>, tensor<1x11x4xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%weight: !torch.vtensor<[3,4],f32>, %ids: !torch.vtensor<[1,11],si64>) -> (!torch.vtensor<[1,11],i1>, !torch.vtensor<[1,11,4],f32>, !torch.vtensor<[1,11,4],f32>) {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %dtype = torch.constant.int 11
    %padding = torch.constant.int 0
    %no_padding = torch.constant.int -1
    %mask = torch.aten.to.dtype %ids, %dtype, %false, %false, %none : !torch.vtensor<[1,11],si64>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,11],i1>
    %with_pad = torch.aten.embedding %weight, %ids, %padding, %false, %false : !torch.vtensor<[3,4],f32>, !torch.vtensor<[1,11],si64>, !torch.int, !torch.bool, !torch.bool -> !torch.vtensor<[1,11,4],f32>
    %without_pad = torch.aten.embedding %weight, %ids, %no_padding, %false, %false : !torch.vtensor<[3,4],f32>, !torch.vtensor<[1,11],si64>, !torch.int, !torch.bool, !torch.bool -> !torch.vtensor<[1,11,4],f32>
    return %mask, %with_pad, %without_pad : !torch.vtensor<[1,11],i1>, !torch.vtensor<[1,11,4],f32>, !torch.vtensor<[1,11,4],f32>
  }
}
