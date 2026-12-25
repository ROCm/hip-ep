// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: bilinear resize.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.resize([[CTX]]) ins({{.*}} : tensor<1x1x2x3xf16>) outs({{.*}} : tensor<1x1x4x5xf16>) {coord_transform = 0 : i64, mode = 1 : i64, nearest_mode = 0 : i64} : tensor<1x1x4x5xf16>
// CHECK: hip.resize([[CTX]]) ins({{.*}} : tensor<1x1x2x3xf16>) outs({{.*}} : tensor<1x1x4x5xf16>) {coord_transform = 2 : i64, mode = 1 : i64, nearest_mode = 0 : i64} : tensor<1x1x4x5xf16>
// CHECK: hip.resize([[CTX]]) ins({{.*}} : tensor<1x1x2x3xf16>) outs({{.*}} : tensor<1x1x4x6xf16>) {coord_transform = 0 : i64, mode = 1 : i64, nearest_mode = 0 : i64} : tensor<1x1x4x6xf16>
// CHECK: return {{.*}}, {{.*}}, {{.*}} : tensor<1x1x4x5xf16>, tensor<1x1x4x5xf16>, tensor<1x1x4x6xf16>
// CHECK-NOT: torch.

module {
  func.func @main(%input: !torch.vtensor<[1,1,2,3],f16>) -> (!torch.vtensor<[1,1,4,5],f16>, !torch.vtensor<[1,1,4,5],f16>, !torch.vtensor<[1,1,4,6],f16>) {
    %four = torch.constant.int 4
    %five = torch.constant.int 5
    %false = torch.constant.bool false
    %true = torch.constant.bool true
    %none = torch.constant.none
    %size = torch.prim.ListConstruct %four, %five : (!torch.int, !torch.int) -> !torch.list<int>
    %linear = torch.aten.upsample_bilinear2d %input, %size, %false, %none, %none : !torch.vtensor<[1,1,2,3],f16>, !torch.list<int>, !torch.bool, !torch.none, !torch.none -> !torch.vtensor<[1,1,4,5],f16>
    %corners = torch.aten.upsample_bilinear2d.vec %input, %size, %true, %none : !torch.vtensor<[1,1,2,3],f16>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[1,1,4,5],f16>
    %two = torch.constant.float 2.000000e+00
    %scales = torch.prim.ListConstruct %two, %two : (!torch.float, !torch.float) -> !torch.list<float>
    %scaled = torch.aten.upsample_bilinear2d.vec %input, %none, %false, %scales : !torch.vtensor<[1,1,2,3],f16>, !torch.none, !torch.bool, !torch.list<float> -> !torch.vtensor<[1,1,4,6],f16>
    return %linear, %corners, %scaled : !torch.vtensor<[1,1,4,5],f16>, !torch.vtensor<[1,1,4,5],f16>, !torch.vtensor<[1,1,4,6],f16>
  }
}
