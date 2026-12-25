// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// upsample_linear1d takes its output extent from the result type. A scale
// reaches hip.resize as `scales` only where the kernel's extent ratio would
// sample differently, and never with align_corners.

module {
  // 3 * 1.5 = 4.5 samples differently from the extent ratio 4 / 3, so the
  // factor reaches the kernel.
  // CHECK-LABEL: func.func @scale_factors(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<1x2x3xf32>) -> tensor<1x2x4xf32>
  // CHECK: [[OUT:%[0-9]+]] = hip.resize([[CTX]]) ins([[IN]] : tensor<1x2x3xf32>) outs({{%[0-9]+}} : tensor<1x2x4xf32>) {coord_transform = 0 : i64, mode = 1 : i64, nearest_mode = 0 : i64, scales = [1.000000e+00, 1.000000e+00, 1.500000e+00]} : tensor<1x2x4xf32>
  // CHECK-NEXT: return [[OUT]] : tensor<1x2x4xf32>
  func.func @scale_factors(%x: !torch.vtensor<[1,2,3],f32>) -> !torch.vtensor<[1,2,4],f32> {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %factor = torch.constant.float 1.500000e+00
    %factors = torch.prim.ListConstruct %factor : (!torch.float) -> !torch.list<float>
    %r = torch.operator "torch.aten.upsample_linear1d.vec"(%x, %none, %false, %factors) : (!torch.vtensor<[1,2,3],f32>, !torch.none, !torch.bool, !torch.list<float>) -> !torch.vtensor<[1,2,4],f32>
    return %r : !torch.vtensor<[1,2,4],f32>
  }
  // The base op reads its scale from the float operand next to the size.
  // CHECK-LABEL: func.func @scales(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<1x2x5xf16>) -> tensor<1x2x3xf16>
  // CHECK: [[OUT:%[0-9]+]] = hip.resize([[CTX]]) ins([[IN]] : tensor<1x2x5xf16>) outs({{%[0-9]+}} : tensor<1x2x3xf16>) {coord_transform = 0 : i64, mode = 1 : i64, nearest_mode = 0 : i64, scales = [1.000000e+00, 1.000000e+00, 7.500000e-01]} : tensor<1x2x3xf16>
  // CHECK-NEXT: return [[OUT]] : tensor<1x2x3xf16>
  func.func @scales(%x: !torch.vtensor<[1,2,5],f16>) -> !torch.vtensor<[1,2,3],f16> {
    %false = torch.constant.bool false
    %three = torch.constant.int 3
    %size = torch.prim.ListConstruct %three : (!torch.int) -> !torch.list<int>
    %scale = torch.constant.float 7.500000e-01
    %r = torch.operator "torch.aten.upsample_linear1d"(%x, %size, %false, %scale) : (!torch.vtensor<[1,2,5],f16>, !torch.list<int>, !torch.bool, !torch.float) -> !torch.vtensor<[1,2,3],f16>
    return %r : !torch.vtensor<[1,2,3],f16>
  }
  // A factor equal to the extent ratio needs no scales.
  // CHECK-LABEL: func.func @exact_scale(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<1x2x3xf32>) -> tensor<1x2x6xf32>
  // CHECK: [[OUT:%[0-9]+]] = hip.resize([[CTX]]) ins([[IN]] : tensor<1x2x3xf32>) outs({{%[0-9]+}} : tensor<1x2x6xf32>) {coord_transform = 0 : i64, mode = 1 : i64, nearest_mode = 0 : i64} : tensor<1x2x6xf32>
  // CHECK-NEXT: return [[OUT]] : tensor<1x2x6xf32>
  func.func @exact_scale(%x: !torch.vtensor<[1,2,3],f32>) -> !torch.vtensor<[1,2,6],f32> {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %factor = torch.constant.float 2.000000e+00
    %factors = torch.prim.ListConstruct %factor : (!torch.float) -> !torch.list<float>
    %r = torch.operator "torch.aten.upsample_linear1d.vec"(%x, %none, %false, %factors) : (!torch.vtensor<[1,2,3],f32>, !torch.none, !torch.bool, !torch.list<float>) -> !torch.vtensor<[1,2,6],f32>
    return %r : !torch.vtensor<[1,2,6],f32>
  }
  // align_corners samples by the extents whatever the factor.
  // CHECK-LABEL: func.func @align_corners(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<1x2x3xf32>) -> tensor<1x2x4xf32>
  // CHECK: [[OUT:%[0-9]+]] = hip.resize([[CTX]]) ins([[IN]] : tensor<1x2x3xf32>) outs({{%[0-9]+}} : tensor<1x2x4xf32>) {coord_transform = 2 : i64, mode = 1 : i64, nearest_mode = 0 : i64} : tensor<1x2x4xf32>
  // CHECK-NEXT: return [[OUT]] : tensor<1x2x4xf32>
  func.func @align_corners(%x: !torch.vtensor<[1,2,3],f32>) -> !torch.vtensor<[1,2,4],f32> {
    %none = torch.constant.none
    %true = torch.constant.bool true
    %factor = torch.constant.float 1.500000e+00
    %factors = torch.prim.ListConstruct %factor : (!torch.float) -> !torch.list<float>
    %r = torch.operator "torch.aten.upsample_linear1d.vec"(%x, %none, %true, %factors) : (!torch.vtensor<[1,2,3],f32>, !torch.none, !torch.bool, !torch.list<float>) -> !torch.vtensor<[1,2,4],f32>
    return %r : !torch.vtensor<[1,2,4],f32>
  }
}
