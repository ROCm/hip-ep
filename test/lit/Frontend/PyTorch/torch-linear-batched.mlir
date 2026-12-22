// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A linear over an input of rank three or more is one GEMM: the leading
// dimensions collapse into the row dimension, the bias is the GEMM's beta
// term, and the result expands back. The reshapes are views, so no kernel
// launches or copies besides the GEMM.

func.func @linear3(%x: !torch.vtensor<[2,3,8],f32>, %w: !torch.vtensor<[4,8],f32>, %b: !torch.vtensor<[4],f32>) -> !torch.vtensor<[2,3,4],f32> {
  %r = torch.aten.linear %x, %w, %b : !torch.vtensor<[2,3,8],f32>, !torch.vtensor<[4,8],f32>, !torch.vtensor<[4],f32> -> !torch.vtensor<[2,3,4],f32>
  return %r : !torch.vtensor<[2,3,4],f32>
}

// CHECK-LABEL: func.func @linear3(
// CHECK: %[[X:.*]] = tensor.collapse_shape %{{.*}} {{\[\[}}0, 1], [2]] : tensor<2x3x8xf32> into tensor<6x8xf32>
// CHECK: hip.gemm({{.*}}) ins(%[[X]], %{{.*}}, %{{.*}} : tensor<6x8xf32>, tensor<4x8xf32>, tensor<4xf32>) outs({{.*}} : tensor<6x4xf32>) {transB = 1 : i64} : tensor<6x4xf32>
// CHECK: tensor.expand_shape %{{.*}} {{\[\[}}0, 1], [2]] output_shape [2, 3, 4] : tensor<6x4xf32> into tensor<2x3x4xf32>
// CHECK-NOT: torch.

// -----

func.func @linear4(%x: !torch.vtensor<[2,3,5,8],f16>, %w: !torch.vtensor<[4,8],f16>) -> !torch.vtensor<[2,3,5,4],f16> {
  %none = torch.constant.none
  %r = torch.aten.linear %x, %w, %none : !torch.vtensor<[2,3,5,8],f16>, !torch.vtensor<[4,8],f16>, !torch.none -> !torch.vtensor<[2,3,5,4],f16>
  return %r : !torch.vtensor<[2,3,5,4],f16>
}

// CHECK-LABEL: func.func @linear4(
// CHECK: tensor.collapse_shape %{{.*}} {{\[\[}}0, 1, 2], [3]] : tensor<2x3x5x8xf16> into tensor<30x8xf16>
// CHECK: hip.gemm({{.*}}) ins({{.*}}, {{.*}} : tensor<30x8xf16>, tensor<4x8xf16>) outs({{.*}} : tensor<30x4xf16>) {transB = 1 : i64} : tensor<30x4xf16>
// CHECK: tensor.expand_shape %{{.*}} {{\[\[}}0, 1, 2], [3]] output_shape [2, 3, 5, 4] : tensor<30x4xf16> into tensor<2x3x5x4xf16>
// CHECK-NOT: torch.

// -----

func.func @linear_dyn(%x: !torch.vtensor<[?,3,8],f32>, %w: !torch.vtensor<[4,8],f32>) -> !torch.vtensor<[?,3,4],f32> {
  %none = torch.constant.none
  %r = torch.aten.linear %x, %w, %none : !torch.vtensor<[?,3,8],f32>, !torch.vtensor<[4,8],f32>, !torch.none -> !torch.vtensor<[?,3,4],f32>
  return %r : !torch.vtensor<[?,3,4],f32>
}

// A dynamic batch stays dynamic through the collapse and the expand.

// CHECK-LABEL: func.func @linear_dyn(
// CHECK: tensor.collapse_shape %{{.*}} {{\[\[}}0, 1], [2]] : tensor<?x3x8xf32> into tensor<?x8xf32>
// CHECK: hip.gemm({{.*}}) ins({{.*}}, {{.*}} : tensor<?x8xf32>, tensor<4x8xf32>) outs({{.*}} : tensor<?x4xf32>) {transB = 1 : i64} : tensor<?x4xf32>
// CHECK: tensor.expand_shape %{{.*}} {{\[\[}}0, 1], [2]] output_shape [%{{.*}}, 3, 4] : tensor<?x4xf32> into tensor<?x3x4xf32>
// CHECK-NOT: torch.
