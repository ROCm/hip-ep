// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// ATen ops that are one HIP op: round, sgn, tril/triu and the reductions over
// every axis.

func.func @round(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %r = torch.aten.round %x : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}

// CHECK-LABEL: func.func @round(
// CHECK: hip.round({{.*}}) ins({{.*}} : tensor<2x3xf32>) outs({{.*}}) : tensor<2x3xf32>
// CHECK-NOT: torch.

// -----

// aten.sgn is aten.sign for real tensors: NaN lanes are zeroed as torch does.
func.func @sgn(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %r = torch.aten.sgn %x : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}

// CHECK-LABEL: func.func @sgn(
// CHECK: hip.sign({{.*}}) ins({{.*}} : tensor<2x3xf32>)
// CHECK: hip.isnan({{.*}})
// CHECK: hip.where({{.*}})
// CHECK-NOT: torch.

// -----

func.func @tril(%x: !torch.vtensor<[2,4,4],f32>) -> !torch.vtensor<[2,4,4],f32> {
  %d = torch.constant.int -1
  %r = torch.aten.tril %x, %d : !torch.vtensor<[2,4,4],f32>, !torch.int -> !torch.vtensor<[2,4,4],f32>
  return %r : !torch.vtensor<[2,4,4],f32>
}

// CHECK-LABEL: func.func @tril(
// CHECK: hip.trilu({{.*}}) ins({{.*}} : tensor<2x4x4xf32>) outs({{.*}}) {k = -1 : si64, upper = 0 : si64} : tensor<2x4x4xf32>
// CHECK-NOT: torch.

// -----

func.func @triu(%x: !torch.vtensor<[4,4],f16>) -> !torch.vtensor<[4,4],f16> {
  %d = torch.constant.int 1
  %r = torch.aten.triu %x, %d : !torch.vtensor<[4,4],f16>, !torch.int -> !torch.vtensor<[4,4],f16>
  return %r : !torch.vtensor<[4,4],f16>
}

// CHECK-LABEL: func.func @triu(
// CHECK: hip.trilu({{.*}}) ins({{.*}} : tensor<4x4xf16>) outs({{.*}}) {k = 1 : si64} : tensor<4x4xf16>
// CHECK-NOT: torch.

// -----

func.func @sum(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[],f32> {
  %none = torch.constant.none
  %r = torch.aten.sum %x, %none : !torch.vtensor<[2,3],f32>, !torch.none -> !torch.vtensor<[],f32>
  return %r : !torch.vtensor<[],f32>
}

// CHECK-LABEL: func.func @sum(
// CHECK: hip.reduce_sum({{.*}}) ins({{.*}} : tensor<2x3xf32>, tensor<2xi64>) outs({{.*}} : tensor<f32>) {keepdims = 0 : i64, reduced_axes = array<i64: 0, 1>} : tensor<f32>
// CHECK-NOT: torch.

// -----

func.func @mean(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[],f32> {
  %none = torch.constant.none
  %r = torch.aten.mean %x, %none : !torch.vtensor<[2,3],f32>, !torch.none -> !torch.vtensor<[],f32>
  return %r : !torch.vtensor<[],f32>
}

// CHECK-LABEL: func.func @mean(
// CHECK: hip.reduce_mean({{.*}}) ins({{.*}} : tensor<2x3xf32>, tensor<2xi64>) outs({{.*}} : tensor<f32>) {keepdims = 0 : i64, reduced_axes = array<i64: 0, 1>} : tensor<f32>
// CHECK-NOT: torch.

// -----

func.func @prod(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[],f32> {
  %none = torch.constant.none
  %r = torch.aten.prod %x, %none : !torch.vtensor<[2,3],f32>, !torch.none -> !torch.vtensor<[],f32>
  return %r : !torch.vtensor<[],f32>
}

// CHECK-LABEL: func.func @prod(
// CHECK: hip.reduce_prod({{.*}}) ins({{.*}} : tensor<2x3xf32>, tensor<2xi64>) outs({{.*}} : tensor<f32>) {keepdims = 0 : i64, reduced_axes = array<i64: 0, 1>} : tensor<f32>
// CHECK-NOT: torch.
