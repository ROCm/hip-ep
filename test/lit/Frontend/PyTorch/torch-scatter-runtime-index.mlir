// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// The scatter kernel wraps a negative index and skips one outside the axis, so
// indices that are only known at run time lower.

// CHECK-LABEL: func.func @scatter_src
// CHECK: hip.scatter_elements({{.*}}) {axis = 1 : i64} : tensor<2x4xf32>
// CHECK-NOT: torch.aten
func.func @scatter_src(%x: !torch.vtensor<[2,4],f32>, %index: !torch.vtensor<[2,1],si64>, %src: !torch.vtensor<[2,1],f32>) -> !torch.vtensor<[2,4],f32> {
  %dim = torch.constant.int 1
  %r = torch.aten.scatter.src %x, %dim, %index, %src : !torch.vtensor<[2,4],f32>, !torch.int, !torch.vtensor<[2,1],si64>, !torch.vtensor<[2,1],f32> -> !torch.vtensor<[2,4],f32>
  return %r : !torch.vtensor<[2,4],f32>
}

// -----

// CHECK-LABEL: func.func @scatter_add
// CHECK: hip.scatter_elements({{.*}}) {axis = 1 : i64, reduction = "add"} : tensor<2x4xf32>
// CHECK-NOT: torch.aten
func.func @scatter_add(%x: !torch.vtensor<[2,4],f32>, %index: !torch.vtensor<[2,3],si64>, %src: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,4],f32> {
  %dim = torch.constant.int 1
  %r = torch.aten.scatter_add %x, %dim, %index, %src : !torch.vtensor<[2,4],f32>, !torch.int, !torch.vtensor<[2,3],si64>, !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,4],f32>
  return %r : !torch.vtensor<[2,4],f32>
}

// -----

// index_copy writes the rows of source named by a vector index, as scatter with
// the index viewed along dim and expanded to the shape of source.

// CHECK-LABEL: func.func @index_copy
// CHECK: hip.expand
// CHECK: hip.scatter_elements({{.*}}) {axis = 1 : i64} : tensor<2x5x3xf32>
// CHECK-NOT: torch.
func.func @index_copy(%cache: !torch.vtensor<[2,5,3],f32>, %index: !torch.vtensor<[2],si64>, %source: !torch.vtensor<[2,2,3],f32>) -> !torch.vtensor<[2,5,3],f32> {
  %dim = torch.constant.int 1
  %r = torch.operator "torch.aten.index_copy"(%cache, %dim, %index, %source) : (!torch.vtensor<[2,5,3],f32>, !torch.int, !torch.vtensor<[2],si64>, !torch.vtensor<[2,2,3],f32>) -> !torch.vtensor<[2,5,3],f32>
  return %r : !torch.vtensor<[2,5,3],f32>
}

// -----

// CHECK-LABEL: func.func @index_add_alpha
// CHECK: hip.mul
// CHECK: hip.scatter_elements({{.*}}) {reduction = "add"} : tensor<4x3xf32>
// CHECK-NOT: torch.
func.func @index_add_alpha(%x: !torch.vtensor<[4,3],f32>, %index: !torch.vtensor<[2],si64>, %source: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[4,3],f32> {
  %dim = torch.constant.int 0
  %alpha = torch.constant.float 2.000000e+00
  %r = torch.operator "torch.aten.index_add"(%x, %dim, %index, %source, %alpha) : (!torch.vtensor<[4,3],f32>, !torch.int, !torch.vtensor<[2],si64>, !torch.vtensor<[2,3],f32>, !torch.float) -> !torch.vtensor<[4,3],f32>
  return %r : !torch.vtensor<[4,3],f32>
}

// -----

// A constant index of select_scatter is a rank-reducing insert, with no kernel.

// CHECK-LABEL: func.func @select_scatter
// CHECK: tensor.insert_slice {{.*}} : tensor<2x3xf32> into tensor<2x4x3xf32>
// CHECK-NOT: torch.aten
func.func @select_scatter(%x: !torch.vtensor<[2,4,3],f32>, %src: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,4,3],f32> {
  %dim = torch.constant.int 1
  %index = torch.constant.int -1
  %r = torch.aten.select_scatter %x, %src, %dim, %index : !torch.vtensor<[2,4,3],f32>, !torch.vtensor<[2,3],f32>, !torch.int, !torch.int -> !torch.vtensor<[2,4,3],f32>
  return %r : !torch.vtensor<[2,4,3],f32>
}

// -----

// one_hot over run-time indices with a given depth.

// CHECK-LABEL: func.func @one_hot_runtime
// CHECK: hip.one_hot({{.*}}) outs({{.*}} : tensor<2x3x4xi64>) : tensor<2x3x4xi64>
// CHECK-NOT: torch.aten
func.func @one_hot_runtime(%ids: !torch.vtensor<[2,3],si64>) -> !torch.vtensor<[2,3,4],si64> {
  %depth = torch.constant.int 4
  %r = torch.aten.one_hot %ids, %depth : !torch.vtensor<[2,3],si64>, !torch.int -> !torch.vtensor<[2,3,4],si64>
  return %r : !torch.vtensor<[2,3,4],si64>
}
