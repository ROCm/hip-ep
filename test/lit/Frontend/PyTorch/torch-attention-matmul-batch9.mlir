// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Attention scores over [batch, heads, query, key] are one batched matmul.

// CHECK-LABEL: func.func @matmul_rank4
// CHECK: tensor.collapse_shape
// CHECK: tensor.collapse_shape
// CHECK: hip.matmul
// CHECK: tensor.expand_shape
// CHECK-NOT: torch.aten
func.func @matmul_rank4(%q: !torch.vtensor<[2,3,5,4],f32>, %k: !torch.vtensor<[2,3,4,6],f32>) -> !torch.vtensor<[2,3,5,6],f32> {
  %r = torch.aten.matmul %q, %k : !torch.vtensor<[2,3,5,4],f32>, !torch.vtensor<[2,3,4,6],f32> -> !torch.vtensor<[2,3,5,6],f32>
  return %r : !torch.vtensor<[2,3,5,6],f32>
}

// -----

// A mask that broadcasts the input to a larger result expands it first.

// CHECK-LABEL: func.func @masked_fill_broadcast
// CHECK: hip.expand
// CHECK: hip.where
// CHECK-NOT: torch.aten
func.func @masked_fill_broadcast(%x: !torch.vtensor<[2,1,1,6],f32>, %m: !torch.vtensor<[1,1,6,6],i1>) -> !torch.vtensor<[2,1,6,6],f32> {
  %v = torch.constant.float -1.000000e+09
  %r = torch.aten.masked_fill.Scalar %x, %m, %v : !torch.vtensor<[2,1,1,6],f32>, !torch.vtensor<[1,1,6,6],i1>, !torch.float -> !torch.vtensor<[2,1,6,6],f32>
  return %r : !torch.vtensor<[2,1,6,6],f32>
}
