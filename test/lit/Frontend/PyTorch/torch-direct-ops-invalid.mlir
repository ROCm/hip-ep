// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: not hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip 2>&1 | FileCheck %s

// tril needs a matrix, and a reduction over every axis needs an axis to
// reduce: neither lowers a rank-0 or rank-1 input it cannot express.

// CHECK: failed to legalize operation 'torch.aten.tril'
func.func @tril_vector(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
  %d = torch.constant.int 0
  %r = torch.aten.tril %x, %d : !torch.vtensor<[4],f32>, !torch.int -> !torch.vtensor<[4],f32>
  return %r : !torch.vtensor<[4],f32>
}

// -----

// CHECK: failed to legalize operation 'torch.aten.sum'
func.func @sum_scalar(%x: !torch.vtensor<[],f32>) -> !torch.vtensor<[],f32> {
  %none = torch.constant.none
  %r = torch.aten.sum %x, %none : !torch.vtensor<[],f32>, !torch.none -> !torch.vtensor<[],f32>
  return %r : !torch.vtensor<[],f32>
}
