// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// log_softmax is the row kernel with log_output: one launch, no softmax+log.
// CHECK-LABEL: func.func @log_softmax
// CHECK: hip.miopen.softmax
// CHECK-SAME: log_output = true
// CHECK-NOT: hip.log
// CHECK-NOT: torch.aten
func.func @log_softmax(%x: !torch.vtensor<[2,5],f32>) -> !torch.vtensor<[2,5],f32> {
  %dim = torch.constant.int -1
  %none = torch.constant.none
  %r = torch.aten.log_softmax.int %x, %dim, %none : !torch.vtensor<[2,5],f32>, !torch.int, !torch.none -> !torch.vtensor<[2,5],f32>
  return %r : !torch.vtensor<[2,5],f32>
}

// -----

// A softmax over an inner axis uses the strided kernel, with no transpose.
// CHECK-LABEL: func.func @softmax_axis1
// CHECK: hip.miopen.softmax
// CHECK-SAME: axis = 1
// CHECK-NOT: hip.transpose
func.func @softmax_axis1(%x: !torch.vtensor<[2,5,3],f32>) -> !torch.vtensor<[2,5,3],f32> {
  %dim = torch.constant.int 1
  %none = torch.constant.none
  %r = torch.aten.softmax.int %x, %dim, %none : !torch.vtensor<[2,5,3],f32>, !torch.int, !torch.none -> !torch.vtensor<[2,5,3],f32>
  return %r : !torch.vtensor<[2,5,3],f32>
}
