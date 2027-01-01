// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// CHECK-LABEL: func.func @fill_float
// CHECK: hip.constant
// CHECK: hip.where
// CHECK-NOT: torch.aten
func.func @fill_float(%x: !torch.vtensor<[2,4],f32>, %m: !torch.vtensor<[2,4],i1>) -> !torch.vtensor<[2,4],f32> {
  %v = torch.constant.float -1.000000e+09
  %r = torch.aten.masked_fill.Scalar %x, %m, %v : !torch.vtensor<[2,4],f32>, !torch.vtensor<[2,4],i1>, !torch.float -> !torch.vtensor<[2,4],f32>
  return %r : !torch.vtensor<[2,4],f32>
}

// -----

// CHECK-LABEL: func.func @fill_int_broadcast_mask
// CHECK: hip.where
func.func @fill_int_broadcast_mask(%x: !torch.vtensor<[2,4],si32>, %m: !torch.vtensor<[1,4],i1>) -> !torch.vtensor<[2,4],si32> {
  %v = torch.constant.int 7
  %r = torch.aten.masked_fill.Scalar %x, %m, %v : !torch.vtensor<[2,4],si32>, !torch.vtensor<[1,4],i1>, !torch.int -> !torch.vtensor<[2,4],si32>
  return %r : !torch.vtensor<[2,4],si32>
}
