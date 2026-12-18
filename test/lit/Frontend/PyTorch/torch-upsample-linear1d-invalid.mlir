// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// The destination is sized from the result type and the kernel stores in the
// input's element type, so a different result dtype is rejected.
func.func @dtype_change(%x: !torch.vtensor<[1,2,3],f32>) -> !torch.vtensor<[1,2,4],f16> {
  %none = torch.constant.none
  %false = torch.constant.bool false
  %f = torch.constant.float 1.5
  %factors = torch.prim.ListConstruct %f : (!torch.float) -> !torch.list<float>
  // expected-error@+1 {{failed to legalize operation 'torch.operator'}}
  %r = torch.operator "torch.aten.upsample_linear1d.vec"(%x, %none, %false, %factors) : (!torch.vtensor<[1,2,3],f32>, !torch.none, !torch.bool, !torch.list<float>) -> !torch.vtensor<[1,2,4],f16>
  return %r : !torch.vtensor<[1,2,4],f16>
}

// -----

// Only the width may change.
func.func @channel_change(%x: !torch.vtensor<[1,2,3],f32>) -> !torch.vtensor<[1,4,4],f32> {
  %none = torch.constant.none
  %false = torch.constant.bool false
  %f = torch.constant.float 1.5
  %factors = torch.prim.ListConstruct %f : (!torch.float) -> !torch.list<float>
  // expected-error@+1 {{failed to legalize operation 'torch.operator'}}
  %r = torch.operator "torch.aten.upsample_linear1d.vec"(%x, %none, %false, %factors) : (!torch.vtensor<[1,2,3],f32>, !torch.none, !torch.bool, !torch.list<float>) -> !torch.vtensor<[1,4,4],f32>
  return %r : !torch.vtensor<[1,4,4],f32>
}
