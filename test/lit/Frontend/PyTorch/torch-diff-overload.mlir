// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// Lowering check: diff overload.

module {
  func.func @main(%x: !torch.vtensor<[4,5],f32>, %out: !torch.vtensor<[4,4],f32>) -> !torch.vtensor<[4,4],f32> {
    %none = torch.constant.none
    %n = torch.constant.int 1
    %dim = torch.constant.int -1
    // expected-error@+1 {{failed to legalize operation 'torch.operator'}}
    %r = torch.operator "torch.aten.diff.out"(%x, %n, %dim, %none, %none, %out) : (!torch.vtensor<[4,5],f32>, !torch.int, !torch.int, !torch.none, !torch.none, !torch.vtensor<[4,4],f32>) -> !torch.vtensor<[4,4],f32>
    return %r : !torch.vtensor<[4,4],f32>
  }
}
