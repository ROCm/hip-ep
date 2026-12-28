// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// A non-empty result with an order above the step limit is rejected instead of
// expanding into thousands of slices.

module {
  func.func @main(%x: !torch.vtensor<[1000],f32>) -> !torch.vtensor<[500],f32> {
    %none = torch.constant.none
    %order = torch.constant.int 500
    %dim = torch.constant.int 0
    // expected-error@+1 {{failed to legalize operation 'torch.operator'}}
    %out = torch.operator "torch.aten.diff"(%x, %order, %dim, %none, %none) : (!torch.vtensor<[1000],f32>, !torch.int, !torch.int, !torch.none, !torch.none) -> !torch.vtensor<[500],f32>
    return %out : !torch.vtensor<[500],f32>
  }
}
