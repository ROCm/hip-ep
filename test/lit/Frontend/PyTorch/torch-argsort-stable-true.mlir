// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// Lowering check: argsort stable true.

module {
  func.func @argsort_stable_true(%x: !torch.vtensor<[2,257],f32>) -> !torch.vtensor<[2,257],si64> {
    %stable = torch.constant.bool true
    %dim = torch.constant.int -1
    %desc = torch.constant.bool false
    // expected-error@+2 {{stable=True is not supported}}
    // expected-error@+1 {{failed to legalize operation 'torch.operator'}}
    %r = torch.operator "torch.aten.argsort.stable"(%x, %stable, %dim, %desc) : (!torch.vtensor<[2,257],f32>, !torch.bool, !torch.int, !torch.bool) -> !torch.vtensor<[2,257],si64>
    return %r : !torch.vtensor<[2,257],si64>
  }
}
