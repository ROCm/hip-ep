// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// Lowering check: weight norm bf16.

module {
  func.func @main(%v: !torch.vtensor<[2,3],bf16>, %g: !torch.vtensor<[2,1],bf16>) -> !torch.vtensor<[2,3],bf16> {
    %dim = torch.constant.int 0
    // expected-error@+1 {{failed to legalize operation 'torch.operator'}}
    %out = torch.operator "torch.aten._weight_norm"(%v, %g, %dim) : (!torch.vtensor<[2,3],bf16>, !torch.vtensor<[2,1],bf16>, !torch.int) -> !torch.vtensor<[2,3],bf16>
    return %out : !torch.vtensor<[2,3],bf16>
  }
}
