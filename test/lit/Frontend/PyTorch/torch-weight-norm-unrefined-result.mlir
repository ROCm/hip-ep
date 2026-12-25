// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// A result without static sizes must be reported as a legalization failure
// rather than reaching getSizes() and asserting.
module {
  func.func @main(%v: !torch.vtensor<[2,3],f16>, %g: !torch.vtensor<[2,1],f16>) -> !torch.vtensor<*,f16> {
    %dim = torch.constant.int 0
    // expected-error@+1 {{failed to legalize operation 'torch.operator'}}
    %out = torch.operator "torch.aten._weight_norm"(%v, %g, %dim) : (!torch.vtensor<[2,3],f16>, !torch.vtensor<[2,1],f16>, !torch.int) -> !torch.vtensor<*,f16>
    return %out : !torch.vtensor<*,f16>
  }
}
