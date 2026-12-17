// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// The runtime i64 sub kernel is same-shape only, so a broadcasting i64
// subtraction is rejected (a known gap).
// FIXME(review): PyTorch accepts i64 sub with broadcasting; this pins the
// current rejection rather than endorsing it.

module {
  func.func @broadcast(%a: !torch.vtensor<[2,3],si64>, %b: !torch.vtensor<[1,3],si64>) -> !torch.vtensor<[2,3],si64> {
    %alpha = torch.constant.int 1
    // expected-error@+2 {{unsupported result type or operand promotion}}
    // expected-error@+1 {{failed to legalize operation 'torch.aten.sub.Tensor'}}
    %out = torch.aten.sub.Tensor %a, %b, %alpha : !torch.vtensor<[2,3],si64>, !torch.vtensor<[1,3],si64>, !torch.int -> !torch.vtensor<[2,3],si64>
    return %out : !torch.vtensor<[2,3],si64>
  }
}
