// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// The minimum INT64 value has no negation, so x + INT64_MIN cannot run as a
// subtraction and must not lower rather than wrap.

module {
  func.func @add_minimum(%x: !torch.vtensor<[4],si64>) -> !torch.vtensor<[4],si64> {
    %minimum = torch.constant.int -9223372036854775808
    %one = torch.constant.int 1
    // expected-error@+1 {{failed to legalize operation 'torch.aten.add.Scalar'}}
    %r = torch.aten.add.Scalar %x, %minimum, %one : !torch.vtensor<[4],si64>, !torch.int, !torch.int -> !torch.vtensor<[4],si64>
    return %r : !torch.vtensor<[4],si64>
  }
}
