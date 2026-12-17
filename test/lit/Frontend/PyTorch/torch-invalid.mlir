// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --verify-diagnostics

// The Torch dialect's own verifier rejects a graph whose return type differs
// from the function's result type.

module {
  func.func @main(%arg0: !torch.vtensor<[1],f32>) -> !torch.vtensor<[2],f32> {
    // expected-error@+1 {{type of return operand}}
    return %arg0 : !torch.vtensor<[1],f32>
  }
}
