// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// xor lowers to not(a == b), which holds only for Boolean operands, so an
// integer bitwise_xor stays unmapped.

module {
  func.func @main(%a: !torch.vtensor<[2,3],si64>, %b: !torch.vtensor<[2,3],si64>) -> !torch.vtensor<[2,3],si64> {
    // expected-error@+1 {{failed to legalize operation 'torch.aten.bitwise_xor.Tensor'}}
    %out = torch.aten.bitwise_xor.Tensor %a, %b : !torch.vtensor<[2,3],si64>, !torch.vtensor<[2,3],si64> -> !torch.vtensor<[2,3],si64>
    return %out : !torch.vtensor<[2,3],si64>
  }
}
