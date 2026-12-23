// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// The lowering is strict: a Torch operation with no registered lowering fails
// the pass instead of surviving into the HIP module.

module {
  func.func @main(%arg0: !torch.vtensor<[1,3],f32>) -> !torch.vtensor<[1,3],f32> {
    // expected-error@+1 {{failed to legalize operation 'torch.aten.erfinv'}}
    %0 = torch.aten.erfinv %arg0 : !torch.vtensor<[1,3],f32> -> !torch.vtensor<[1,3],f32>
    return %0 : !torch.vtensor<[1,3],f32>
  }
}
