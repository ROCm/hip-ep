// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// The declared result shape disagrees with the split.

module {
  func.func @main(%a: !torch.vtensor<[2,6,4],f32>) -> !torch.vtensor<[2,3,2,4],f32> {
    %dim = torch.constant.int 1
    %outer = torch.constant.int 2
    // expected-error@+1 {{failed to legalize operation 'torch.prims.split_dim'}}
    %r = torch.prims.split_dim %a, %dim, %outer : !torch.vtensor<[2,6,4],f32>, !torch.int, !torch.int -> !torch.vtensor<[2,3,2,4],f32>
    return %r : !torch.vtensor<[2,3,2,4],f32>
  }
}
