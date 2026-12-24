// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// The channel count 8 is not divisible by the squared factor 9.

module {
  func.func @main(%a: !torch.vtensor<[1,8,3,5],f32>) -> !torch.vtensor<[1,1,9,15],f32> {
    %r = torch.constant.int 3
    // expected-error@+1 {{failed to legalize operation 'torch.aten.pixel_shuffle'}}
    %o = torch.aten.pixel_shuffle %a, %r : !torch.vtensor<[1,8,3,5],f32>, !torch.int -> !torch.vtensor<[1,1,9,15],f32>
    return %o : !torch.vtensor<[1,1,9,15],f32>
  }
}
