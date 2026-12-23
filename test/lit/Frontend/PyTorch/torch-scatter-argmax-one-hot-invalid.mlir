// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// A literal index is checked at compile time, so one outside the axis, or two
// that reach the same element of an overwriting scatter, must not lower.

module {
  func.func @literal_out_of_bounds(%zeros: !torch.vtensor<[2,4],f32>, %src: !torch.vtensor<[2,1],f32>) -> !torch.vtensor<[2,4],f32> {
    %one = torch.constant.int 1
    %index = torch.vtensor.literal(dense<[[1], [4]]> : tensor<2x1xsi64>) : !torch.vtensor<[2,1],si64>
    // expected-error@+1 {{failed to legalize operation 'torch.aten.scatter.src'}}
    %r = torch.aten.scatter.src %zeros, %one, %index, %src : !torch.vtensor<[2,4],f32>, !torch.int, !torch.vtensor<[2,1],si64>, !torch.vtensor<[2,1],f32> -> !torch.vtensor<[2,4],f32>
    return %r : !torch.vtensor<[2,4],f32>
  }
}

// -----

module {
  func.func @literal_duplicate_destination(%zeros: !torch.vtensor<[2,4],f32>, %src: !torch.vtensor<[2,2],f32>) -> !torch.vtensor<[2,4],f32> {
    %one = torch.constant.int 1
    %index = torch.vtensor.literal(dense<[[2, 2], [0, 1]]> : tensor<2x2xsi64>) : !torch.vtensor<[2,2],si64>
    // expected-error@+1 {{failed to legalize operation 'torch.aten.scatter.src'}}
    %r = torch.aten.scatter.src %zeros, %one, %index, %src : !torch.vtensor<[2,4],f32>, !torch.int, !torch.vtensor<[2,2],si64>, !torch.vtensor<[2,2],f32> -> !torch.vtensor<[2,4],f32>
    return %r : !torch.vtensor<[2,4],f32>
  }
}
